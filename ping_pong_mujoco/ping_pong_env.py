"""
PingPongEnv — Gymnasium environment for ping pong robot training.

Observation (9-D):
    ball_pos    (3) — ball position in world frame [m]
    racket_pos  (3) — racket center position in world frame [m]
    racket_rpy  (3) — racket orientation as Roll-Pitch-Yaw [rad]
                      (converted from sensor quaternion)

Action (6-D, normalized in [-1, 1]):
    action_mode="cartesian" (default):
        Desired racket pose: [x, y, z, roll, pitch, yaw]
        Mapped to joint targets via analytic IK.
    action_mode="joints":
        Delta joint angles: [Δwaist, Δshoulder, Δelbow, Δx_wrist, Δy_wrist, Δz_wrist]
        Mapped to [-JOINTS_DELTA_BOUND, +JOINTS_DELTA_BOUND] and added to current ctrl.
        Result clipped to JOINT_LOW/HIGH.

Reward (dense + sparse):
    r_approach  — negative distance ball↔racket, scaled; encourages reaching
    r_contact   — bonus at moment of racket-ball contact
    r_direction — dot product of post-contact ball velocity with target direction
    r_landing   — large bonus if ball lands on opponent half [0, -1.37] × [-0.7625, 0.7625]
    r_alive     — small step penalty to encourage efficiency
    penalty_oob — if ball exits play volume without contact

Episode termination (failure):
    • Double bounce on robot's own half (table_own)
    • Ball touches any arm geom except the racket
    • Ball touches the floor
    • Ball goes out of bounds
    • Max steps reached

Episode termination (success):
    • Ball lands on opponent half after racket contact
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Optional

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces


# ── Sensor indices (must match ping_pong.xml sensor order) ──────────────────
_SENS_BALL_POS    = 0   # dim=3
_SENS_BALL_VEL    = 1   # dim=3
_SENS_RACKET_POS  = 2   # dim=3
_SENS_RACKET_QUAT = 3   # dim=4
_SENS_Q_WAIST     = 4   # dim=1
_SENS_Q_SHOULDER  = 5   # dim=1
_SENS_Q_ELBOW     = 6   # dim=1
_SENS_Q_X_WRIST   = 7   # dim=1
_SENS_Q_Y_WRIST   = 8   # dim=1
_SENS_Q_Z_WRIST   = 9   # dim=1
_SENS_CONTACT     = 10  # dim=1

# ── World geometry (mirrors config.py / SDF) ─────────────────────────────────
TABLE_OWN_X      = ( 0.0,  1.37)   # robot's half: x ∈ [0, +1.37]
TABLE_OPP_X      = (-1.37,  0.0)   # opponent's half: x ∈ [-1.37, 0]
TABLE_Y          = (-0.7625, 0.7625)
TABLE_Z          = 0.76             # top surface
NET_Z            = 0.9125           # top of net

# Ball must stay inside this volume or episode ends
OOB_X = (-3.0, 3.0)
OOB_Y = (-1.5, 1.5)
OOB_Z = ( 0.0, 4.0)

# Racket Cartesian workspace limits (from config.py)
RACKET_X = (0.0, 1.60)
RACKET_Y = (-1.0, 1.0)
RACKET_Z = (0.76, 3.10)   # tabletop to max reach
RACKET_ROLL  = (-np.pi * 165 / 180, np.pi * 165 / 180)
RACKET_PITCH = (-np.pi / 4, np.pi / 4)
RACKET_YAW   = (-np.pi / 4, np.pi / 4)

# Trajectory generation (analytic ballistic):
#   spawn on opponent half, compute vx/vy/vz to land on a chosen point on robot half.
_SPAWN_X  = (-1.30, -0.05)          # ball origin — opponent's half
_SPAWN_Y  = (-0.60,  0.60)
_SPAWN_Z  = (TABLE_Z + 0.02, TABLE_Z + 1.00)  # height in the flight arc above opponent side
_LAND_X   = (0.10, 1.20)            # target landing on robot's half (table_own)
_LAND_Y   = (-0.60, 0.60)
_T_FLIGHT = (0.30, 0.65)            # time of flight spawn→landing [s]
LAUNCH_SPIN = 25.0                   # max angular speed [rad/s]
_G = 9.81

# IK home configuration [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
HOME_QPOS = np.array([0.0, -0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

# Joint limits [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
JOINT_LOW  = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6], dtype=np.float32)
JOINT_HIGH = np.array([ 3.14,  3.14,  3.14,  1.6,  1.6,  1.6], dtype=np.float32)

# Max delta per control step in joints mode (rad). At 50 Hz → 10 rad/s max joint speed.
JOINTS_DELTA_BOUND = 0.2

# Reward weights
W_APPROACH      = 0.3
W_PROXIMITY     = 2.0   # esponenziale: picco quando racchetta tocca la palla
PROXIMITY_SCALE = 0.4   # metro: distanza di decadimento del bonus prossimità
W_CONTACT       = 5.0
W_DIRECTION     = 1.5
W_LANDING       = 10.0
W_ALIVE         = -0.005
PENALTY_OOB          = -5.0
PENALTY_FLOOR        = -3.0
PENALTY_ARM_HIT      = -5.0
PENALTY_DOUBLE_BOUNCE = -3.0


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] → Roll-Pitch-Yaw [rad]."""
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _get_sensor(data: mujoco.MjData, model: mujoco.MjModel, idx: int) -> np.ndarray:
    """Extract sensor reading by index."""
    adr = model.sensor_adr[idx]
    dim = model.sensor_dim[idx]
    return data.sensordata[adr : adr + dim].copy()


class PingPongEnv(gym.Env):
    """
    Gymnasium-compatible MuJoCo environment for ping pong robot training.

    The environment abstracts the physics backend completely; the RL agent
    never touches MuJoCo directly — by design, this mirrors the role of
    ros_interface.py in the Gazebo pipeline.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        model_path: Optional[str] = None,
        max_episode_steps: int = 500,
        control_freq_hz: int = 50,     # policy frequency
        sim_freq_hz: int = 1000,       # MuJoCo timestep = 1ms
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        realtime_factor: float = 0.0,  # 1.0 = real time, 0.5 = half speed, 0.0 = unlimited
        action_mode: str = "cartesian",  # "cartesian" or "joints"
    ):
        super().__init__()

        # ── Model path ──────────────────────────────────────────────────────
        if model_path is None:
            model_path = str(
                Path(__file__).parent / "ping_pong.xml"
            )
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MJCF not found: {model_path}")

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data  = mujoco.MjData(self.model)

        # ── Geom ID cache (for contact classification) ───────────────────
        def _gid(name: str) -> int:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

        self._ball_geom_id      = _gid("ball")
        self._racket_geom_id    = _gid("racket_geom")
        self._floor_geom_id     = _gid("floor")
        self._table_own_geom_id = _gid("table_own")
        self._arm_geom_ids      = frozenset(
            _gid(n) for n in ("torso_col", "upper_arm_geom", "lower_arm_geom", "handle_geom")
        )

        # ── Timing ──────────────────────────────────────────────────────────
        self.max_episode_steps = max_episode_steps
        self._sim_steps_per_ctrl = int(sim_freq_hz / control_freq_hz)  # 20
        self._ctrl_dt            = 1.0 / control_freq_hz
        self._realtime_factor    = realtime_factor
        self._step_count = 0

        if action_mode not in ("cartesian", "joints"):
            raise ValueError(f"action_mode must be 'cartesian' or 'joints', got {action_mode!r}")
        self._action_mode = action_mode

        # ── Spaces ──────────────────────────────────────────────────────────
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )

        # ── Action scaling bounds ─────────────────────────────────────────
        if action_mode == "cartesian":
            self._act_low  = np.array([*RACKET_X[:1],  *RACKET_Y[:1],  *RACKET_Z[:1],
                                       RACKET_ROLL[0], RACKET_PITCH[0], RACKET_YAW[0]], dtype=np.float32)
            self._act_high = np.array([RACKET_X[1],  RACKET_Y[1],  RACKET_Z[1],
                                       RACKET_ROLL[1], RACKET_PITCH[1], RACKET_YAW[1]], dtype=np.float32)
        else:
            self._act_low  = np.full(6, -JOINTS_DELTA_BOUND, dtype=np.float32)
            self._act_high = np.full(6,  JOINTS_DELTA_BOUND, dtype=np.float32)

        # ── Episode state ────────────────────────────────────────────────
        self._had_contact            = False
        self._contact_vel            = None
        self._prev_dist              = None
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._arm_hit                = False
        self._floor_hit              = False
        self._rng                    = np.random.default_rng(seed)

        # ── Rendering ────────────────────────────────────────────────────
        self.render_mode = render_mode
        self._renderer   = None
        self._last_render_t = 0.0
        self._render_dt     = 1.0 / 30
        if render_mode == "human":
            self._init_renderer()

    # ════════════════════════════════════════════════════════════════════════
    # Gymnasium API
    # ════════════════════════════════════════════════════════════════════════

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)

        # ── Arm home pose ────────────────────────────────────────────────
        self.data.qpos[7:13] = HOME_QPOS
        self.data.ctrl[:]    = HOME_QPOS

        # ── Ballistic trajectory: opponent half → guaranteed land on robot half ──
        # Sample spawn and target, compute velocity analytically so the ball
        # lands exactly on the robot's table. Reject trajectories that clip the net.
        bx, by, bz, vx, vy, vz = self._sample_trajectory()
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qvel[0:3] = [vx, vy, vz]

        # Random topspin/backspin/sidespin
        wx = self._rng.uniform(-LAUNCH_SPIN, LAUNCH_SPIN)
        wy = self._rng.uniform(-LAUNCH_SPIN, LAUNCH_SPIN)
        wz = self._rng.uniform(-LAUNCH_SPIN * 0.5, LAUNCH_SPIN * 0.5)
        self.data.qvel[3:6] = [wx, wy, wz]

        mujoco.mj_forward(self.model, self.data)

        # ── Episode bookkeeping ──────────────────────────────────────────
        self._step_count             = 0
        self._had_contact            = False
        self._contact_vel            = None
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._arm_hit                = False
        self._floor_hit              = False

        ball_pos   = _get_sensor(self.data, self.model, _SENS_BALL_POS)
        racket_pos = _get_sensor(self.data, self.model, _SENS_RACKET_POS)
        self._prev_dist = float(np.linalg.norm(ball_pos - racket_pos))

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        denorm = self._denormalize_action(action)
        if self._action_mode == "cartesian":
            joint_targets = self._cartesian_to_joints(denorm)
        else:
            joint_targets = np.clip(self.data.ctrl + denorm, JOINT_LOW, JOINT_HIGH)
        self.data.ctrl[:] = joint_targets

        # ── Simulate one control period, accumulate contacts ─────────────
        _t0 = time.monotonic()
        contact_racket    = False
        contact_arm       = False
        contact_floor     = False
        table_own_contact = False

        for _ in range(self._sim_steps_per_ctrl):
            mujoco.mj_step(self.model, self.data)
            c = self._classify_contacts()
            if c["racket"]:
                contact_racket    = True
            if c["arm"]:
                contact_arm       = True
            if c["floor"]:
                contact_floor     = True
            if c["table_own"]:
                table_own_contact = True

        self._step_count += 1

        # First racket contact bookkeeping
        if contact_racket and not self._had_contact:
            self._had_contact = True
            self._contact_vel = _get_sensor(self.data, self.model, _SENS_BALL_VEL).copy()

        # Latch failure flags
        if contact_arm:
            self._arm_hit = True
        if contact_floor:
            self._floor_hit = True

        # Own-side bounce counter: rising edge per control step
        if table_own_contact and not self._prev_table_own_contact:
            self._own_bounce_count += 1
        self._prev_table_own_contact = table_own_contact

        # ── Read state ───────────────────────────────────────────────────
        ball_pos    = _get_sensor(self.data, self.model, _SENS_BALL_POS)
        ball_vel    = _get_sensor(self.data, self.model, _SENS_BALL_VEL)
        racket_pos  = _get_sensor(self.data, self.model, _SENS_RACKET_POS)
        racket_quat = _get_sensor(self.data, self.model, _SENS_RACKET_QUAT)

        reward, info = self._compute_reward(
            ball_pos, ball_vel, racket_pos, racket_quat, contact_racket
        )
        terminated, truncated = self._check_done(ball_pos)
        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()
            if self._realtime_factor > 0.0:
                target = self._ctrl_dt / self._realtime_factor
                time.sleep(max(0.0, target - (time.monotonic() - _t0)))

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self._renderer is None:
                self._init_renderer()
            if self._renderer is not None:
                now = time.monotonic()
                if now - self._last_render_t >= self._render_dt:
                    self._renderer.sync()
                    self._last_render_t = now
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # ════════════════════════════════════════════════════════════════════════
    # Internal helpers
    # ════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        ball_pos    = _get_sensor(self.data, self.model, _SENS_BALL_POS)
        racket_pos  = _get_sensor(self.data, self.model, _SENS_RACKET_POS)
        racket_quat = _get_sensor(self.data, self.model, _SENS_RACKET_QUAT)
        racket_rpy  = _quat_to_rpy(racket_quat)
        return np.concatenate([ball_pos, racket_pos, racket_rpy]).astype(np.float32)

    def _sample_trajectory(self) -> tuple:
        """
        Sample a valid ballistic trajectory:
          spawn on opponent's half → land exactly on robot's half (table_own).

        Uses analytic ballistics: given spawn (x0,y0,z0), landing target (xT,yT,TABLE_Z)
        and time-of-flight t, velocity is fully determined:
          vx = (xT-x0)/t
          vy = (yT-y0)/t
          vz = (TABLE_Z-z0)/t + 0.5*g*t

        Rejects trajectories that clip the net (z < NET_Z+margin at x=0).
        Falls back to a safe default after 300 failed attempts.
        """
        rng = self._rng
        for _ in range(300):
            x0 = rng.uniform(*_SPAWN_X)
            y0 = rng.uniform(*_SPAWN_Y)
            z0 = rng.uniform(*_SPAWN_Z)
            xT = rng.uniform(*_LAND_X)
            yT = rng.uniform(*_LAND_Y)
            t  = rng.uniform(*_T_FLIGHT)

            vx = (xT - x0) / t
            vy = (yT - y0) / t
            vz = (TABLE_Z - z0) / t + 0.5 * _G * t

            if not (0.4 <= vx <= 7.0):
                continue
            if np.sqrt(vx**2 + vy**2 + vz**2) > 9.0:
                continue

            # Net clearance: z at x=0 must clear the net top
            t_net = -x0 / vx
            z_at_net = z0 + vz * t_net - 0.5 * _G * t_net**2
            if z_at_net < NET_Z + 0.05:
                continue

            return x0, y0, z0, vx, vy, vz

        # Fallback: guaranteed safe trajectory
        x0, y0, z0 = -0.60, 0.0, TABLE_Z + 0.40
        xT, yT, t  =  0.50, 0.0, 0.55
        vx = (xT - x0) / t
        vy = 0.0
        vz = (TABLE_Z - z0) / t + 0.5 * _G * t
        return x0, y0, z0, vx, vy, vz

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        t = (action + 1.0) / 2.0
        return self._act_low + t * (self._act_high - self._act_low)

    def _cartesian_to_joints(self, cart: np.ndarray) -> np.ndarray:
        """
        Analytic IK for the 6-DOF arm.

        The arm is a 3R planar arm (waist/shoulder/elbow) + spherical wrist.
        We solve the positional part with a geometric approach for the
        'elbow-up' configuration, then map wrist RPY directly.

        Robot base: x=1.60, y=0, z=0, yaw=π (faces -X direction).
        All computations in robot base frame.

        cart = [x, y, z, roll, pitch, yaw]  (world frame)
        """
        x_w, y_w, z_w, roll, pitch, yaw = cart

        x_r = -(x_w - 1.60)
        y_r = -y_w
        z_r = z_w

        L1 = 1.60
        L2 = 0.70
        L3 = 0.70
        L_handle = 0.10 + 0.18

        r_xy  = np.hypot(x_r, y_r)
        z_eff = z_r - L1
        r_eff = max(r_xy - L_handle, 1e-3)

        q_waist = np.arctan2(y_r, x_r)

        D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2 * L2 * L3),
                    -1.0, 1.0)
        q_elbow    = -np.arccos(D)
        q_shoulder = (np.arctan2(z_eff, r_eff)
                      - np.arctan2(L3 * np.sin(q_elbow),
                                   L2 + L3 * np.cos(q_elbow)))

        q_x_wrist = np.clip(roll,  *RACKET_ROLL)
        q_y_wrist = np.clip(pitch, *RACKET_PITCH)
        q_z_wrist = np.clip(yaw,   *RACKET_YAW)

        joints = np.array([
            q_waist, q_shoulder, q_elbow,
            q_x_wrist, q_y_wrist, q_z_wrist
        ], dtype=np.float32)

        limits_low  = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6])
        limits_high = np.array([ 3.14,  3.14,  3.14,  1.6,  1.6,  1.6])
        return np.clip(joints, limits_low, limits_high).astype(np.float32)

    def _classify_contacts(self) -> dict:
        """Classify active ball contacts into racket / arm / table_own / floor."""
        result = {"racket": False, "arm": False, "table_own": False, "floor": False}
        bid = self._ball_geom_id
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if bid not in (g1, g2):
                continue
            other = g2 if g1 == bid else g1
            if other == self._racket_geom_id:
                result["racket"] = True
            elif other in self._arm_geom_ids:
                result["arm"] = True
            elif other == self._table_own_geom_id:
                result["table_own"] = True
            elif other == self._floor_geom_id:
                result["floor"] = True
        return result

    def _compute_reward(
        self,
        ball_pos:    np.ndarray,
        ball_vel:    np.ndarray,
        racket_pos:  np.ndarray,
        racket_quat: np.ndarray,
        contact_this_step: bool,
    ) -> tuple[float, dict]:
        reward = 0.0
        info: dict = {}

        # ── 1. Approach + proximity (only before contact) ─────────────────
        if not self._had_contact:
            dist = float(np.linalg.norm(ball_pos - racket_pos))
            r_approach = W_APPROACH * (self._prev_dist - dist)
            self._prev_dist = dist
            reward += r_approach
            info["r_approach"] = r_approach

            r_proximity = W_PROXIMITY * float(np.exp(-dist / PROXIMITY_SCALE))
            reward += r_proximity
            info["r_proximity"] = r_proximity

        # ── 2. Contact bonus ──────────────────────────────────────────────
        if contact_this_step:
            reward += W_CONTACT
            info["r_contact"] = W_CONTACT

        # ── 3. Direction reward (post-contact) ────────────────────────────
        if self._had_contact and self._contact_vel is not None:
            vx_after = ball_vel[0]
            r_dir = W_DIRECTION * max(-vx_after / 5.0, 0.0)
            reward += r_dir
            info["r_direction"] = r_dir

        # ── 4. Landing reward ─────────────────────────────────────────────
        on_opp_x = TABLE_OPP_X[0] <= ball_pos[0] <= TABLE_OPP_X[1]
        on_table_y = TABLE_Y[0] <= ball_pos[1] <= TABLE_Y[1]
        just_above_table = TABLE_Z - 0.05 <= ball_pos[2] <= TABLE_Z + 0.05
        if self._had_contact and on_opp_x and on_table_y and just_above_table:
            reward += W_LANDING
            info["r_landing"] = W_LANDING
            info["success"] = True

        # ── 5. Failure penalties ──────────────────────────────────────────
        if self._floor_hit:
            reward += PENALTY_FLOOR
            info["penalty_floor"] = PENALTY_FLOOR
        if self._arm_hit:
            reward += PENALTY_ARM_HIT
            info["penalty_arm"] = PENALTY_ARM_HIT
        if self._own_bounce_count >= 2:
            reward += PENALTY_DOUBLE_BOUNCE
            info["penalty_double_bounce"] = PENALTY_DOUBLE_BOUNCE

        # ── 6. Step penalty ───────────────────────────────────────────────
        reward += W_ALIVE
        info["r_alive"] = W_ALIVE

        return float(reward), info

    def _check_done(self, ball_pos: np.ndarray) -> tuple[bool, bool]:
        """
        Returns (terminated, truncated).
        terminated = natural episode end (success or failure).
        truncated  = max steps reached.
        """
        # Success: ball lands on opponent table after contact
        on_opp_x = TABLE_OPP_X[0] <= ball_pos[0] <= TABLE_OPP_X[1]
        on_table_y = TABLE_Y[0] <= ball_pos[1] <= TABLE_Y[1]
        just_above_table = TABLE_Z - 0.05 <= ball_pos[2] <= TABLE_Z + 0.05
        if self._had_contact and on_opp_x and on_table_y and just_above_table:
            return True, False

        # Failure: ball out of tracking volume
        oob = (
            ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
            ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
            ball_pos[2] < OOB_Z[0] or ball_pos[2] > OOB_Z[1]
        )
        if oob:
            return True, False

        # Failure: ball touches the floor
        if self._floor_hit:
            return True, False

        # Failure: ball touches arm body (not racket)
        if self._arm_hit:
            return True, False

        # Failure: double bounce on robot's own half
        if self._own_bounce_count >= 2:
            return True, False

        # Truncated
        if self._step_count >= self.max_episode_steps:
            return False, True

        return False, False

    def _init_renderer(self):
        try:
            import mujoco.viewer
            self._renderer = mujoco.viewer.launch_passive(self.model, self.data)
            ball_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
            self._renderer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._renderer.cam.trackbodyid = ball_id
            self._renderer.cam.distance = 4.0
            self._renderer.cam.azimuth = 135
            self._renderer.cam.elevation = -20
        except Exception as e:
            print(f"[PingPongEnv] Viewer unavailable: {e}")
            self._renderer = None
