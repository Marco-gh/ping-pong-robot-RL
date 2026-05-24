"""
PingPongEnv — Gymnasium environment for ping pong robot training.

Observation (9-D):
    ball_pos    (3) — ball position in world frame [m]
    racket_pos  (3) — racket center position in world frame [m]
    racket_rpy  (3) — racket orientation as Roll-Pitch-Yaw [rad]
                      (converted from sensor quaternion)

Action (6-D, normalized in [-1, 1]):
    Desired racket pose: [x, y, z, roll, pitch, yaw]
    Mapped to joint targets via pseudo-inverse Jacobian (analytic IK layer).
    The policy works in Cartesian space; the IK layer is transparent to it.

Reward (dense + sparse):
    r_approach  — negative distance ball↔racket, scaled; encourages reaching
    r_contact   — bonus at moment of racket-ball contact
    r_direction — dot product of post-contact ball velocity with target direction
    r_landing   — large bonus if ball lands on opponent half [0, -1.37] × [-0.7625, 0.7625]
    r_alive     — small step penalty to encourage efficiency
    penalty_oob — if ball exits play volume without contact

Episode termination:
    • Ball lands on opponent half (success)
    • Ball goes out of bounds without contact
    • Ball hits floor / table_own without contact
    • Max steps reached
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

# Ball spawn region (opponent half, above table)
SPAWN_X = (-1.2, -0.2)
SPAWN_Y = (-0.5, 0.5)
SPAWN_Z = (0.90, 1.50)

# Launch velocity range (toward robot)
LAUNCH_VX = (0.5, 2.5)    # positive → toward robot
LAUNCH_VY = (-1.0, 1.0)
LAUNCH_VZ = (-0.5, 1.5)

# IK home configuration [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
HOME_QPOS = np.array([0.0, -0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)

# Reward weights
W_APPROACH      = 0.3
W_PROXIMITY     = 2.0   # esponenziale: picco quando racchetta tocca la palla
PROXIMITY_SCALE = 0.4   # metro: distanza di decadimento del bonus prossimità
W_CONTACT       = 5.0   # era 2.0: bonus singolo al momento del contatto
W_DIRECTION     = 1.5
W_LANDING       = 10.0
W_ALIVE         = -0.005  # era -0.01: meno penalità per favorire l'esplorazione
PENALTY_OOB     = -5.0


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

        # ── Timing ──────────────────────────────────────────────────────────
        self.max_episode_steps = max_episode_steps
        self._sim_steps_per_ctrl = int(sim_freq_hz / control_freq_hz)  # 20
        self._step_count = 0

        # ── Spaces ──────────────────────────────────────────────────────────
        # Action: desired racket pose [x, y, z, roll, pitch, yaw], normalized [-1, 1]
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(6,), dtype=np.float32
        )

        # Observation: ball_pos (3) + racket_pos (3) + racket_rpy (3) = 9
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(9,), dtype=np.float32
        )

        # ── Action scaling bounds ─────────────────────────────────────────
        self._act_low  = np.array([*RACKET_X[:1],  *RACKET_Y[:1],  *RACKET_Z[:1],
                                   RACKET_ROLL[0], RACKET_PITCH[0], RACKET_YAW[0]], dtype=np.float32)
        self._act_high = np.array([RACKET_X[1],  RACKET_Y[1],  RACKET_Z[1],
                                   RACKET_ROLL[1], RACKET_PITCH[1], RACKET_YAW[1]], dtype=np.float32)

        # ── Episode state ────────────────────────────────────────────────
        self._had_contact   = False
        self._contact_vel   = None   # ball velocity at contact moment
        self._prev_dist     = None
        self._rng           = np.random.default_rng(seed)

        # ── Rendering ────────────────────────────────────────────────────
        self.render_mode = render_mode
        self._renderer   = None
        self._last_render_t = 0.0   # wall time of last sync()
        self._render_dt     = 1.0 / 30  # target viewer fps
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

        # Reset sim state
        mujoco.mj_resetData(self.model, self.data)

        # ── Set arm to home pose ─────────────────────────────────────────
        # qpos layout: [ball_freejoint(7), waist, shoulder, elbow, xw, yw, zw]
        self.data.qpos[7:13] = HOME_QPOS
        self.data.ctrl[:]    = HOME_QPOS

        # ── Spawn ball on opponent half ──────────────────────────────────
        bx = self._rng.uniform(*SPAWN_X)
        by = self._rng.uniform(*SPAWN_Y)
        bz = self._rng.uniform(*SPAWN_Z)
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]  # unit quaternion

        # ── Launch ball toward robot ─────────────────────────────────────
        vx = self._rng.uniform(*LAUNCH_VX)   # +x → robot side
        vy = self._rng.uniform(*LAUNCH_VY)
        vz = self._rng.uniform(*LAUNCH_VZ)
        self.data.qvel[0:3] = [vx, vy, vz]
        self.data.qvel[3:6] = [0, 0, 0]

        # Forward kinematics to settle positions
        mujoco.mj_forward(self.model, self.data)

        # ── Episode bookkeeping ──────────────────────────────────────────
        self._step_count  = 0
        self._had_contact = False
        self._contact_vel = None
        ball_pos   = _get_sensor(self.data, self.model, _SENS_BALL_POS)
        racket_pos = _get_sensor(self.data, self.model, _SENS_RACKET_POS)
        self._prev_dist = float(np.linalg.norm(ball_pos - racket_pos))

        obs  = self._get_obs()
        info = {}
        return obs, info

    def step(self, action: np.ndarray):
        # ── Denormalize action → Cartesian target ────────────────────────
        cart_target = self._denormalize_action(action)

        # ── Analytic IK → joint targets ──────────────────────────────────
        joint_targets = self._cartesian_to_joints(cart_target)
        self.data.ctrl[:] = joint_targets

        # ── Simulate for one control period ─────────────────────────────
        contact_this_step = False
        for _ in range(self._sim_steps_per_ctrl):
            mujoco.mj_step(self.model, self.data)
            if self._check_contact():
                contact_this_step = True

        self._step_count += 1

        # ── Read state ───────────────────────────────────────────────────
        ball_pos    = _get_sensor(self.data, self.model, _SENS_BALL_POS)
        ball_vel    = _get_sensor(self.data, self.model, _SENS_BALL_VEL)
        racket_pos  = _get_sensor(self.data, self.model, _SENS_RACKET_POS)
        racket_quat = _get_sensor(self.data, self.model, _SENS_RACKET_QUAT)

        # ── Reward ───────────────────────────────────────────────────────
        reward, info = self._compute_reward(
            ball_pos, ball_vel, racket_pos, racket_quat, contact_this_step
        )

        # ── Termination ──────────────────────────────────────────────────
        terminated, truncated = self._check_done(ball_pos)

        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()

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

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        """Map action ∈ [-1,1]^6 → Cartesian pose in world units."""
        t = (action + 1.0) / 2.0  # [0, 1]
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

        # Transform target position from world to robot base frame
        # Base at (1.60, 0, 0), rotated 180° about Z → robot -X aligns with world +X
        # In robot frame: x_r = -(x_w - 1.60), y_r = -y_w, z_r = z_w
        x_r = -(x_w - 1.60)
        y_r = -y_w
        z_r = z_w

        L1 = 1.60   # torso height (waist to shoulder)
        L2 = 0.70   # upper arm
        L3 = 0.70   # lower arm
        L_handle = 0.10 + 0.18  # handle + racket offset

        # Subtract wrist offset (approximate: handle along arm direction)
        r_xy = np.hypot(x_r, y_r)
        # Target for the elbow-to-wrist end (before handle)
        z_eff = z_r - L1        # height relative to shoulder
        r_eff = max(r_xy - L_handle, 1e-3)

        # Waist angle
        q_waist = np.arctan2(y_r, x_r)

        # Planar 2R IK (shoulder + elbow) in the sagittal plane
        D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2 * L2 * L3),
                    -1.0, 1.0)
        q_elbow    = -np.arccos(D)   # elbow-up convention
        q_shoulder = (np.arctan2(z_eff, r_eff)
                      - np.arctan2(L3 * np.sin(q_elbow),
                                   L2 + L3 * np.cos(q_elbow)))

        # Wrist angles mapped directly from desired racket RPY
        # (policy controls orientation explicitly)
        q_x_wrist = np.clip(roll,  *RACKET_ROLL)
        q_y_wrist = np.clip(pitch, *RACKET_PITCH)
        q_z_wrist = np.clip(yaw,   *RACKET_YAW)

        joints = np.array([
            q_waist, q_shoulder, q_elbow,
            q_x_wrist, q_y_wrist, q_z_wrist
        ], dtype=np.float32)

        # Clamp to joint limits
        limits_low  = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6])
        limits_high = np.array([ 3.14,  3.14,  3.14,  1.6,  1.6,  1.6])
        return np.clip(joints, limits_low, limits_high).astype(np.float32)

    def _check_contact(self) -> bool:
        """Return True if ball is in contact with racket this step."""
        contact_force = _get_sensor(self.data, self.model, _SENS_CONTACT)[0]
        if contact_force > 0.01 and not self._had_contact:
            self._had_contact = True
            self._contact_vel = _get_sensor(self.data, self.model, _SENS_BALL_VEL).copy()
            return True
        return False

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

        # ── 1. Approach + proximity reward (only before contact) ─────────
        if not self._had_contact:
            dist = float(np.linalg.norm(ball_pos - racket_pos))
            r_approach = W_APPROACH * (self._prev_dist - dist)
            self._prev_dist = dist
            reward += r_approach
            info["r_approach"] = r_approach

            r_proximity = W_PROXIMITY * float(np.exp(-dist / PROXIMITY_SCALE))
            reward += r_proximity
            info["r_proximity"] = r_proximity

        # ── 2. Contact bonus ─────────────────────────────────────────────
        if contact_this_step:
            reward += W_CONTACT
            info["r_contact"] = W_CONTACT

        # ── 3. Direction reward (post-contact, check at every step) ──────
        if self._had_contact and self._contact_vel is not None:
            # Desired direction: toward opponent half (-x) and over net (+z if needed)
            # Simple: reward negative x-velocity of ball after hit
            vx_after = ball_vel[0]
            r_dir = W_DIRECTION * max(-vx_after / 5.0, 0.0)  # normalized by 5 m/s
            reward += r_dir
            info["r_direction"] = r_dir

        # ── 4. Landing reward (ball hits opponent table) ──────────────────
        on_opp_x = TABLE_OPP_X[0] <= ball_pos[0] <= TABLE_OPP_X[1]
        on_table_y = TABLE_Y[0] <= ball_pos[1] <= TABLE_Y[1]
        just_above_table = TABLE_Z - 0.05 <= ball_pos[2] <= TABLE_Z + 0.05
        if self._had_contact and on_opp_x and on_table_y and just_above_table:
            reward += W_LANDING
            info["r_landing"] = W_LANDING
            info["success"] = True

        # ── 5. Step penalty ───────────────────────────────────────────────
        reward += W_ALIVE
        info["r_alive"] = W_ALIVE

        return float(reward), info

    def _check_done(self, ball_pos: np.ndarray) -> tuple[bool, bool]:
        """
        Returns (terminated, truncated).
        terminated = natural episode end (success or failure).
        truncated  = max steps reached.
        """
        # Success: ball on opponent table (detected inside reward, episode ends next step)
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

        # Failure: ball hits floor without contact
        if ball_pos[2] < TABLE_Z - 0.05 and not self._had_contact:
            return True, False

        # Truncated
        if self._step_count >= self.max_episode_steps:
            return False, True

        return False, False

    def _init_renderer(self):
        """Launch the interactive MuJoCo viewer."""
        try:
            import mujoco.viewer
            self._renderer = mujoco.viewer.launch_passive(self.model, self.data)
            # Track the ball body
            ball_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "ball")
            self._renderer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            self._renderer.cam.trackbodyid = ball_id
            self._renderer.cam.distance = 4.0
            self._renderer.cam.azimuth = 135
            self._renderer.cam.elevation = -20
        except Exception as e:
            print(f"[PingPongEnv] Viewer unavailable: {e}")
            self._renderer = None
