"""
PingPongEnv — Gymnasium environment for ping pong robot training.

Observation (18-D cartesian / 24-D joints):
    ball_pos      (3)  — current ball position in world frame [m]
    ball_vel      (3)  — current ball linear velocity in world frame [m/s]
    racket_pos    (3)  — racket center position in world frame [m]
    racket_rpy    (3)  — racket orientation as Roll-Pitch-Yaw [rad]
    racket_vel    (3)  — racket linear velocity in world frame [m/s]
    racket_angvel (3)  — racket angular velocity in world frame [rad/s]
    [joint_pos    (6)] — joint positions [rad], only in joints mode
                       (converted from sensor quaternion)

Action (6-D, normalized in [-1, 1]):
    action_mode="cartesian" (default):
        Delta racket displacement: [Δx, Δy, Δz, Δroll, Δpitch, Δyaw]
        Mapped to [-CART_DELTA_POS/ROT, +CART_DELTA_POS/ROT], added to current pose.
        Result clipped to workspace bounds, then mapped to joint targets via analytic IK.
    action_mode="joints":
        Delta joint angles: [Δwaist, Δshoulder, Δelbow, Δx_wrist, Δy_wrist, Δz_wrist]
        Mapped to [-JOINTS_DELTA_BOUND, +JOINTS_DELTA_BOUND] and added to current ctrl.
        Result clipped to JOINT_LOW/HIGH.

Reward (dense + sparse):
    r_approach       — negative distance ball↔racket, scaled; encourages reaching
    r_contact        — bonus at moment of racket-ball contact
    r_ball_vel       — one-shot at first contact: reward proportional to ball velocity toward opponent
                       (breaks "escort" behavior — escort gives ≈0, hard hit gives up to ~50)
    r_net_cross      — one-shot when ball crosses x=0 heading to opponent side after contact
    r_landing        — large bonus if ball lands on opponent half [0, -1.37] × [-0.7625, 0.7625]
    r_alive          — small step penalty to encourage efficiency
    penalty_oob      — if ball exits play volume without contact

Episode termination (failure):
    • Double racket hit: two separate contacts without the ball bouncing on opponent's side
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
from scipy.spatial.transform import Rotation as _Rotation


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
_SENS_CONTACT       = 10  # dim=1
_SENS_RACKET_VEL    = 11  # dim=3 — velocità lineare del sito racchetta
_SENS_RACKET_ANGVEL = 12  # dim=3 — velocità angolare del sito racchetta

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

# Max delta per control step in cartesian mode — derivato da JOINTS_DELTA_BOUND e geometria braccio.
#   Rotazione Δq alla spalla con segmento L2=0.70 m → spostamento racchetta ≈ L2 × Δq
#   CART_DELTA_POS = JOINTS_DELTA_BOUND × L2 = 0.2 × 0.70 = 0.14 m/step → 7 m/s a 50 Hz
#   CART_DELTA_ROT = JOINTS_DELTA_BOUND               = 0.2 rad/step    → 10 rad/s a 50 Hz
_L2 = 0.70   # lunghezza upper arm [m], usata solo per derivare CART_DELTA_POS
CART_DELTA_POS = JOINTS_DELTA_BOUND * _L2   # 0.14 m/step
CART_DELTA_ROT = JOINTS_DELTA_BOUND         # 0.20 rad/step

_OBS_DIM_BASE    = 3 + 3 + 3 + 3 + 3 + 3   # ball_pos + ball_vel + racket_pos + racket_rpy + racket_vel + racket_angvel
_OBS_DIM_JOINTS  = _OBS_DIM_BASE + 6   # + joint_pos (solo joint mode)

# Reward weights
W_APPROACH      = 0.3
W_PROXIMITY     = 2.0   # esponenziale: picco quando racchetta tocca la palla
PROXIMITY_SCALE = 0.4   # metro: distanza di decadimento del bonus prossimità
W_CONTACT        = 50.0
W_BALL_VEL_X     = 5.0    # reward per m/s di velocità palla verso avversario al primo contatto
                           # a 10 m/s → +50 (= W_CONTACT), a 0 m/s → 0 (escort non guadagna nulla)
W_NET_CROSS      = 100.0   # one-shot quando la palla supera x=0 dopo il contatto
W_OPP_APPROACH   = 5.0    # [Fix2] dense shaping: reward per step quando la palla è vicina al tavolo avversario
OPP_APPROACH_SCALE = 0.40  # [Fix2] [m] raggio di decadimento: exp(-dist/0.40) → 37% a 40 cm dal bordo
W_LANDING        = 500.0
W_ALIVE         = -0.005
PENALTY_OOB          = -5.0
PENALTY_FLOOR        = -3.0
PENALTY_ARM_HIT      = -5.0
PENALTY_RACKET_TABLE = -5.0  # racchetta tocca il tavolo → fallo fisico
PENALTY_RACKET_TORSO = -5.0  # racchetta tocca il torso → fallo fisico
PENALTY_DOUBLE_BOUNCE = -3.0
PENALTY_DOUBLE_HIT   = -10.0   # secondo contatto racchetta → fallo ping pong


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
        sim_freq_hz: int = 1000,       # 1000 Hz → 20 steps × 1ms = 20ms/ctrl = 50 Hz ✓
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        realtime_factor: float = 0.0,  # 1.0 = real time, 0.5 = half speed, 0.0 = unlimited
        action_mode: str = "cartesian",  # "cartesian" or "joints"
        difficulty: float = 1.0,        # 0.0 = easy (slow balls, weak spin), 1.0 = full range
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
        self._table_opp_geom_id = _gid("table_opp")   # [Fix1] per rilevazione landing via contatto
        self._arm_geom_ids      = frozenset(
            _gid(n) for n in ("torso_col", "upper_arm_geom", "lower_arm_geom", "handle_geom")
        )
        self._torso_col_geom_id = _gid("torso_col")  # per rilevare racket→torso

        # ── Sensor slice cache (evita sensor_adr lookup + .copy() ad ogni step) ─
        _m = self.model
        self._sl_ball_pos      = slice(_m.sensor_adr[_SENS_BALL_POS],      _m.sensor_adr[_SENS_BALL_POS] + 3)
        self._sl_ball_vel      = slice(_m.sensor_adr[_SENS_BALL_VEL],      _m.sensor_adr[_SENS_BALL_VEL] + 3)
        self._sl_racket_pos    = slice(_m.sensor_adr[_SENS_RACKET_POS],    _m.sensor_adr[_SENS_RACKET_POS] + 3)
        self._sl_racket_quat   = slice(_m.sensor_adr[_SENS_RACKET_QUAT],   _m.sensor_adr[_SENS_RACKET_QUAT] + 4)
        self._sl_racket_vel    = slice(_m.sensor_adr[_SENS_RACKET_VEL],    _m.sensor_adr[_SENS_RACKET_VEL] + 3)
        self._sl_racket_angvel = slice(_m.sensor_adr[_SENS_RACKET_ANGVEL], _m.sensor_adr[_SENS_RACKET_ANGVEL] + 3)
        self._sl_joints        = slice(_m.sensor_adr[_SENS_Q_WAIST],       _m.sensor_adr[_SENS_Q_Z_WRIST] + 1)

        # ── Timing ──────────────────────────────────────────────────────────
        self.max_episode_steps = max_episode_steps
        self._sim_steps_per_ctrl = int(sim_freq_hz / control_freq_hz)  # 10 @ 500 Hz/50 Hz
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
        obs_dim = _OBS_DIM_JOINTS if action_mode == "joints" else _OBS_DIM_BASE
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        # ── Action scaling bounds ─────────────────────────────────────────
        if action_mode == "cartesian":
            self._act_low  = np.array([-CART_DELTA_POS, -CART_DELTA_POS, -CART_DELTA_POS,
                                       -CART_DELTA_ROT, -CART_DELTA_ROT, -CART_DELTA_ROT], dtype=np.float32)
            self._act_high = np.array([ CART_DELTA_POS,  CART_DELTA_POS,  CART_DELTA_POS,
                                        CART_DELTA_ROT,  CART_DELTA_ROT,  CART_DELTA_ROT], dtype=np.float32)
        else:
            self._act_low  = np.full(6, -JOINTS_DELTA_BOUND, dtype=np.float32)
            self._act_high = np.full(6,  JOINTS_DELTA_BOUND, dtype=np.float32)

        # ── Episode state ────────────────────────────────────────────────
        self._had_contact            = False
        self._prev_dist              = None
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._prev_racket_contact    = False   # per rilevazione rising-edge
        self._racket_hit_count       = 0       # conteggio colpi distinti alla racchetta
        self._net_crossed            = False   # True dopo che la palla supera x=0 post-contatto
        self._arm_hit                = False
        self._floor_hit              = False
        self._rng                    = np.random.default_rng(seed)
        self._prev_ball_x: float     = 0.0   # x palla allo step precedente (per net crossing)
        self._difficulty: float      = float(np.clip(difficulty, 0.0, 1.0))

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
        bx, by, bz, vx, vy, vz, spin_lim = self._sample_trajectory()
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qvel[0:3] = [vx, vy, vz]

        # Random topspin/backspin/sidespin (intensità scalata dalla difficoltà)
        wx = self._rng.uniform(-spin_lim, spin_lim)
        wy = self._rng.uniform(-spin_lim, spin_lim)
        wz = self._rng.uniform(-spin_lim * 0.5, spin_lim * 0.5)
        self.data.qvel[3:6] = [wx, wy, wz]

        mujoco.mj_forward(self.model, self.data)

        # ── Episode bookkeeping ──────────────────────────────────────────
        self._step_count             = 0
        self._had_contact            = False
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._prev_racket_contact    = False
        self._racket_hit_count       = 0
        self._net_crossed            = False
        self._arm_hit                = False
        self._floor_hit              = False
        self._racket_table_hit       = False
        self._racket_torso_hit       = False

        sd = self.data.sensordata
        ball_pos   = sd[self._sl_ball_pos]
        racket_pos = sd[self._sl_racket_pos]
        self._prev_dist   = float(np.linalg.norm(ball_pos - racket_pos))
        self._prev_ball_x = float(ball_pos[0])

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        # Post-contatto: braccio congelato nella posizione del tocco.
        # Le azioni successive non influenzano più nulla: il credit assignment
        # delle reward da contatto/rete/atterraggio torna pulitamente alle
        # azioni pre-contatto via discounting di Bellman.
        if not self._had_contact:
            denorm = self._denormalize_action(action)
            if self._action_mode == "cartesian":
                _sd_pre     = self.data.sensordata
                racket_pos  = _sd_pre[self._sl_racket_pos]
                racket_rpy  = _quat_to_rpy(_sd_pre[self._sl_racket_quat])
                new_pose    = np.concatenate([racket_pos, racket_rpy]) + denorm
                new_pose[0] = np.clip(new_pose[0], *RACKET_X)
                new_pose[1] = np.clip(new_pose[1], *RACKET_Y)
                new_pose[2] = np.clip(new_pose[2], *RACKET_Z)
                new_pose[3] = np.clip(new_pose[3], *RACKET_ROLL)
                new_pose[4] = np.clip(new_pose[4], *RACKET_PITCH)
                new_pose[5] = np.clip(new_pose[5], *RACKET_YAW)
                joint_targets = self._cartesian_to_joints(new_pose, elbow_up=False)
            else:
                joint_targets = np.clip(self.data.ctrl + denorm, JOINT_LOW, JOINT_HIGH)
            self.data.ctrl[:] = joint_targets

        # ── Simulate one control period, accumulate contacts ─────────────
        _t0 = time.monotonic()
        contact_racket       = False
        contact_arm          = False
        contact_floor        = False
        table_own_contact    = False
        contact_table_opp    = False
        contact_racket_table = False
        contact_racket_torso = False

        # Copia geom ID in locali: evita 20× lookup attributo per control step
        _ball_id      = self._ball_geom_id
        _racket_id    = self._racket_geom_id
        _floor_id     = self._floor_geom_id
        _own_id       = self._table_own_geom_id
        _opp_id       = self._table_opp_geom_id
        _arm_ids      = self._arm_geom_ids
        _torso_col_id = self._torso_col_geom_id
        _model     = self.model
        _data      = self.data

        for _ in range(self._sim_steps_per_ctrl):
            mujoco.mj_step(_model, _data)
            for i in range(_data.ncon):
                _c = _data.contact[i]
                g1 = _c.geom1
                g2 = _c.geom2
                if g1 == _ball_id or g2 == _ball_id:
                    other = g2 if g1 == _ball_id else g1
                    if other == _racket_id:       contact_racket    = True
                    elif other in _arm_ids:       contact_arm       = True
                    elif other == _own_id:        table_own_contact = True
                    elif other == _opp_id:        contact_table_opp = True
                    elif other == _floor_id:      contact_floor     = True
                elif g1 == _racket_id or g2 == _racket_id:
                    other = g2 if g1 == _racket_id else g1
                    if other == _own_id or other == _opp_id:
                        contact_racket_table = True
                    elif other == _torso_col_id:
                        contact_racket_torso = True

        self._step_count += 1

        # ── Rising-edge detection per contatti racchetta ─────────────────
        racket_edge = contact_racket and not self._prev_racket_contact
        self._prev_racket_contact = contact_racket
        if racket_edge:
            self._racket_hit_count += 1

        # Primo contatto: registra velocità palla per reward direzionale
        first_contact = racket_edge and (self._racket_hit_count == 1)
        if first_contact:
            self._had_contact = True

        # Latch failure flags
        if contact_arm:
            self._arm_hit = True
        if contact_floor:
            self._floor_hit = True
        if contact_racket_table:
            self._racket_table_hit = True
        if contact_racket_torso:
            self._racket_torso_hit = True

        # Own-side bounce counter: rising edge per control step
        if table_own_contact and not self._prev_table_own_contact:
            self._own_bounce_count += 1
        self._prev_table_own_contact = table_own_contact

        # ── Read state ───────────────────────────────────────────────────
        sd = self.data.sensordata
        ball_pos    = sd[self._sl_ball_pos]
        ball_vel    = sd[self._sl_ball_vel]
        racket_pos  = sd[self._sl_racket_pos]
        racket_quat = sd[self._sl_racket_quat]

        reward, info = self._compute_reward(
            ball_pos, ball_vel, racket_pos, racket_quat, first_contact, contact_table_opp
        )
        self._prev_ball_x = float(ball_pos[0])   # aggiorna dopo reward (usato al prossimo step)
        terminated, truncated = self._check_done(ball_pos, contact_table_opp)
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

    def set_difficulty(self, difficulty: float) -> None:
        self._difficulty = float(np.clip(difficulty, 0.0, 1.0))

    # ════════════════════════════════════════════════════════════════════════
    # Internal helpers
    # ════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        sd = self.data.sensordata
        parts = [
            sd[self._sl_ball_pos],
            sd[self._sl_ball_vel],
            sd[self._sl_racket_pos],
            _quat_to_rpy(sd[self._sl_racket_quat]),
            sd[self._sl_racket_vel],
            sd[self._sl_racket_angvel],
        ]
        if self._action_mode == "joints":
            parts.append(sd[self._sl_joints])
        return np.concatenate(parts).astype(np.float32)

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
        # difficulty=0: solo palle lente (t_min=0.55s), spin debole (5 rad/s)
        # difficulty=1: range completo (t_min=0.30s), spin pieno (25 rad/s)
        _T_MIN_EASY = 0.55
        t_min   = _T_MIN_EASY - self._difficulty * (_T_MIN_EASY - _T_FLIGHT[0])
        spin_lim = 5.0 + self._difficulty * (LAUNCH_SPIN - 5.0)

        rng = self._rng
        for _ in range(300):
            x0 = rng.uniform(*_SPAWN_X)
            y0 = rng.uniform(*_SPAWN_Y)
            z0 = rng.uniform(*_SPAWN_Z)
            xT = rng.uniform(*_LAND_X)
            yT = rng.uniform(*_LAND_Y)
            t  = rng.uniform(t_min, _T_FLIGHT[1])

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

            return x0, y0, z0, vx, vy, vz, spin_lim

        # Fallback: guaranteed safe trajectory
        x0, y0, z0 = -0.60, 0.0, TABLE_Z + 0.40
        xT, yT, t  =  0.50, 0.0, 0.55
        vx = (xT - x0) / t
        vy = 0.0
        vz = (TABLE_Z - z0) / t + 0.5 * _G * t
        return x0, y0, z0, vx, vy, vz, spin_lim

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        t = (action + 1.0) / 2.0
        return self._act_low + t * (self._act_high - self._act_low)

    def _cartesian_to_joints(self, cart: np.ndarray, elbow_up: bool = True) -> np.ndarray:
        """
        Analytic IK for the 6-DOF arm (spherical-wrist decoupling).

        Kinematic chain (base frame, yaw=π in world):
          shoulder at [0, 0, L1=1.60], arm links extend along -x at q=0.
          Wrist (x/y/z joints) co-located at end of L2+L3 chain.
          Racket center at -0.18 m along wrist x-axis.

        cart      = [x_w, y_w, z_w, roll, pitch, yaw]  (world frame, racket center)
        elbow_up  = True  → q_elbow > 0 (elbow bends upward, default)
                    False → q_elbow < 0 (elbow bends downward, better for torso zone)
        """
        x_w, y_w, z_w, roll, pitch, yaw = cart

        # Step 1: desired end-effector orientation in world frame (extrinsic XYZ = ZYX intrinsic)
        R_des_world = _Rotation.from_euler('xyz', [roll, pitch, yaw])

        # Step 2: wrist-center = racket + 0.18 * wrist_x_axis_in_world
        #   racket_link is at pos="-0.18 0 0" in handle frame, so:
        #   p_racket = p_wrist - 0.18 * R_des[:, 0]  →  p_wrist = p_racket + 0.18 * R_des[:, 0]
        L_handle = 0.18
        wrist_x_world = R_des_world.as_matrix()[:, 0]
        p_wrist_world = np.array([x_w, y_w, z_w]) + L_handle * wrist_x_world

        # Step 3: transform wrist center to base frame
        #   base_link at world [1.60, 0, 0] with R_z(π): x_base=-x_world, y_base=-y_world
        x_r = -(p_wrist_world[0] - 1.60)
        y_r = -p_wrist_world[1]
        z_r =  p_wrist_world[2]

        L1 = 1.60   # shoulder height
        L2 = 0.70   # upper arm
        L3 = 0.70   # forearm

        r_xy  = np.hypot(x_r, y_r)
        z_eff = z_r - L1
        r_eff = max(r_xy, 1e-3)

        # Step 4: waist angle — arm extends along -x in base frame at q_waist=0
        #   wrist_base.xy = R_z(q_waist) @ [-r_eff, 0] → q_waist = arctan2(-y_r, -x_r)
        q_waist = np.arctan2(-y_r, -x_r)

        # Step 5: 2R IK in the arm plane
        D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2 * L2 * L3), -1.0, 1.0)
        q_elbow    = np.arccos(D) if elbow_up else -np.arccos(D)
        q_shoulder = (np.arctan2(z_eff, r_eff)
                      - np.arctan2(L3 * np.sin(q_elbow), L2 + L3 * np.cos(q_elbow)))

        # Step 6: wrist decoupling — R_wrist = R_arm^T @ R_des_base
        #   R_arm in base frame: R_z(q_waist) @ R_y(q_shoulder) @ R_y(q_elbow)
        #   R_des_base = R_z(π) @ R_des_world  (R_z(π) is symmetric = its own transpose)
        R_arm = (_Rotation.from_euler('z', q_waist) *
                 _Rotation.from_euler('y', q_shoulder) *
                 _Rotation.from_euler('y', q_elbow))
        R_des_base = _Rotation.from_euler('z', np.pi) * R_des_world
        R_wrist = R_arm.inv() * R_des_base
        # Wrist joints are intrinsic XYZ (x_wrist→y_wrist→z_wrist in body axes)
        q_x_wrist, q_y_wrist, q_z_wrist = R_wrist.as_euler('XYZ')

        q_x_wrist = np.clip(q_x_wrist, *RACKET_ROLL)
        q_y_wrist = np.clip(q_y_wrist, *RACKET_PITCH)
        q_z_wrist = np.clip(q_z_wrist, *RACKET_YAW)

        joints = np.array([q_waist, q_shoulder, q_elbow,
                           q_x_wrist, q_y_wrist, q_z_wrist], dtype=np.float32)
        return np.clip(joints, JOINT_LOW, JOINT_HIGH).astype(np.float32)

    def _cartesian_to_joints_7dof(
        self,
        cart: np.ndarray,
        ball_pos: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Analytic IK per il braccio a 7 DOF con arm-angle parameterization.

        Catena cinematica (base frame, yaw=π in world):
          waist(z) → shoulder_pitch(y) → shoulder_roll(x_arm)  ← DOF EXTRA
          → elbow_pitch(y_arm) → x_wrist → y_wrist → z_wrist

        Il giunto shoulder_roll crea 1 DOF di ridondanza: per una qualsiasi
        posizione del centro polso esiste una famiglia 1-parametrica di soluzioni
        parameterizzate dall'arm-angle ψ (rotazione del piano del braccio attorno
        all'asse spalla→polso).  Qui ψ viene scelto automaticamente per tenere
        il gomito LONTANO dalla palla, riducendo il rischio di arm hit nella
        zona torso.

        NOTE — per usare questo metodo servono anche:
          • nuovo giunto shoulder_roll nel MJCF (tra shoulder e elbow)
          • HOME_QPOS a 7 elementi  (aggiungere 0.0 in posizione 2)
          • JOINT_LOW/HIGH a 7 elementi (aggiungere ±SHOULDER_ROLL_LIM)
          • data.ctrl di dimensione 7 (automatico dopo cambio MJCF)
          • in joints mode: azione e osservazione a 7 DOF (rompe i pesi)
          • in cartesian mode: azione e osservazione INVARIATE  ← compatibile
        """
        x_w, y_w, z_w, roll, pitch, yaw = cart

        # ── Step 1: orientazione desiderata + centro polso ─────────────────
        R_des_world   = _Rotation.from_euler('xyz', [roll, pitch, yaw])
        L_handle      = 0.18
        p_wrist_world = (np.array([x_w, y_w, z_w])
                         + L_handle * R_des_world.as_matrix()[:, 0])

        # ── Step 2: trasformazione in base frame (identica alla 6-DOF) ─────
        x_r = -(p_wrist_world[0] - 1.60)
        y_r = -p_wrist_world[1]
        z_r =  p_wrist_world[2]

        L1, L2, L3 = 1.60, 0.70, 0.70
        p_shoulder = np.array([0.0, 0.0, L1])
        p_wrist_b  = np.array([x_r, y_r, z_r])

        # ── Step 3: vettore spalla→polso ───────────────────────────────────
        v_sw = p_wrist_b - p_shoulder
        d    = float(np.linalg.norm(v_sw))
        d    = max(d, 1e-6)
        e_sw = v_sw / d                         # versore spalla→polso

        # ── Step 4: angolo di gomito (invariante rispetto a ψ) ─────────────
        # La distanza spalla-polso determina univocamente q_elbow tramite
        # la legge dei coseni — l'arm-angle non cambia questa relazione.
        D_elbow = np.clip((d**2 - L2**2 - L3**2) / (2 * L2 * L3), -1.0, 1.0)
        q_elbow = np.arccos(D_elbow)            # elbow-up, coerente con 6-DOF

        # ── Step 5: frame di riferimento per l'arm-angle ψ ─────────────────
        # q_waist iniziale (dal polso, come nel 6-DOF) serve per definire
        # l'asse y del piano del braccio — il riferimento per ψ=0.
        q_waist_init = np.arctan2(-y_r, -x_r)
        # e_arm_perp: asse y del frame braccio dopo la rotazione waist —
        #             è la direzione "laterale" (fuori dal piano del braccio).
        e_arm_perp = np.array([-np.sin(q_waist_init), np.cos(q_waist_init), 0.0])
        # e_ref: direzione "elbow-up" nel piano del braccio, perpendicolare a e_sw.
        #        cross(e_sw, e_arm_perp) riproduce la soluzione elbow-up del 6-DOF
        #        quando ψ=0 (il segno è critico: inverso di cross(e_arm_perp, e_sw)).
        e_ref = np.cross(e_sw, e_arm_perp)
        e_ref_norm = np.linalg.norm(e_ref)
        if e_ref_norm < 1e-6:                   # e_sw quasi parallelo a e_arm_perp
            e_ref = np.array([0.0, 0.0, -1.0])  # fallback verso il basso
        else:
            e_ref = e_ref / e_ref_norm
        # e_perp = e_arm_perp: ψ positivo porta il gomito nel senso di e_arm_perp
        e_perp = e_arm_perp

        # ── Step 6: scelta di ψ per evitare l'arm hit ──────────────────────
        # Strategia: swing del gomito nella direzione OPPOSTA alla y della palla
        # (in world frame) → gomito si allontana dalla palla.
        # Offset extra nella zona torso (x_r piccolo) anche quando la palla è centrata.
        if ball_pos is not None:
            psi = float(np.clip(float(ball_pos[1]) * 1.5, -np.pi / 3, np.pi / 3))
            if abs(x_r) < 0.5:                  # zona torso: spinta laterale fissa
                direction = np.sign(psi) if abs(psi) > 1e-6 else 1.0
                psi = float(np.clip(psi + direction * 0.40, -np.pi / 3, np.pi / 3))
        else:
            psi = 0.0                            # nessun hint → piano 6-DOF (ψ=0)

        # ── Step 7: posizione del gomito in base frame ─────────────────────
        # Il gomito si trova sul cerchio di centro (p_shoulder + proj e_sw)
        # con raggio L2*sin(alpha), dove alpha è l'angolo spalla del triangolo.
        cos_alpha = np.clip((d**2 + L2**2 - L3**2) / (2 * d * L2), -1.0, 1.0)
        alpha     = np.arccos(cos_alpha)
        # e_n: versore dalla retta spalla-polso verso il gomito, ruotato di ψ
        e_n     = np.cos(psi) * e_ref + np.sin(psi) * e_perp
        p_elbow = p_shoulder + L2 * (np.cos(alpha) * e_sw + np.sin(alpha) * e_n)

        # ── Step 8: q_waist dalla direzione orizzontale del gomito ──────────
        q_waist = np.arctan2(-p_elbow[1], -p_elbow[0])

        # ── Step 9: q_shoulder_pitch dalla direzione dell'avambraccio ───────
        v_ua    = (p_elbow - p_shoulder) / L2   # versore upper arm, base frame
        R_w_inv = _Rotation.from_euler('z', -q_waist)
        v_ua_arm = R_w_inv.apply(v_ua)          # in post-waist frame (y ≈ 0)
        q_shoulder_pitch = np.arctan2(v_ua_arm[2], -v_ua_arm[0])

        # ── Step 10: q_shoulder_roll dalla direzione del forearm ────────────
        # Nel frame post-(waist + shoulder_pitch), il forearm segue:
        #   v_fa = R_x(q_sr) @ R_y(q_ep) @ [-1,0,0]
        #        = [-cos(q_ep),  -sin(q_sr)*sin(q_ep),  cos(q_sr)*sin(q_ep)]
        # Dalla componente y e z di v_fa in quel frame ricaviamo q_sr.
        v_fa   = (p_wrist_b - p_elbow) / L3     # versore forearm, base frame
        R_arm2 = (_Rotation.from_euler('z', q_waist)
                  * _Rotation.from_euler('y', q_shoulder_pitch))
        v_fa_sp = R_arm2.inv().apply(v_fa)      # in post-(waist+sp) frame
        q_shoulder_roll = np.arctan2(-v_fa_sp[1], v_fa_sp[2])

        # ── Step 11: wrist decoupling (ora include shoulder_roll) ───────────
        R_arm_full = (_Rotation.from_euler('z', q_waist)
                      * _Rotation.from_euler('y', q_shoulder_pitch)
                      * _Rotation.from_euler('x', q_shoulder_roll)
                      * _Rotation.from_euler('y', q_elbow))
        R_des_base = _Rotation.from_euler('z', np.pi) * R_des_world
        R_wrist    = R_arm_full.inv() * R_des_base
        q_x_wrist, q_y_wrist, q_z_wrist = R_wrist.as_euler('XYZ')

        # ── Clip ai limiti di giunto ────────────────────────────────────────
        # SHOULDER_ROLL_LIM va aggiunto alle costanti globali e al MJCF.
        SHOULDER_ROLL_LIM = np.pi / 2           # ±90°: range fisicamente sensato
        joints = np.array([
            q_waist, q_shoulder_pitch, q_shoulder_roll, q_elbow,
            q_x_wrist, q_y_wrist, q_z_wrist,
        ], dtype=np.float32)
        low  = np.array([-3.14, -3.14, -SHOULDER_ROLL_LIM, -3.14, -1.6, -1.6, -1.6])
        high = np.array([ 3.14,  3.14,  SHOULDER_ROLL_LIM,  3.14,  1.6,  1.6,  1.6])
        return np.clip(joints, low, high).astype(np.float32)

    def _classify_contacts(self) -> dict:
        """Classify active contacts involving the ball, plus racket-table contacts."""
        result = {"racket": False, "arm": False, "table_own": False, "table_opp": False,
                  "floor": False, "racket_table": False}
        ball_id   = self._ball_geom_id
        racket_id = self._racket_geom_id
        table_ids = (self._table_own_geom_id, self._table_opp_geom_id)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if ball_id in (g1, g2):
                other = g2 if g1 == ball_id else g1
                if other == racket_id:
                    result["racket"] = True
                elif other in self._arm_geom_ids:
                    result["arm"] = True
                elif other == self._table_own_geom_id:
                    result["table_own"] = True
                elif other == self._table_opp_geom_id:   # [Fix1]
                    result["table_opp"] = True
                elif other == self._floor_geom_id:
                    result["floor"] = True
            elif racket_id in (g1, g2):
                other = g2 if g1 == racket_id else g1
                if other in table_ids:
                    result["racket_table"] = True
        return result

    def _compute_reward(
        self,
        ball_pos:          np.ndarray,
        ball_vel:          np.ndarray,
        racket_pos:        np.ndarray,
        racket_quat:       np.ndarray,
        first_contact:     bool,
        contact_table_opp: bool,       # [Fix1] contatto fisico col tavolo avversario
    ) -> tuple[float, dict]:
        reward = 0.0
        info: dict = {}

        # ── 1. Approach + proximity (only before contact) ─────────────────
        if not self._had_contact:
            dist = float(np.linalg.norm(ball_pos - racket_pos))
            r_approach = W_APPROACH * max(self._prev_dist - dist, 0.0)
            self._prev_dist = dist
            reward += r_approach
            info["r_approach"] = r_approach

            r_proximity = W_PROXIMITY * float(np.exp(-dist / PROXIMITY_SCALE))
            reward += r_proximity
            info["r_proximity"] = r_proximity


        # ── 2. Contact bonus + velocità palla ────────────────────────────
        if first_contact:
            reward += W_CONTACT
            info["r_contact"] = W_CONTACT
            # Velocità palla verso il campo avversario (vx < 0 = verso -X).
            # Scoraggia l'escort (palla quasi ferma → 0) e premia il colpo vero.
            # Esempio: 10 m/s → +50 (= W_CONTACT), escort ≈ 0 m/s → +0.
            vel_toward_opp = float(max(0.0, -ball_vel[0]))
            if vel_toward_opp > 0.0:
                r_ball_vel = W_BALL_VEL_X * vel_toward_opp
                reward += r_ball_vel
                info["r_ball_vel"] = r_ball_vel

        # ── 3. Net crossing reward (one-shot dopo il contatto) ──────────────
        if self._had_contact and not self._net_crossed:
            if self._prev_ball_x > 0.0 and ball_pos[0] <= 0.0:
                self._net_crossed = True
                reward += W_NET_CROSS   # [Fix3] era 100, ora 30
                info["r_net_cross"] = W_NET_CROSS

        # ── 3b. Dense shaping: palla vicina al tavolo avversario [Fix2] ───
        # Attivo solo dopo il contatto, quando la palla è sul lato avversario.
        # Guida l'agente a puntare al tavolo ricompensando la vicinanza all'area
        # bersaglio ad ogni step — riempie il vuoto di reward tra rete e atterraggio.
        # exp(-dist / scale): 100% sopra/dentro il tavolo, 37% a 40 cm dal bordo.
        if self._had_contact and ball_pos[0] < 0.0:
            dx = float(max(0.0, TABLE_OPP_X[0] - ball_pos[0],
                                ball_pos[0] - TABLE_OPP_X[1]))
            dy = float(max(0.0, TABLE_Y[0] - ball_pos[1],
                                ball_pos[1] - TABLE_Y[1]))
            dist_to_opp = float(np.sqrt(dx * dx + dy * dy))
            r_opp_approach = W_OPP_APPROACH * float(np.exp(-dist_to_opp / OPP_APPROACH_SCALE))
            reward += r_opp_approach
            info["r_opp_approach"] = r_opp_approach

        # ── 4. Landing reward — rilevato via contatto fisico [Fix1] ──────
        # Sostituisce il vecchio check posizionale (z ± 0.05 ogni 20ms) che
        # mancava le palle veloci (>10 m/s scendono >20 cm per step di controllo).
        # Il contatto è campionato ogni 1 ms dentro il loop di simulazione.
        if self._had_contact and contact_table_opp:
            reward += W_LANDING
            info["r_landing"] = W_LANDING
            info["success"] = True

        # ── 5. Failure penalties ──────────────────────────────────────────
        oob = (
            ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
            ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
            ball_pos[2] < OOB_Z[0] or ball_pos[2] > OOB_Z[1]
        )
        if oob:
            reward += PENALTY_OOB
            info["penalty_oob"] = PENALTY_OOB
        if self._floor_hit:
            reward += PENALTY_FLOOR
            info["penalty_floor"] = PENALTY_FLOOR
        if self._arm_hit:
            reward += PENALTY_ARM_HIT
            info["penalty_arm"] = PENALTY_ARM_HIT
        if self._racket_table_hit:
            reward += PENALTY_RACKET_TABLE
            info["penalty_racket_table"] = PENALTY_RACKET_TABLE
        if self._racket_torso_hit:
            reward += PENALTY_RACKET_TORSO
            info["penalty_racket_torso"] = PENALTY_RACKET_TORSO
        if self._own_bounce_count >= 2:
            reward += PENALTY_DOUBLE_BOUNCE
            info["penalty_double_bounce"] = PENALTY_DOUBLE_BOUNCE

        # Doppio tocco racchetta → fallo ping pong
        if self._racket_hit_count >= 2:
            reward += PENALTY_DOUBLE_HIT
            info["penalty_double_hit"] = PENALTY_DOUBLE_HIT

        # ── 6. Step penalty ───────────────────────────────────────────────
        reward += W_ALIVE
        info["r_alive"] = W_ALIVE

        return float(reward), info

    def _check_done(self, ball_pos: np.ndarray, contact_table_opp: bool) -> tuple[bool, bool]:
        """
        Returns (terminated, truncated).
        terminated = natural episode end (success or failure).
        truncated  = max steps reached.
        """
        # Success: ball touches opponent table after racket contact [Fix1]
        # Rilevato via contatto fisico (1 ms) invece del vecchio check posizionale (20 ms).
        if self._had_contact and contact_table_opp:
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

        # Failure: secondo contatto racchetta → fallo ping pong
        if self._racket_hit_count >= 2:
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
            self._renderer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._renderer.cam.distance  = 5.5
            self._renderer.cam.azimuth   = 160
            self._renderer.cam.elevation = -20
            self._renderer.cam.lookat[:] = [0.0, 0.0, 0.85]
        except Exception as e:
            print(f"[PingPongEnv] Viewer unavailable: {e}")
            self._renderer = None
