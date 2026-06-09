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
    r_contact        — bonus at moment of racket-ball contact (zero if edge foul)
    r_ball_vel       — one-shot at first contact: reward proportional to ball velocity toward opponent
                       (breaks "escort" behavior — escort gives ≈0, hard hit gives up to ~50)
    r_pred_landing   — one-shot at first contact: Gaussian reward (W_PRED=200) centered on opponent table
                       center based on parabolic prediction of ball landing position (PRED_SCALE=0.50 m)
    r_net_cross      — one-shot when ball crosses x=0 heading to opponent side after contact
    r_landing        — large bonus if ball lands on opponent half [0, -1.37] × [-0.7625, 0.7625]
    r_alive          — small step penalty to encourage efficiency
    penalty_oob      — if ball exits play volume without contact

Episode termination (failure):
    • Ball touches racket or arm before first bounce on robot's own half (pre-bounce foul)
    • Double racket hit: two separate contacts without the ball bouncing on opponent's side
    • Double bounce on robot's own half (table_own)
    • Ball touches any arm geom except the racket
    • Ball touches the floor (only penalized if robot had already contacted the ball)
    • Ball goes out of bounds (only penalized if robot had already contacted the ball)
    • Max steps reached

Episode termination (success):
    • Ball lands on opponent half after racket contact
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import NamedTuple, Optional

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
_T_FLIGHT = (0.35, 0.65)            # time of flight spawn→landing [s]
LAUNCH_SPIN = 25.0                   # max angular speed [rad/s]
_G = 9.81
_VX_MIN      = 0.4                  # min forward velocity [m/s]
_VX_MAX      = 5.5                  # max forward velocity [m/s]
_SPEED_MAX   = 7.5                  # max total ball speed [m/s]
_MAX_XY_DEG  = 50.0                 # max angle from X axis in XY plane [deg]: evita traiettorie quasi parallele all'asse Y
_TAN_MAX_XY  = np.tan(np.radians(_MAX_XY_DEG))

# IK home configuration [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
# waist=0: arm faces the field; racket ≈ (0.75, 0, 1.09) — center field, 33 cm above table
# base_link euler=0 → waist=0 aligns with -x_world (toward table)
HOME_QPOS = np.array([0.0, 0.5, -1.8, 0.0, 0.0, 0.0], dtype=np.float32)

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
W_OPP_APPROACH   = 15.0   # dense shaping: reward per step quando la palla è vicina al tavolo avversario
OPP_APPROACH_SCALE = 0.40  # [m] raggio di decadimento: exp(-dist/0.40) → 37% a 40 cm dal bordo
W_LANDING        = 500.0
W_PRED           = 200.0   # one-shot al primo contatto: gaussiana sul landing previsto
PRED_SCALE       = 0.50    # [m] raggio di decadimento: 37% a 50 cm dal centro tavolo avversario
W_ALIVE         = -0.005
PENALTY_OOB          = -5.0
PENALTY_FLOOR        = -25.0
PENALTY_ARM_HIT      = -5.0
PENALTY_RACKET_TABLE = -5.0  # racchetta tocca il tavolo → fallo fisico
PENALTY_RACKET_TORSO = -5.0  # racchetta tocca il torso → fallo fisico
PENALTY_DOUBLE_BOUNCE    = -3.0
PENALTY_DOUBLE_HIT       = -10.0   # secondo contatto racchetta → fallo ping pong
PENALTY_PREBOUNCE_HIT    = -10.0   # racchetta/braccio toccati prima del rimbalzo sul campo proprio → fallo

# Edge-foul detector: uses the MuJoCo contact normal projected onto the cylinder axis (Y body).
# Cylinder axis = Y body (disc axis, perpendicular to the two rubber faces).
# Valid hit:  ball hits a flat circular face   → normal ≈ ±Y, |n·Y| ≈ 1.00 → VALID
# Edge foul:  ball hits the curved rim (disc thickness from X direction)
#                                              → normal radial in XZ, |n·Y| ≈ 0.00 → FOUL
# Rim transition (between flat face and curved surface):  |n·Y| ≈ 0.53 → FOUL
# Threshold at 0.7 catches both the curved surface and the rim, not the flat face.
# Diagnostic (edge_contact_diagnostic.py): curved=0.00, rim=0.53, flat=1.00.
EDGE_FOUL_THRESHOLD = 0.7


class _ContactResult(NamedTuple):
    """All contact events accumulated over one control period (sim_steps_per_ctrl steps at 1 kHz)."""
    racket:              bool                   # ball touched racket face
    arm:                 bool                   # ball touched arm body (not racket)
    floor:               bool                   # ball touched floor
    table_own:           bool                   # ball touched robot's own table half
    table_opp:           bool                   # ball touched opponent's table half
    racket_table:        bool                   # racket touched table (physical foul)
    racket_torso:        bool                   # racket touched torso (physical foul)
    first_racket_normal: Optional[np.ndarray]   # contact.frame[:3] at rising edge of first hit
    bounce_capture:      Optional[np.ndarray]   # ball_pos at first own-table bounce (diagnostics)


def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] → Roll-Pitch-Yaw [rad]."""
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float32)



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
                Path(__file__).resolve().parents[1] / "models" / "ping_pong.xml"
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
        self._table_opp_geom_id = _gid("table_opp")   # used at 1kHz to detect landing (faster than positional check)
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
        self._prebounce_racket_hit   = False   # palla toccata da racchetta/braccio prima del rimbalzo sul proprio campo
        self._rng                    = np.random.default_rng(seed)
        self._prev_ball_x: float     = 0.0   # x palla allo step precedente (per net crossing)
        self._difficulty: float      = float(np.clip(difficulty, 0.0, 2.0))
        self._ball_flight_time: float = 0.0  # tempo di volo spawn→primo rimbalzo [s]
        self._second_contact_pos:  Optional[np.ndarray] = None
        self._second_contact_type: str = ""   # "racket" | "arm" | "table"
        self._landing_pos:  Optional[np.ndarray] = None
        self._landing_type: str = ""           # "opp_table" | "oob" | "floor" | "own_table"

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

    def seed(self, seed=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return [seed]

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
        bx, by, bz, vx, vy, vz, spin_lim, t_flight = self._sample_trajectory()
        self._ball_flight_time = t_flight
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qvel[0:3] = [vx, vy, vz]

        # Random topspin/backspin/sidespin (intensità scalata dalla difficoltà)
        wx = self._rng.uniform(-spin_lim, spin_lim)
        wy = self._rng.uniform(-spin_lim, spin_lim)
        wz = self._rng.uniform(-spin_lim * 0.5, spin_lim * 0.5)
        self.data.qvel[3:6] = [wx, wy, wz]
        self._spawn_spin = float(np.linalg.norm([wx, wy, wz]))

        mujoco.mj_forward(self.model, self.data)

        # ── Episode bookkeeping ──────────────────────────────────────────
        self._step_count             = 0
        self._had_contact            = False
        self._edge_hit               = False  # True if first contact was on flat face / rim
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._prev_racket_contact    = False
        self._racket_hit_count       = 0
        self._net_crossed            = False
        self._arm_hit                = False
        self._floor_hit              = False
        self._prebounce_racket_hit   = False
        self._racket_table_hit               = False
        self._racket_torso_hit               = False
        self._racket_table_penalty_applied   = False
        self._racket_torso_penalty_applied   = False
        self._spawn_pos  = np.array(self.data.qpos[0:3], dtype=np.float32)
        self._bounce_pos: Optional[np.ndarray] = None
        self._second_contact_pos  = None
        self._second_contact_type = ""
        self._landing_pos  = None
        self._landing_type = ""

        sd = self.data.sensordata
        ball_pos   = sd[self._sl_ball_pos]
        racket_pos = sd[self._sl_racket_pos]
        self._prev_dist   = float(np.linalg.norm(ball_pos - racket_pos))
        self._prev_ball_x = float(ball_pos[0])

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        # Post-contact: arm is frozen at the hit position.
        # Bellman discounting correctly assigns contact/net/landing rewards to pre-contact actions.
        if not self._had_contact:
            self._apply_action(action)

        _t0 = time.monotonic()
        cr = self._simulate_and_detect_contacts()
        self._step_count += 1

        # Rising-edge detection: count distinct racket contacts (prevents holding-racket-on-ball exploit)
        racket_edge = cr.racket and not self._prev_racket_contact
        self._prev_racket_contact = cr.racket
        if racket_edge:
            self._racket_hit_count += 1

        first_contact = racket_edge and (self._racket_hit_count == 1)

        # Latch failure flags — persist until episode end
        _arm_first = cr.arm and not self._arm_hit
        if cr.arm:          self._arm_hit          = True
        if cr.floor:        self._floor_hit         = True
        if cr.racket_table: self._racket_table_hit  = True
        if cr.racket_torso: self._racket_torso_hit  = True

        # Pre-bounce foul: braccio o racchetta toccati prima del primo rimbalzo sul campo proprio.
        # Il braccio è fallo in ogni caso; la racchetta è valida solo dopo il rimbalzo su table_own.
        if (_arm_first or first_contact) and self._own_bounce_count == 0:
            self._prebounce_racket_hit = True
            first_contact = False  # colpo non valido — nessun reward di contatto

        if first_contact:
            self._had_contact = True

        # Own-side bounce counter — rising edge only (one count per landing, not per sim step)
        _table_own_new = cr.table_own and not self._prev_table_own_contact
        if _table_own_new:
            self._own_bounce_count += 1
            if self._bounce_pos is None and cr.bounce_capture is not None:
                self._bounce_pos = cr.bounce_capture
        self._prev_table_own_contact = cr.table_own

        # ── Read state ───────────────────────────────────────────────────
        sd = self.data.sensordata
        ball_pos    = sd[self._sl_ball_pos]
        ball_vel    = sd[self._sl_ball_vel]
        racket_pos  = sd[self._sl_racket_pos]
        racket_quat = sd[self._sl_racket_quat]

        reward, info = self._compute_reward(
            ball_pos, ball_vel, racket_pos, racket_quat, first_contact, cr.table_opp,
            first_racket_normal=cr.first_racket_normal,
            arm_first=_arm_first, table_own_new=_table_own_new,
        )
        self._prev_ball_x = float(ball_pos[0])   # aggiorna dopo reward (usato al prossimo step)
        terminated, truncated = self._check_done(ball_pos, cr.table_opp)
        info["landing_pos"]  = self._landing_pos
        info["landing_type"] = self._landing_type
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
        self._difficulty = float(np.clip(difficulty, 0.0, 2.0))

    def _on_sim_step(self, step_idx: int) -> None:
        """Hook chiamato ad ogni mj_step dentro _simulate_and_detect_contacts.
        No-op nel base env; le subclass lo overridano per accedere agli stati intermedi."""
        pass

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

    def _apply_action(self, action: np.ndarray) -> None:
        """Denormalize and write action to MuJoCo ctrl (joint-position targets via PD controller)."""
        denorm = self._denormalize_action(action)
        if self._action_mode == "cartesian":
            sd          = self.data.sensordata
            racket_pos  = sd[self._sl_racket_pos]
            racket_rpy  = _quat_to_rpy(sd[self._sl_racket_quat])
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

    def _simulate_and_detect_contacts(self) -> _ContactResult:
        """
        Run self._sim_steps_per_ctrl MuJoCo steps and classify all contacts into a _ContactResult.

        Geom IDs are cached in locals to avoid repeated attribute lookup in the hot inner loop
        (20 steps × N contacts per step). The first racket-contact normal is captured at the
        rising edge to handle brief contacts that resolve within a single control period.
        """
        contact_racket       = False
        contact_arm          = False
        contact_floor        = False
        table_own_contact    = False
        contact_table_opp    = False
        contact_racket_table = False
        contact_racket_torso = False
        first_racket_normal: Optional[np.ndarray] = None
        bounce_capture:      Optional[np.ndarray] = None

        # Cache geom IDs locally — avoids 20× attribute lookup per control step
        _ball_id      = self._ball_geom_id
        _racket_id    = self._racket_geom_id
        _floor_id     = self._floor_geom_id
        _own_id       = self._table_own_geom_id
        _opp_id       = self._table_opp_geom_id
        _arm_ids      = self._arm_geom_ids
        _torso_col_id = self._torso_col_geom_id
        _model        = self.model
        _data         = self.data

        for _step in range(self._sim_steps_per_ctrl):
            mujoco.mj_step(_model, _data)
            self._on_sim_step(_step)
            for i in range(_data.ncon):
                _c = _data.contact[i]
                g1 = _c.geom1
                g2 = _c.geom2
                if g1 == _ball_id or g2 == _ball_id:
                    other = g2 if g1 == _ball_id else g1
                    if other == _racket_id:
                        # Capture normal on rising edge only, before contact_racket is set
                        if first_racket_normal is None and not contact_racket and not self._prev_racket_contact:
                            first_racket_normal = _c.frame[:3].copy()
                        contact_racket = True
                    elif other in _arm_ids:   contact_arm       = True
                    elif other == _own_id:
                        table_own_contact = True
                        if bounce_capture is None and self._bounce_pos is None and self._own_bounce_count == 0:
                            bounce_capture = _data.sensordata[self._sl_ball_pos].copy()
                    elif other == _opp_id:    contact_table_opp = True  # landing detected at 1kHz
                    elif other == _floor_id:  contact_floor     = True
                elif g1 == _racket_id or g2 == _racket_id:
                    other = g2 if g1 == _racket_id else g1
                    if other == _own_id or other == _opp_id:
                        contact_racket_table = True
                    elif other == _torso_col_id:
                        contact_racket_torso = True

        return _ContactResult(
            racket              = contact_racket,
            arm                 = contact_arm,
            floor               = contact_floor,
            table_own           = table_own_contact,
            table_opp           = contact_table_opp,
            racket_table        = contact_racket_table,
            racket_torso        = contact_racket_torso,
            first_racket_normal = first_racket_normal,
            bounce_capture      = bounce_capture,
        )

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
        # difficulty ∈ [0, 1]: range completo [t_min, 0.65], t_min 0.55→0.30, spin 5→25 rad/s
        # difficulty ∈ [1, 2]: t_min fisso a 0.30, t_max 0.65→0.45 (bias verso palle veloci)
        _T_MIN_EASY = 0.55
        _T_MAX_HARD = 0.45
        d1 = min(self._difficulty, 1.0)
        t_min    = _T_MIN_EASY - d1 * (_T_MIN_EASY - _T_FLIGHT[0])
        spin_lim = 5.0 + d1 * (LAUNCH_SPIN - 5.0)
        t_max    = (_T_FLIGHT[1] - max(self._difficulty - 1.0, 0.0) * (_T_FLIGHT[1] - _T_MAX_HARD))

        rng = self._rng
        for _ in range(300):
            x0 = rng.uniform(*_SPAWN_X)
            y0 = rng.uniform(*_SPAWN_Y)
            z0 = rng.uniform(*_SPAWN_Z)
            xT = rng.uniform(*_LAND_X)
            yT = rng.uniform(*_LAND_Y)
            t  = rng.uniform(t_min, t_max)

            vx = (xT - x0) / t
            vy = (yT - y0) / t
            vz = (TABLE_Z - z0) / t + 0.5 * _G * t

            if not (_VX_MIN <= vx <= _VX_MAX):
                continue
            if np.sqrt(vx**2 + vy**2 + vz**2) > _SPEED_MAX:
                continue
            if abs(vy) > vx * _TAN_MAX_XY:
                continue

            # Net clearance: z at x=0 must clear the net top
            t_net = -x0 / vx
            z_at_net = z0 + vz * t_net - 0.5 * _G * t_net**2
            if z_at_net < NET_Z + 0.05:
                continue

            return x0, y0, z0, vx, vy, vz, spin_lim, t

        # Fallback: guaranteed safe trajectory
        x0, y0, z0 = -0.60, 0.0, TABLE_Z + 0.40
        xT, yT, t  =  0.50, 0.0, 0.55
        vx = (xT - x0) / t
        vy = 0.0
        vz = (TABLE_Z - z0) / t + 0.5 * _G * t
        return x0, y0, z0, vx, vy, vz, spin_lim, t

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        t = (action + 1.0) / 2.0
        return self._act_low + t * (self._act_high - self._act_low)

    def _cartesian_to_joints(self, cart: np.ndarray, elbow_up: bool = True) -> np.ndarray:
        """
        Analytic IK for the 6-DOF arm (spherical-wrist decoupling).

        Kinematic chain (base frame, yaw=0 in world):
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
        #   base_link at world [1.60, 0, 0] with R_z(0): x_base=+x_world, y_base=+y_world
        x_r =  p_wrist_world[0] - 1.60
        y_r =  p_wrist_world[1]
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
        R_des_base = R_des_world   # base frame aligned with world (yaw=0)
        R_wrist = R_arm.inv() * R_des_base
        # Wrist joints are intrinsic XYZ (x_wrist→y_wrist→z_wrist in body axes)
        q_x_wrist, q_y_wrist, q_z_wrist = R_wrist.as_euler('XYZ')

        q_x_wrist = np.clip(q_x_wrist, *RACKET_ROLL)
        q_y_wrist = np.clip(q_y_wrist, *RACKET_PITCH)
        q_z_wrist = np.clip(q_z_wrist, *RACKET_YAW)

        joints = np.array([q_waist, q_shoulder, q_elbow,
                           q_x_wrist, q_y_wrist, q_z_wrist], dtype=np.float32)
        return np.clip(joints, JOINT_LOW, JOINT_HIGH).astype(np.float32)

    def _is_edge_hit(
        self,
        racket_quat:    np.ndarray,
        contact_normal: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Returns True if the ball hit the curved rim (disc thickness) instead of a flat face.

        The racket is a cylinder with axis along Y body (disc axis).
        The two flat circular faces (rubber surfaces) are perpendicular to Y.
        The curved lateral surface is the disc's rim/thickness, exposed in the X direction.

        Uses the contact normal projected onto Y body (cylinder axis):
          |n · Y_cyl| ≈ 1.0 → flat circular face (rubber surface) → VALID hit
          |n · Y_cyl| ≈ 0.0 → curved rim (disc thickness)          → FOUL
          |n · Y_cyl| ≈ 0.5 → rim transition zone                  → FOUL

        Threshold at 0.7: catches both the curved surface (0.00) and rim (0.53) as fouls.

        contact_normal: pre-captured from the physics loop at the moment of first contact.
          Avoids missing brief contacts that resolve before the end of the control step.
        """
        if contact_normal is None:
            # Fallback: read current physics state (may miss if ball has already separated)
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if ((c.geom1 == self._ball_geom_id and c.geom2 == self._racket_geom_id) or
                        (c.geom2 == self._ball_geom_id and c.geom1 == self._racket_geom_id)):
                    contact_normal = c.frame[:3]
                    break
            if contact_normal is None:
                return False

        w, x, y, z = racket_quat
        y_cyl = np.array([
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ])
        # Valid only when normal is mostly parallel to the cylinder axis (flat face hit).
        return abs(float(np.dot(contact_normal, y_cyl))) < EDGE_FOUL_THRESHOLD

    def _compute_reward(
        self,
        ball_pos:            np.ndarray,
        ball_vel:            np.ndarray,
        racket_pos:          np.ndarray,
        racket_quat:         np.ndarray,
        first_contact:       bool,
        contact_table_opp:   bool,
        first_racket_normal: Optional[np.ndarray] = None,
        arm_first:           bool = False,
        table_own_new:       bool = False,
    ) -> tuple[float, dict]:
        reward = 0.0
        info: dict = {
            "spawn_pos":        self._spawn_pos,
            "bounce_pos":       self._bounce_pos,
            "ball_flight_time": self._ball_flight_time,
            "spawn_spin":       self._spawn_spin,
        }

        # 1. Approach + proximity (pre-contact only)
        if not self._had_contact:
            dist = float(np.linalg.norm(ball_pos - racket_pos))
            r_approach  = W_APPROACH  * max(self._prev_dist - dist, 0.0)
            r_proximity = W_PROXIMITY * float(np.exp(-dist / PROXIMITY_SCALE))
            self._prev_dist = dist
            reward += r_approach + r_proximity
            info["r_approach"]  = r_approach
            info["r_proximity"] = r_proximity

        # 2. First contact: edge check, contact bonus, ball velocity, predicted landing
        if first_contact:
            self._edge_hit = self._is_edge_hit(racket_quat, contact_normal=first_racket_normal)
            info["edge_hit"] = self._edge_hit
            if not self._edge_hit:
                reward += W_CONTACT
                info["r_contact"] = W_CONTACT
                vel_toward_opp = float(max(0.0, -ball_vel[0]))
                if vel_toward_opp > 0.0:
                    r_ball_vel = W_BALL_VEL_X * vel_toward_opp
                    reward += r_ball_vel
                    info["r_ball_vel"] = r_ball_vel
                r_pred = self._predicted_landing_reward(ball_pos, ball_vel)
                if r_pred > 0.0:
                    reward += r_pred
                    info["r_pred_landing"] = r_pred

        # 3. Net crossing + dense shaping toward opponent table (post-contact, non-foul)
        # Dense shaping fills the reward gap between net cross and landing:
        # exp(-dist/scale) → 100% inside opponent table, 37% at 40 cm from the edge.
        if self._had_contact and not self._edge_hit:
            if not self._net_crossed and self._prev_ball_x > 0.0 and ball_pos[0] <= 0.0:
                self._net_crossed = True
                reward += W_NET_CROSS
                info["r_net_cross"] = W_NET_CROSS
            if ball_pos[0] < 0.0:
                dx = float(max(0.0, TABLE_OPP_X[0] - ball_pos[0], ball_pos[0] - TABLE_OPP_X[1]))
                dy = float(max(0.0, TABLE_Y[0] - ball_pos[1], ball_pos[1] - TABLE_Y[1]))
                r_opp = W_OPP_APPROACH * float(np.exp(-np.hypot(dx, dy) / OPP_APPROACH_SCALE))
                reward += r_opp
                info["r_opp_approach"] = r_opp

        # 4. Landing on opponent table (contact detected at 1kHz to catch fast balls)
        if self._had_contact and contact_table_opp:
            if not self._edge_hit:
                reward += W_LANDING
                info["r_landing"] = W_LANDING
            info["success"] = not self._edge_hit

        # 5. Step penalty
        reward += W_ALIVE
        info["r_alive"] = W_ALIVE

        # 6. Failure penalties (latched flags + positional OOB check)
        p_reward, p_info = self._compute_penalties(ball_pos)
        reward += p_reward
        info.update(p_info)

        # 7. Track second-contact event for diagnostic.py scatter plots
        self._track_contact_diagnostics(first_contact, arm_first, table_own_new, ball_pos, info)

        return float(reward), info

    def _predicted_landing_reward(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> float:
        """Gaussian reward centered on opponent table center based on parabolic landing prediction.

        disc ≥ 0 whenever ball is above TABLE_Z (guaranteed at first-contact time).
        Returns 0 if the ball is already below TABLE_Z or moving downward too fast.
        """
        disc = ball_vel[2] ** 2 + 2.0 * _G * (ball_pos[2] - TABLE_Z)
        if disc < 0.0:
            return 0.0
        t_land = (ball_vel[2] + float(np.sqrt(disc))) / _G
        if t_land <= 0.0:
            return 0.0
        x_land = ball_pos[0] + ball_vel[0] * t_land
        y_land = ball_pos[1] + ball_vel[1] * t_land
        opp_cx = (TABLE_OPP_X[0] + TABLE_OPP_X[1]) / 2.0   # ≈ -0.685
        return W_PRED * float(np.exp(-float(np.hypot(x_land - opp_cx, y_land)) / PRED_SCALE))

    def _compute_penalties(self, ball_pos: np.ndarray) -> tuple[float, dict]:
        """Failure penalties: positional OOB + latched contact flags (set in step()).

        Ball-floor contact is masked in the XML (ball contype=4, floor conaffinity=1),
        so floor falls are detected via z < OOB_Z[0] instead of MuJoCo contact.
        Latched flags persist for the rest of the episode once tripped.
        """
        reward = 0.0
        info: dict = {}

        floor_fall = ball_pos[2] < OOB_Z[0]
        true_oob   = (ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
                      ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
                      ball_pos[2] > OOB_Z[1])

        # Penalità floor/OOB solo se il robot aveva già colpito la palla:
        # se cade prima del colpo (es. palla non raccolta) non è colpa del robot.
        if floor_fall and self._had_contact:
            reward += PENALTY_FLOOR;  info["penalty_floor"] = PENALTY_FLOOR
        elif true_oob and self._had_contact:
            reward += PENALTY_OOB;    info["penalty_oob"]   = PENALTY_OOB

        if self._floor_hit:         reward += PENALTY_FLOOR;         info["penalty_floor"]         = PENALTY_FLOOR
        if self._arm_hit:           reward += PENALTY_ARM_HIT;       info["penalty_arm"]           = PENALTY_ARM_HIT
        if self._prebounce_racket_hit:
            reward += PENALTY_PREBOUNCE_HIT; info["penalty_prebounce_hit"] = PENALTY_PREBOUNCE_HIT
        if self._racket_table_hit and not self._racket_table_penalty_applied:
            self._racket_table_penalty_applied = True
            reward += PENALTY_RACKET_TABLE;  info["penalty_racket_table"] = PENALTY_RACKET_TABLE
        if self._racket_torso_hit and not self._racket_torso_penalty_applied:
            self._racket_torso_penalty_applied = True
            reward += PENALTY_RACKET_TORSO;  info["penalty_racket_torso"] = PENALTY_RACKET_TORSO
        if self._own_bounce_count >= 2: reward += PENALTY_DOUBLE_BOUNCE; info["penalty_double_bounce"] = PENALTY_DOUBLE_BOUNCE
        if self._racket_hit_count  >= 2: reward += PENALTY_DOUBLE_HIT;   info["penalty_double_hit"]   = PENALTY_DOUBLE_HIT

        return reward, info

    def _track_contact_diagnostics(
        self,
        first_contact:  bool,
        arm_first:      bool,
        table_own_new:  bool,
        ball_pos:       np.ndarray,
        info:           dict,
    ) -> None:
        """Record position of the second-contact event (first after spawn) for diagnostic.py.

        Captures the position once and never overwrites it, so the plot shows
        where the ball was when the decisive event occurred.
        """
        if self._second_contact_pos is None:
            if first_contact:
                self._second_contact_pos  = ball_pos.copy()
                self._second_contact_type = "racket"
            elif arm_first:
                self._second_contact_pos  = ball_pos.copy()
                self._second_contact_type = "arm"
            elif table_own_new and self._own_bounce_count == 2 and not self._had_contact:
                self._second_contact_pos  = ball_pos.copy()
                self._second_contact_type = "table"
        info["second_contact_pos"]  = self._second_contact_pos
        info["second_contact_type"] = self._second_contact_type

    def _check_done(self, ball_pos: np.ndarray, contact_table_opp: bool) -> tuple[bool, bool]:
        """
        Returns (terminated, truncated).
        terminated = natural episode end (success or failure).
        truncated  = max steps reached.
        """
        # Pre-bounce foul: racchetta o braccio toccati prima del rimbalzo sul campo proprio
        if self._prebounce_racket_hit:
            return True, False

        # Success
        if self._had_contact and contact_table_opp:
            if self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "opp_table"
            return True, False

        # Palla va sul campo avversario senza che il robot l'abbia colpita → episodio finito, nessuna penalità
        if not self._had_contact and contact_table_opp:
            return True, False

        # floor fall: ball passes through floor (ball-floor collision masked in XML)
        if ball_pos[2] < OOB_Z[0]:
            if self._had_contact and self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "floor"
            return True, False

        true_oob = (
            ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
            ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
            ball_pos[2] > OOB_Z[1]
        )
        if true_oob:
            if self._had_contact and self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "oob"
            return True, False

        if self._arm_hit:
            if self._had_contact and self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "own_table"
            return True, False

        if self._own_bounce_count >= 2:
            if self._had_contact and self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "own_table"
            return True, False

        if self._racket_hit_count >= 2:
            if self._had_contact and self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "own_table"
            return True, False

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
