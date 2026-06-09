"""
PingPongEnvV2 — ambiente standalone per il training del robot da ping pong.

Osservazione, azione, fisica, IK e logica di terminazione identiche a PingPongEnv.
Il reward è stato ridisegnato da zero (vedi sotto). Il file è completamente
indipendente da ping_pong_env.py.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
REWARD — 3 sorgenti, tutte >= 0, nessuna penalità esplicita
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  r_approach  — pre-contatto, ogni step
                max(0, prev_dist − curr_dist) × W_APPROACH
                positivo quando il robot si avvicina alla palla

  r_contact   — one-shot al primo colpo valido (non di taglio, non pre-rimbalzo)
                W_CONTACT  — milestone: "hai colpito la palla"

  r_landing   — one-shot allo step di contatto, dalla fisica reale (fast-forward)
                W_LANDING × exp(−miss_dist / σ)
                miss_dist calcolata sull'intersezione della traiettoria con il
                piano z = TABLE_Z sul lato avversario (non sul punto di caduta
                al pavimento), per una misura più accurata dei near-miss.
                Asimmetrico: lato proprio aggiunge NET_EXTRA_DIST alla miss_dist.

  r_point     — one-shot, aggiuntivo a r_landing, solo se la palla atterra
                fisicamente sul tavolo avversario (punto effettivo)
                W_POINT — scarto netto tra punto segnato e mancato di poco

Gradiente implicito: fallo < miss lontano < miss vicino < punto < punto+bonus

Scale:
  r_approach totale (≈ 1–2 m miglioramento, W=8)  ≈    8–16  (< 1 %)
  r_contact                                        =    80     (  5 %)
  r_landing perfetto (sul tavolo)                  =  1000     ( 65 %)
  r_point (bonus punto effettivo)                  =   250     ( 16 %)
  r_landing + r_point (punto)                      =  1250     ( 81 %)
  r_landing near-miss (30 cm dal bordo)            ≈   687     ( 45 %)
  r_landing alla baseline robot (x=1.37)           =    80     = W_CONTACT
  r_landing oltre la baseline                      <    80

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
TERMINAZIONE MDP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

L'episodio termina al primo contatto valido con la racchetta. Da quel momento
la simulazione viene mandата avanti senza chiamare la policy (fast-forward),
finché la palla atterra o esce dal campo. Il reward dell'esito viene assegnato
allo step del contatto (terminated=True). Nessuno step post-contatto entra
nel replay buffer — il gamma-discount sull'esito è zero.

Terminazione pre-contatto (senza reward di esito):
  • Colpo/braccio prima del rimbalzo sul proprio campo (fallo pre-rimbalzo)
  • Doppio rimbalzo sul proprio campo prima del colpo
  • Palla tocca il braccio
  • Palla esce dal volume di gioco prima del colpo
  • Max step raggiunti (truncated)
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


# ── Sensor indices (devono corrispondere all'ordine nel XML) ─────────────────
# Solo quelli usati nel codice per costruire gli slice; gli intermedi (shoulder,
# elbow, x/y_wrist, contact) non servono direttamente.
_SENS_BALL_POS    = 0
_SENS_BALL_VEL    = 1
_SENS_RACKET_POS  = 2
_SENS_RACKET_QUAT = 3
_SENS_Q_WAIST     = 4
_SENS_Q_Z_WRIST   = 9
_SENS_RACKET_VEL    = 11
_SENS_RACKET_ANGVEL = 12

# ── Geometria del mondo ───────────────────────────────────────────────────────
TABLE_OWN_X = ( 0.0,  1.37)
TABLE_OPP_X = (-1.37,  0.0)
TABLE_Y     = (-0.7625, 0.7625)
TABLE_Z     = 0.76
NET_Z       = 0.9125

OOB_X = (-3.0, 3.0)
OOB_Y = (-1.5, 1.5)
OOB_Z = ( 0.0, 4.0)

RACKET_X     = (0.0, 1.60)
RACKET_Y     = (-1.0, 1.0)
RACKET_Z     = (0.76, 3.10)
RACKET_ROLL  = (-np.pi * 165 / 180, np.pi * 165 / 180)
RACKET_PITCH = (-np.pi / 4, np.pi / 4)
RACKET_YAW   = (-np.pi / 4, np.pi / 4)

# ── Generazione traiettoria ───────────────────────────────────────────────────
_SPAWN_X  = (-1.30, -0.05)
_SPAWN_Y  = (-0.60,  0.60)
_SPAWN_Z  = (TABLE_Z + 0.02, TABLE_Z + 1.00)
_LAND_X   = (0.10, 1.20)
_LAND_Y   = (-0.60, 0.60)
_T_FLIGHT = (0.35, 0.65)
LAUNCH_SPIN  = 25.0
_G           = 9.81
_VX_MIN      = 0.4
_VX_MAX      = 5.5
_SPEED_MAX   = 7.5
_MAX_XY_DEG  = 50.0
_TAN_MAX_XY  = np.tan(np.radians(_MAX_XY_DEG))

# ── Configurazione braccio ────────────────────────────────────────────────────
HOME_QPOS  = np.array([0.0, 0.5, -1.8, 0.0, 0.0, 0.0], dtype=np.float32)
JOINT_LOW  = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6], dtype=np.float32)
JOINT_HIGH = np.array([ 3.14,  3.14,  3.14,  1.6,  1.6,  1.6], dtype=np.float32)

JOINTS_DELTA_BOUND = 0.2
_L2            = 0.70
CART_DELTA_POS = JOINTS_DELTA_BOUND * _L2
CART_DELTA_ROT = JOINTS_DELTA_BOUND

# ── Dimensioni osservazione ───────────────────────────────────────────────────
_OBS_DIM_BASE   = 3 + 3 + 3 + 3 + 3 + 3
_OBS_DIM_JOINTS = _OBS_DIM_BASE + 6

# ── Edge-foul detector ────────────────────────────────────────────────────────
EDGE_FOUL_THRESHOLD = 0.7

# ── Reward V2 ─────────────────────────────────────────────────────────────────
W_LANDING_V2  = 1000.0
W_CONTACT_V2  =   80.0   # milestone "hai colpito la palla"
W_POINT_V2    =  250.0   # bonus extra per punto effettivo (palla sul tavolo avversario)
W_APPROACH_V2 =    8.0   # per metro di miglioramento distanza (one-sided, >= 0)

# Penalità netta asimmetrica: altezza fisica della rete sopra il tavolo
NET_EXTRA_DIST = NET_Z - TABLE_Z   # = 0.1525 m

# σ ricavato in modo che r_landing = W_CONTACT esattamente alla baseline robot.
# Per x > TABLE_OWN_X[1], r_landing < W_CONTACT (peggio del semplice contatto).
#   σ = (L_own + NET_EXTRA_DIST) / ln(W_LANDING / W_CONTACT) ≈ 0.603 m
LANDING_SIGMA = (TABLE_OWN_X[1] + NET_EXTRA_DIST) / np.log(W_LANDING_V2 / W_CONTACT_V2)

_FF_MAX_STEPS = 3000   # max step nel fast-forward (= 3 s a 1 kHz)


# ── Strutture dati ────────────────────────────────────────────────────────────

class _ContactResult(NamedTuple):
    """Tutti gli eventi di contatto accumulati in un periodo di controllo."""
    racket:              bool
    arm:                 bool
    floor:               bool
    table_own:           bool
    table_opp:           bool
    racket_table:        bool
    racket_torso:        bool
    first_racket_normal: Optional[np.ndarray]
    bounce_capture:      Optional[np.ndarray]


# ── Helper functions ──────────────────────────────────────────────────────────

def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    """Quaternione [w, x, y, z] → Roll-Pitch-Yaw [rad]."""
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _distance_to_opp_table(x: float, y: float) -> float:
    """
    Distanza asimmetrica da (x, y) al bordo più vicino del tavolo avversario.

    - Dentro il tavolo (x ∈ [-1.37, 0], y ∈ [-0.7625, 0.7625]): ritorna 0.
    - Fuori dal tavolo: distanza euclidea al punto di bordo più vicino.
    - Lato proprio (x > 0): aggiunge NET_EXTRA_DIST, così un colpo in rete
      è penalizzato più di un miss laterale o lungo della stessa distanza geometrica.

    Esempi con LANDING_SIGMA ≈ 0.603 m, NET_EXTRA_DIST = 0.1525 m:
      x ∈ [-1.37, 0] (sul tavolo)   → dist = 0.000 → r = 1000
      x = +0.01 (1 cm in rete)      → dist = 0.163 → r ≈  762
      x = -1.38 (1 cm troppo lungo) → dist = 0.010 → r ≈  984
      y = +0.77 (1 cm laterale)     → dist = 0.008 → r ≈  987
      x = +1.37 (baseline robot)    → dist = 1.523 → r =   80 = W_CONTACT
    """
    x_clamped = float(np.clip(x, TABLE_OPP_X[0], TABLE_OPP_X[1]))
    y_clamped = float(np.clip(y, TABLE_Y[0], TABLE_Y[1]))
    dist = float(np.hypot(x - x_clamped, y - y_clamped))
    if x > 0.0:
        dist += NET_EXTRA_DIST
    return dist


# ── Environment ───────────────────────────────────────────────────────────────

class PingPongEnvV2(gym.Env):
    """
    Ambiente MuJoCo per il training del robot da ping pong.
    Reward V2: 3 sorgenti tutte >= 0, fast-forward al momento del contatto.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        model_path: Optional[str] = None,
        max_episode_steps: int = 500,
        control_freq_hz: int = 50,
        sim_freq_hz: int = 1000,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        realtime_factor: float = 0.0,
        action_mode: str = "cartesian",
        difficulty: float = 1.0,
    ):
        super().__init__()

        if model_path is None:
            model_path = str(Path(__file__).resolve().parents[1] / "models" / "ping_pong.xml")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"MJCF not found: {model_path}")

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data  = mujoco.MjData(self.model)

        def _gid(name: str) -> int:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

        self._ball_geom_id      = _gid("ball")
        self._racket_geom_id    = _gid("racket_geom")
        self._floor_geom_id     = _gid("floor")
        self._table_own_geom_id = _gid("table_own")
        self._table_opp_geom_id = _gid("table_opp")
        self._arm_geom_ids      = frozenset(
            _gid(n) for n in ("torso_col", "upper_arm_geom", "lower_arm_geom", "handle_geom")
        )
        self._torso_col_geom_id = _gid("torso_col")

        _m = self.model
        self._sl_ball_pos      = slice(_m.sensor_adr[_SENS_BALL_POS],      _m.sensor_adr[_SENS_BALL_POS] + 3)
        self._sl_ball_vel      = slice(_m.sensor_adr[_SENS_BALL_VEL],      _m.sensor_adr[_SENS_BALL_VEL] + 3)
        self._sl_racket_pos    = slice(_m.sensor_adr[_SENS_RACKET_POS],    _m.sensor_adr[_SENS_RACKET_POS] + 3)
        self._sl_racket_quat   = slice(_m.sensor_adr[_SENS_RACKET_QUAT],   _m.sensor_adr[_SENS_RACKET_QUAT] + 4)
        self._sl_racket_vel    = slice(_m.sensor_adr[_SENS_RACKET_VEL],    _m.sensor_adr[_SENS_RACKET_VEL] + 3)
        self._sl_racket_angvel = slice(_m.sensor_adr[_SENS_RACKET_ANGVEL], _m.sensor_adr[_SENS_RACKET_ANGVEL] + 3)
        self._sl_joints        = slice(_m.sensor_adr[_SENS_Q_WAIST],       _m.sensor_adr[_SENS_Q_Z_WRIST] + 1)

        self.max_episode_steps   = max_episode_steps
        self._sim_steps_per_ctrl = int(sim_freq_hz / control_freq_hz)
        self._ctrl_dt            = 1.0 / control_freq_hz
        self._realtime_factor    = realtime_factor
        self._step_count         = 0

        if action_mode not in ("cartesian", "joints"):
            raise ValueError(f"action_mode must be 'cartesian' or 'joints', got {action_mode!r}")
        self._action_mode = action_mode

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        obs_dim = _OBS_DIM_JOINTS if action_mode == "joints" else _OBS_DIM_BASE
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        if action_mode == "cartesian":
            self._act_low  = np.array([-CART_DELTA_POS, -CART_DELTA_POS, -CART_DELTA_POS,
                                       -CART_DELTA_ROT, -CART_DELTA_ROT, -CART_DELTA_ROT], dtype=np.float32)
            self._act_high = np.array([ CART_DELTA_POS,  CART_DELTA_POS,  CART_DELTA_POS,
                                        CART_DELTA_ROT,  CART_DELTA_ROT,  CART_DELTA_ROT], dtype=np.float32)
        else:
            self._act_low  = np.full(6, -JOINTS_DELTA_BOUND, dtype=np.float32)
            self._act_high = np.full(6,  JOINTS_DELTA_BOUND, dtype=np.float32)

        self._had_contact            = False
        self._prev_dist              = None
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._prev_racket_contact    = False
        self._racket_hit_count       = 0
        self._arm_hit                = False
        self._floor_hit              = False
        self._prebounce_racket_hit   = False
        self._racket_table_hit       = False
        self._racket_torso_hit       = False
        self._rng                    = np.random.default_rng(seed)
        self._difficulty             = float(np.clip(difficulty, 0.0, 2.0))
        self._ball_flight_time       = 0.0
        self._edge_hit               = False
        self._spawn_pos              = np.zeros(3, dtype=np.float32)
        self._bounce_pos: Optional[np.ndarray] = None
        self._second_contact_pos:  Optional[np.ndarray] = None
        self._second_contact_type: str = ""
        self._landing_pos:  Optional[np.ndarray] = None
        self._landing_type: str = ""

        self.render_mode    = render_mode
        self._renderer      = None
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

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[7:13] = HOME_QPOS
        self.data.ctrl[:]    = HOME_QPOS

        bx, by, bz, vx, vy, vz, spin_lim, t_flight = self._sample_trajectory()
        self._ball_flight_time = t_flight
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qvel[0:3] = [vx, vy, vz]

        wx = self._rng.uniform(-spin_lim, spin_lim)
        wy = self._rng.uniform(-spin_lim, spin_lim)
        wz = self._rng.uniform(-spin_lim * 0.5, spin_lim * 0.5)
        self.data.qvel[3:6] = [wx, wy, wz]
        self._spawn_spin = float(np.linalg.norm([wx, wy, wz]))

        mujoco.mj_forward(self.model, self.data)

        self._step_count             = 0
        self._had_contact            = False
        self._edge_hit               = False
        self._own_bounce_count       = 0
        self._prev_table_own_contact = False
        self._prev_racket_contact    = False
        self._racket_hit_count       = 0
        self._arm_hit                = False
        self._floor_hit              = False
        self._prebounce_racket_hit   = False
        self._racket_table_hit       = False
        self._racket_torso_hit       = False
        self._spawn_pos              = np.array(self.data.qpos[0:3], dtype=np.float32)
        self._bounce_pos             = None
        self._second_contact_pos     = None
        self._second_contact_type    = ""
        self._landing_pos            = None
        self._landing_type           = ""

        sd = self.data.sensordata
        ball_pos   = sd[self._sl_ball_pos]
        racket_pos = sd[self._sl_racket_pos]
        self._prev_dist = float(np.linalg.norm(ball_pos - racket_pos))

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        if not self._had_contact:
            self._apply_action(action)

        _t0 = time.monotonic()
        cr = self._simulate_and_detect_contacts()
        self._step_count += 1

        racket_edge = cr.racket and not self._prev_racket_contact
        self._prev_racket_contact = cr.racket
        if racket_edge:
            self._racket_hit_count += 1

        first_contact = racket_edge and (self._racket_hit_count == 1)

        _arm_first = cr.arm and not self._arm_hit
        if cr.arm:          self._arm_hit         = True
        if cr.floor:        self._floor_hit        = True
        if cr.racket_table: self._racket_table_hit = True
        if cr.racket_torso: self._racket_torso_hit = True

        # Fallo pre-rimbalzo: racchetta o braccio prima del primo rimbalzo sul proprio campo
        if (_arm_first or first_contact) and self._own_bounce_count == 0:
            self._prebounce_racket_hit = True
            first_contact = False

        if first_contact:
            self._had_contact = True

        _table_own_new = cr.table_own and not self._prev_table_own_contact
        if _table_own_new:
            self._own_bounce_count += 1
            if self._bounce_pos is None and cr.bounce_capture is not None:
                self._bounce_pos = cr.bounce_capture
        self._prev_table_own_contact = cr.table_own

        sd          = self.data.sensordata
        ball_pos    = sd[self._sl_ball_pos]
        racket_pos  = sd[self._sl_racket_pos]
        racket_quat = sd[self._sl_racket_quat]

        # ── Primo contatto: fast-forward → termina episodio ──────────────────
        if first_contact:
            return self._handle_contact(ball_pos, racket_quat, cr.first_racket_normal, _t0)

        # ── Step pre-contatto ────────────────────────────────────────────────
        dist       = float(np.linalg.norm(ball_pos - racket_pos))
        r_approach = W_APPROACH_V2 * max(0.0, self._prev_dist - dist)
        self._prev_dist = dist

        terminated, truncated = self._check_done(ball_pos, cr.table_opp)
        obs = self._get_obs()

        info = {
            "spawn_pos":          self._spawn_pos,
            "bounce_pos":         self._bounce_pos,
            "ball_flight_time":   self._ball_flight_time,
            "spawn_spin":         self._spawn_spin,
            "r_approach":         r_approach,
        }
        self._track_contact_diagnostics(_arm_first, _table_own_new, ball_pos, info)

        if self.render_mode == "human":
            self.render()
            if self._realtime_factor > 0.0:
                time.sleep(max(0.0, self._ctrl_dt / self._realtime_factor
                               - (time.monotonic() - _t0)))

        return obs, float(r_approach), terminated, truncated, info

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

    def _on_sim_step(self, _: int) -> None:
        """Hook per le subclass; no-op nel base env."""
        pass

    # ════════════════════════════════════════════════════════════════════════
    # Reward V2
    # ════════════════════════════════════════════════════════════════════════

    def _handle_contact(
        self,
        ball_pos:            np.ndarray,
        racket_quat:         np.ndarray,
        first_racket_normal: Optional[np.ndarray],
        _t0:                 float,
    ) -> tuple:
        """
        Gestisce il primo contatto valido: verifica edge hit, fast-forward alla
        palla, calcola r_landing e ritorna terminated=True.
        """
        self._edge_hit = self._is_edge_hit(racket_quat, contact_normal=first_racket_normal)

        reward = 0.0
        info = {
            "spawn_pos":          self._spawn_pos,
            "bounce_pos":         self._bounce_pos,
            "ball_flight_time":   self._ball_flight_time,
            "spawn_spin":         self._spawn_spin,
            "edge_hit":           self._edge_hit,
            "second_contact_pos": ball_pos.copy(),
            "second_contact_type":"racket",
        }

        if not self._edge_hit:
            land_xy, landing_type = self._fast_forward_to_outcome()
            miss_dist = _distance_to_opp_table(land_xy[0], land_xy[1])
            r_landing = W_LANDING_V2 * float(np.exp(-miss_dist / LANDING_SIGMA))
            r_point   = W_POINT_V2 if landing_type == "opp_table" else 0.0
            reward    = W_CONTACT_V2 + r_landing + r_point

            self._landing_type = landing_type
            if landing_type == "opp_table":
                self._landing_pos = self.data.sensordata[self._sl_ball_pos].copy()

            info.update({
                "r_contact":    W_CONTACT_V2,
                "r_landing":    r_landing,
                "r_point":      r_point,
                "miss_dist":    miss_dist,
                "landing_type": landing_type,
                "success":      landing_type == "opp_table",
                # landing_pos sempre 3D da land_xy: diagnostic usa x<0 per net_crossed
                "landing_pos":  np.array([land_xy[0], land_xy[1], float(TABLE_Z)],
                                         dtype=np.float32),
            })
        else:
            info["success"] = False

        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()
            if self._realtime_factor > 0.0:
                time.sleep(max(0.0, self._ctrl_dt / self._realtime_factor
                               - (time.monotonic() - _t0)))

        return obs, float(reward), True, False, info

    def _fast_forward_to_outcome(self) -> tuple[np.ndarray, str]:
        """
        Avanza la simulazione senza chiamare la policy finché la palla
        atterra o esce dal volume di gioco. Restituisce (land_xy, landing_type).

        landing_type: "opp_table" | "own_table" | "floor" | "oob" | "timeout"
        """
        _ball_id = self._ball_geom_id
        _opp_id  = self._table_opp_geom_id
        _own_id  = self._table_own_geom_id
        _model   = self.model
        _data    = self.data

        prev_pos = _data.sensordata[self._sl_ball_pos].copy()

        _rendering = self.render_mode == "human"
        _do_rt     = _rendering and self._realtime_factor > 0.0
        if _do_rt:
            _t_ff   = time.monotonic()
            _sim_t0 = float(_data.time)

        # Posizione di reward già determinata dall'incrocio del piano tavolo;
        # se stiamo renderizzando continuiamo la simulazione fino all'atterraggio
        # fisico per non congelare la palla a mezz'aria.
        _reward_xy:   Optional[np.ndarray] = None
        _reward_type: str                  = ""

        for _ in range(_FF_MAX_STEPS):
            mujoco.mj_step(_model, _data)
            ball_pos = _data.sensordata[self._sl_ball_pos]

            for i in range(_data.ncon):
                c = _data.contact[i]
                g1, g2 = c.geom1, c.geom2
                if g1 == _ball_id or g2 == _ball_id:
                    other = g2 if g1 == _ball_id else g1
                    if other == _opp_id:
                        if _reward_xy is None:
                            return ball_pos[:2].copy(), "opp_table"
                        return _reward_xy, _reward_type
                    if other == _own_id:
                        if _reward_xy is None:
                            return ball_pos[:2].copy(), "own_table"
                        return _reward_xy, _reward_type

            # intersezione con il piano z = TABLE_Z sul lato avversario:
            # misura dove la palla avrebbe attraversato il piano del tavolo,
            # indipendentemente da dove atterrerebbe al pavimento.
            if _reward_xy is None and ball_pos[0] < 0.0 and prev_pos[2] > TABLE_Z >= ball_pos[2]:
                alpha   = (prev_pos[2] - TABLE_Z) / (prev_pos[2] - ball_pos[2])
                x_cross = float(prev_pos[0] + alpha * (ball_pos[0] - prev_pos[0]))
                y_cross = float(prev_pos[1] + alpha * (ball_pos[1] - prev_pos[1]))
                if not _rendering:
                    return np.array([x_cross, y_cross], dtype=np.float32), "floor"
                _reward_xy   = np.array([x_cross, y_cross], dtype=np.float32)
                _reward_type = "floor"

            if ball_pos[2] < OOB_Z[0]:
                if _reward_xy is not None:
                    return _reward_xy, _reward_type
                return ball_pos[:2].copy(), "floor"

            if (ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
                    ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
                    ball_pos[2] > OOB_Z[1]):
                if _reward_xy is not None:
                    return _reward_xy, _reward_type
                return ball_pos[:2].copy(), "oob"

            if _rendering:
                self.render()
                if _do_rt:
                    gap = (_data.time - _sim_t0) / self._realtime_factor - (time.monotonic() - _t_ff)
                    if gap > 0:
                        time.sleep(gap)

            prev_pos = ball_pos.copy()

        return _data.sensordata[self._sl_ball_pos][:2].copy(), "timeout"

    # ════════════════════════════════════════════════════════════════════════
    # Helpers interni (fisica, osservazione, IK — identici a PingPongEnv)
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
        denorm = self._denormalize_action(action)
        if self._action_mode == "cartesian":
            sd         = self.data.sensordata
            racket_pos = sd[self._sl_racket_pos]
            racket_rpy = _quat_to_rpy(sd[self._sl_racket_quat])
            new_pose   = np.concatenate([racket_pos, racket_rpy]) + denorm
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
        contact_racket       = False
        contact_arm          = False
        contact_floor        = False
        table_own_contact    = False
        contact_table_opp    = False
        contact_racket_table = False
        contact_racket_torso = False
        first_racket_normal: Optional[np.ndarray] = None
        bounce_capture:      Optional[np.ndarray] = None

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
                        if first_racket_normal is None and not contact_racket and not self._prev_racket_contact:
                            first_racket_normal = _c.frame[:3].copy()
                        contact_racket = True
                    elif other in _arm_ids:   contact_arm       = True
                    elif other == _own_id:
                        table_own_contact = True
                        if bounce_capture is None and self._bounce_pos is None and self._own_bounce_count == 0:
                            bounce_capture = _data.sensordata[self._sl_ball_pos].copy()
                    elif other == _opp_id:    contact_table_opp = True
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
        _T_MIN_EASY = 0.55
        _T_MAX_HARD = 0.45
        d1    = min(self._difficulty, 1.0)
        t_min = _T_MIN_EASY - d1 * (_T_MIN_EASY - _T_FLIGHT[0])
        spin_lim = 5.0 + d1 * (LAUNCH_SPIN - 5.0)
        t_max = _T_FLIGHT[1] - max(self._difficulty - 1.0, 0.0) * (_T_FLIGHT[1] - _T_MAX_HARD)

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

            t_net    = -x0 / vx
            z_at_net = z0 + vz * t_net - 0.5 * _G * t_net**2
            if z_at_net < NET_Z + 0.05:
                continue

            return x0, y0, z0, vx, vy, vz, spin_lim, t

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
        x_w, y_w, z_w, roll, pitch, yaw = cart

        R_des_world  = _Rotation.from_euler('xyz', [roll, pitch, yaw])
        L_handle     = 0.18
        wrist_x_world = R_des_world.as_matrix()[:, 0]
        p_wrist_world = np.array([x_w, y_w, z_w]) + L_handle * wrist_x_world

        x_r = p_wrist_world[0] - 1.60
        y_r = p_wrist_world[1]
        z_r = p_wrist_world[2]

        L1 = 1.60
        L2 = 0.70
        L3 = 0.70

        r_xy  = np.hypot(x_r, y_r)
        z_eff = z_r - L1
        r_eff = max(r_xy, 1e-3)

        q_waist = np.arctan2(-y_r, -x_r)

        D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2 * L2 * L3), -1.0, 1.0)
        q_elbow    = np.arccos(D) if elbow_up else -np.arccos(D)
        q_shoulder = (np.arctan2(z_eff, r_eff)
                      - np.arctan2(L3 * np.sin(q_elbow), L2 + L3 * np.cos(q_elbow)))

        R_arm = (_Rotation.from_euler('z', q_waist) *
                 _Rotation.from_euler('y', q_shoulder) *
                 _Rotation.from_euler('y', q_elbow))
        R_des_base = R_des_world
        R_wrist = R_arm.inv() * R_des_base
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
        if contact_normal is None:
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
        return abs(float(np.dot(contact_normal, y_cyl))) < EDGE_FOUL_THRESHOLD

    def _check_done(self, ball_pos: np.ndarray, contact_table_opp: bool) -> tuple[bool, bool]:
        if self._prebounce_racket_hit:
            return True, False

        # Successo: in V2 non dovrebbe mai essere raggiunto via _check_done
        # (l'episodio termina in _handle_contact), ma viene mantenuto per robustezza.
        if self._had_contact and contact_table_opp:
            if self._landing_pos is None:
                self._landing_pos  = ball_pos.copy()
                self._landing_type = "opp_table"
            return True, False

        if not self._had_contact and contact_table_opp:
            return True, False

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
            return True, False

        if self._own_bounce_count >= 2:
            return True, False

        if self._racket_hit_count >= 2:
            return True, False

        if self._step_count >= self.max_episode_steps:
            return False, True

        return False, False

    def _track_contact_diagnostics(
        self,
        arm_first:     bool,
        table_own_new: bool,
        ball_pos:      np.ndarray,
        info:          dict,
    ) -> None:
        """Registra la posizione del secondo contatto per i plot diagnostici."""
        if self._second_contact_pos is None:
            if arm_first:
                self._second_contact_pos  = ball_pos.copy()
                self._second_contact_type = "arm"
            elif table_own_new and self._own_bounce_count == 2 and not self._had_contact:
                self._second_contact_pos  = ball_pos.copy()
                self._second_contact_type = "table"
        info["second_contact_pos"]  = self._second_contact_pos
        info["second_contact_type"] = self._second_contact_type

    def _init_renderer(self):
        try:
            import mujoco.viewer
            self._renderer = mujoco.viewer.launch_passive(self.model, self.data)
            self._renderer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
            self._renderer.cam.distance  = 5.5
            self._renderer.cam.azimuth   = 160
            self._renderer.cam.elevation = -20
            self._renderer.cam.lookat[:] = [0.0, 0.0, 0.85]
        except Exception as e:
            print(f"[PingPongEnvV2] Viewer unavailable: {e}")
            self._renderer = None
