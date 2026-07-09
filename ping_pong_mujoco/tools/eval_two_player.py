"""
eval_two_player.py — Valutazione visiva: due robot identici che si sfidano.

Il modello è stato addestrato dal lancio della palla al colpo con la racchetta
(o alla terminazione dell'episodio). Questo script gestisce l'alternanza:

  FASE_A: robot A attivo (usa la policy), robot B ritorna alla posa home
  FASE_B: robot B attivo (usa la policy), robot A ritorna alla posa home

Il passaggio di fase avviene sul rising-edge del contatto racchetta-palla.
Il rally si conclude quando la palla muore (OOB, pavimento, doppio rimbalzo,
timeout). Dopo ogni rally la palla viene respawnata sul lato del prossimo
ricevitore.

Utilizzo:
    python -m ping_pong_mujoco.tools.eval_two_player \\
        --model models_mujoco/sac_joints_fs4/best_model.zip \\
        --algo sac --action-mode joints --n-stack 1 \\
        --rallies 20 --realtime 1.0
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy
from stable_baselines3 import SAC, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


# ── Costanti (identiche a ping_pong_env_v2.py) ─────────────────────────────────

TABLE_Z = 0.76
NET_Z   = 0.9125

OOB_X = (-3.0,  3.0)
OOB_Y = (-1.5,  1.5)
OOB_Z = ( 0.0,  4.0)

RACKET_X     = (0.0, 1.60)
RACKET_Y     = (-1.0, 1.0)
RACKET_Z     = (0.76, 3.10)
RACKET_ROLL  = (-np.pi * 165 / 180, np.pi * 165 / 180)
RACKET_PITCH = (-np.pi / 4, np.pi / 4)
RACKET_YAW   = (-np.pi / 4, np.pi / 4)

HOME_QPOS    = np.array([0.0, 0.5, -1.8, 0.0, 0.0, 0.0], dtype=np.float32)
JOINT_LOW    = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6], dtype=np.float32)
JOINT_HIGH   = np.array([ 3.14,  3.14,  3.14,  1.6,  1.6,  1.6], dtype=np.float32)
JOINTS_DELTA = 0.2
CART_DELTA_POS = JOINTS_DELTA * 0.70
CART_DELTA_ROT = JOINTS_DELTA

_ACT_LOW_J  = np.full(6, -JOINTS_DELTA, dtype=np.float32)
_ACT_HIGH_J = np.full(6,  JOINTS_DELTA, dtype=np.float32)
_ACT_LOW_C  = np.array([-CART_DELTA_POS]*3 + [-CART_DELTA_ROT]*3, dtype=np.float32)
_ACT_HIGH_C = np.array([ CART_DELTA_POS]*3 + [ CART_DELTA_ROT]*3, dtype=np.float32)

SIM_STEPS_PER_CTRL = 20   # 1000 Hz sim / 50 Hz controllo
CTRL_DT            = 0.02

# Passi ctrl da attendere dopo un colpo prima di attivare il pilota automatico
# di rientro a HOME, per evitare movimenti bruschi che alterano la traiettoria.
# 6 passi = 0.12 s a 50 Hz.
HOME_RETURN_DELAY = 6

# Parametri spawn palla (da ping_pong_env_v2.py)
_SPAWN_X   = (-1.30, -0.05)
_SPAWN_Y   = (-0.60,  0.60)
_SPAWN_Z   = (TABLE_Z + 0.02, TABLE_Z + 1.00)
_LAND_X    = ( 0.10,  1.20)
_LAND_Y    = (-0.60,  0.60)
_T_MIN     = 0.35
_T_MAX     = 0.65
_VX_MIN    = 0.4
_VX_MAX    = 5.5
_SPEED_MAX = 7.5
_TAN_MAX   = np.tan(np.radians(50.0))
_G         = 9.81
LAUNCH_SPIN = 25.0

XML_PATH = str(
    Path(__file__).resolve().parents[1] / "models" / "ping_pong_two_player.xml"
)


# ── Mappa sensori ───────────────────────────────────────────────────────────────

class _SensorMap:
    """Precalcola gli slice in sensordata per evitare lookup a runtime."""

    def __init__(self, m: mujoco.MjModel) -> None:
        def _sl(name: str, dim: int) -> slice:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise RuntimeError(f"Sensore non trovato: {name!r}")
            a = m.sensor_adr[sid]
            return slice(a, a + dim)

        def _idx(name: str) -> int:
            sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, name)
            if sid < 0:
                raise RuntimeError(f"Sensore non trovato: {name!r}")
            return m.sensor_adr[sid]

        # Palla (condivisa)
        self.ball_pos = _sl("ball_pos", 3)
        self.ball_vel = _sl("ball_vel", 3)

        # Robot A — frame world
        self.racket_pos_a    = _sl("racket_pos",    3)
        self.racket_quat_a   = _sl("racket_quat",   4)
        self.racket_vel_a    = _sl("racket_vel",     3)
        self.racket_angvel_a = _sl("racket_angvel",  3)
        self.joints_a        = _sl("q_waist",        1).start  # inizio slice joints A
        self.joints_a_sl     = slice(
            _idx("q_waist"), _idx("q_z_wrist") + 1
        )
        self.contact_a = _idx("racket_contact")

        # Robot B — frame world
        self.racket_pos_b    = _sl("racket_pos_b",   3)
        self.racket_quat_b   = _sl("racket_quat_b",  4)
        self.racket_vel_b    = _sl("racket_vel_b",   3)
        self.racket_angvel_b = _sl("racket_angvel_b", 3)
        self.joints_b_sl     = slice(
            _idx("q_waist_b"), _idx("q_z_wrist_b") + 1
        )
        self.contact_b = _idx("racket_contact_b")


# ── Helpers osservazione ────────────────────────────────────────────────────────

def _quat_to_rpy(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    roll  = np.arctan2(2*(w*x + y*z), 1 - 2*(x*x + y*y))
    pitch = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    yaw   = np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))
    return np.array([roll, pitch, yaw], dtype=np.float32)


def _build_obs_A(sd: np.ndarray, sm: _SensorMap, joints_mode: bool) -> np.ndarray:
    """Osservazione robot A — coordinate world dirette."""
    parts = [
        sd[sm.ball_pos],
        sd[sm.ball_vel],
        sd[sm.racket_pos_a],
        _quat_to_rpy(sd[sm.racket_quat_a]),
        sd[sm.racket_vel_a],
        sd[sm.racket_angvel_a],
    ]
    if joints_mode:
        parts.append(sd[sm.joints_a_sl])
    return np.concatenate(parts).astype(np.float32)


def _build_obs_B(sd: np.ndarray, sm: _SensorMap, joints_mode: bool) -> np.ndarray:
    """
    Osservazione robot B rispecchiata per corrispondere alla distribuzione
    di training del robot A.

    Robot B ha base euler="0 0 π" → locale X = −X_world, locale Y = −Y_world.

    Trasformazione per ricondurre l'obs di B al frame di A (x-flip attorno a YZ):
      ball_pos.x       → −ball_pos.x
      ball_vel.x       → −ball_vel.x
      racket_pos.x     → −racket_pos.x   (B: x∈[−1.60,0] → A-like: [0,1.60])
      racket_rpy       → [−roll, pitch, π−yaw]   (verificato numericamente)
      racket_vel.x     → −racket_vel.x
      racket_angvel    → [ωx, −ωy, −ωz]  (pseudovettore sotto riflessione x)

    Joint angles — per la simmetria Rz(π) della base:
      q_waist    → −q_waist_B   (senso opposto attorno a Z)
      q_shoulder → q_shoulder_B (invariato)
      q_elbow    → q_elbow_B    (invariato)
      q_x_wrist  → −q_x_wrist_B (locale X invertito)
      q_y_wrist  → q_y_wrist_B  (invariato)
      q_z_wrist  → −q_z_wrist_B (simmetria polso)
    """
    ball_pos = sd[sm.ball_pos].copy();  ball_pos[0] *= -1
    ball_vel = sd[sm.ball_vel].copy();  ball_vel[0] *= -1

    rp = sd[sm.racket_pos_b].copy();    rp[0] *= -1
    rpy = _quat_to_rpy(sd[sm.racket_quat_b])
    # Trasformazione empirica: roll_A=-roll_B, pitch_A=pitch_B, yaw_A=π-yaw_B
    rpy[0] *= -1
    rpy[2] = np.pi - rpy[2]
    if rpy[2] > np.pi:  rpy[2] -= 2.0 * np.pi

    rv = sd[sm.racket_vel_b].copy();    rv[0] *= -1
    rav = sd[sm.racket_angvel_b].copy(); rav[1] *= -1;  rav[2] *= -1

    parts = [ball_pos, ball_vel, rp, rpy, rv, rav]
    if joints_mode:
        j = sd[sm.joints_b_sl].copy()  # [q_waist, q_sh, q_el, q_xw, q_yw, q_zw]
        j[0] *= -1   # q_waist
        j[3] *= -1   # q_x_wrist
        j[5] *= -1   # q_z_wrist
        parts.append(j)
    return np.concatenate(parts).astype(np.float32)


# ── IK (identica a PingPongEnvV2) ──────────────────────────────────────────────

def _ik(cart: np.ndarray, base_x: float, elbow_up: bool = False) -> np.ndarray:
    """
    IK sferica per un braccio con base in (base_x, 0, 0).

    Robot A: base_x=+1.60, euler="0 0 0"   → x_r = x_world − 1.60,  y_r = +y_world
    Robot B: base_x=−1.60, euler="0 0 π"   → x_r = −(x_world+1.60), y_r = −y_world
      (B locale X = −X_world e locale Y = −Y_world per la rotazione di base Rz(π))
    """
    x_w, y_w, z_w, roll, pitch, yaw = cart
    R_des = R_scipy.from_euler('xyz', [roll, pitch, yaw])
    wrist_x = R_des.as_matrix()[:, 0]
    pw = np.array([x_w, y_w, z_w]) + 0.18 * wrist_x  # L_handle = 0.18

    if base_x > 0:
        x_r = pw[0] - base_x
        y_r = pw[1]
    else:
        x_r = -(pw[0] + abs(base_x))
        y_r = -pw[1]          # ← B locale Y = −Y_world

    z_r = pw[2]
    L1, L2, L3 = 1.60, 0.70, 0.70
    r_eff = max(np.hypot(x_r, y_r), 1e-3)
    z_eff = z_r - L1

    q_waist = np.arctan2(-y_r, -x_r)
    D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2*L2*L3), -1.0, 1.0)
    q_elbow    = np.arccos(D) if elbow_up else -np.arccos(D)
    q_shoulder = (np.arctan2(z_eff, r_eff)
                  - np.arctan2(L3*np.sin(q_elbow), L2 + L3*np.cos(q_elbow)))

    R_arm = (R_scipy.from_euler('z', q_waist) *
             R_scipy.from_euler('y', q_shoulder) *
             R_scipy.from_euler('y', q_elbow))
    # Robot B ha base euler="0 0 π": la FK reale è Rz(π)*R_arm*R_wrist,
    # quindi R_wrist = R_arm⁻¹ * Rz(π) * R_des (Rz(-π) == Rz(π))
    if base_x < 0:
        R_wrist = R_arm.inv() * R_scipy.from_euler('z', np.pi) * R_des
    else:
        R_wrist = R_arm.inv() * R_des
    qx, qy, qz = R_wrist.as_euler('XYZ')

    j = np.array([q_waist, q_shoulder, q_elbow,
                  np.clip(qx, *RACKET_ROLL),
                  np.clip(qy, *RACKET_PITCH),
                  np.clip(qz, *RACKET_YAW)], dtype=np.float32)
    return np.clip(j, JOINT_LOW, JOINT_HIGH)


# ── Applicazione azioni ─────────────────────────────────────────────────────────

def _denorm(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return lo + (a + 1.0) / 2.0 * (hi - lo)


def _apply_A(data: mujoco.MjData, sd: np.ndarray, sm: _SensorMap,
             action: np.ndarray, joints_mode: bool) -> None:
    if joints_mode:
        delta = _denorm(action, _ACT_LOW_J, _ACT_HIGH_J)
        data.ctrl[0:6] = np.clip(data.ctrl[0:6] + delta, JOINT_LOW, JOINT_HIGH)
    else:
        delta = _denorm(action, _ACT_LOW_C, _ACT_HIGH_C)
        rp  = sd[sm.racket_pos_a]
        rpy = _quat_to_rpy(sd[sm.racket_quat_a])
        pose = np.concatenate([rp, rpy]) + delta
        pose[0] = np.clip(pose[0], *RACKET_X)
        pose[1] = np.clip(pose[1], *RACKET_Y)
        pose[2] = np.clip(pose[2], *RACKET_Z)
        pose[3] = np.clip(pose[3], *RACKET_ROLL)
        pose[4] = np.clip(pose[4], *RACKET_PITCH)
        pose[5] = np.clip(pose[5], *RACKET_YAW)
        data.ctrl[0:6] = _ik(pose, +1.60)


def _apply_B(data: mujoco.MjData, sd: np.ndarray, sm: _SensorMap,
             action: np.ndarray, joints_mode: bool) -> None:
    """
    Applica l'azione della policy (generata nel frame rispecchiato = frame A)
    ai giunti / cartesiano reale di robot B.

    Joints: la policy outputs Δq nel frame A. Per ricondurlo al frame B:
      Δq_waist, Δq_x_wrist, Δq_z_wrist → negati  (stessa regola del joint mirroring)
      Δq_shoulder, Δq_elbow, Δq_y_wrist → invariati

    Cartesian: il delta della policy è in frame A-equivalente.
      Converti la posa attuale di B in frame A-equivalente, applica il delta,
      clipa ai limiti di A, poi riconverti in frame B reale per l'IK.
      Trasf. B→A: x→−x, roll→−roll, pitch→pitch, yaw→π−yaw  (+ wrap a [−π,π])
      Trasf. A→B: inversa identica (involuzione su x e roll; π−yaw è autoreciprocao)
    """
    if joints_mode:
        delta = _denorm(action, _ACT_LOW_J, _ACT_HIGH_J)
        delta_b = delta.copy()
        delta_b[0] *= -1   # Δq_waist
        delta_b[3] *= -1   # Δq_x_wrist
        delta_b[5] *= -1   # Δq_z_wrist
        data.ctrl[6:12] = np.clip(data.ctrl[6:12] + delta_b, JOINT_LOW, JOINT_HIGH)
    else:
        delta_m = _denorm(action, _ACT_LOW_C, _ACT_HIGH_C)

        # Posa attuale di B nel frame world
        rp_b  = sd[sm.racket_pos_b].copy()
        rpy_b = _quat_to_rpy(sd[sm.racket_quat_b])

        # Converti in A-equivalente
        yaw_a_equiv = np.pi - rpy_b[2]
        if yaw_a_equiv > np.pi: yaw_a_equiv -= 2.0 * np.pi
        pose_a = np.array([-rp_b[0], rp_b[1], rp_b[2],
                           -rpy_b[0], rpy_b[1], yaw_a_equiv])

        # Applica delta e clipa ai limiti del training env (frame A)
        pose_a += delta_m
        pose_a[0] = np.clip(pose_a[0], *RACKET_X)
        pose_a[1] = np.clip(pose_a[1], *RACKET_Y)
        pose_a[2] = np.clip(pose_a[2], *RACKET_Z)
        pose_a[3] = np.clip(pose_a[3], *RACKET_ROLL)
        pose_a[4] = np.clip(pose_a[4], *RACKET_PITCH)
        pose_a[5] = np.clip(pose_a[5], *RACKET_YAW)

        # Riconverti in frame B reale
        yaw_b_real = np.pi - pose_a[5]
        if yaw_b_real > np.pi: yaw_b_real -= 2.0 * np.pi
        pose_b = np.array([-pose_a[0], pose_a[1], pose_a[2],
                           -pose_a[3], pose_a[4], yaw_b_real])
        data.ctrl[6:12] = _ik(pose_b, -1.60)


# ── Spawn palla ─────────────────────────────────────────────────────────────────

def _sample_trajectory(rng: np.random.Generator) -> tuple[float, ...]:
    """Campiona una traiettoria balistica valida (stessa logica di PingPongEnvV2)."""
    for _ in range(300):
        x0 = rng.uniform(*_SPAWN_X)
        y0 = rng.uniform(*_SPAWN_Y)
        z0 = rng.uniform(*_SPAWN_Z)
        xT = rng.uniform(*_LAND_X)
        yT = rng.uniform(*_LAND_Y)
        t  = rng.uniform(_T_MIN, _T_MAX)
        vx = (xT - x0) / t
        vy = (yT - y0) / t
        vz = (TABLE_Z - z0) / t + 0.5 * _G * t
        if not (_VX_MIN <= vx <= _VX_MAX):
            continue
        if np.sqrt(vx**2 + vy**2 + vz**2) > _SPEED_MAX:
            continue
        if abs(vy) > vx * _TAN_MAX:
            continue
        t_net = -x0 / vx
        if z0 + vz * t_net - 0.5 * _G * t_net**2 < NET_Z + 0.05:
            continue
        return x0, y0, z0, vx, vy, vz
    # Fallback deterministico
    x0, z0, t = -0.60, TABLE_Z + 0.40, 0.55
    vx = (0.50 - x0) / t
    vz = (TABLE_Z - z0) / t + 0.5 * _G * t
    return x0, 0.0, z0, vx, 0.0, vz


def _spawn_ball(
    model: mujoco.MjModel,
    data:  mujoco.MjData,
    rng:   np.random.Generator,
    serve_to: str,          # 'A' → palla verso x>0;  'B' → palla verso x<0
) -> None:
    x0, y0, z0, vx, vy, vz = _sample_trajectory(rng)
    if serve_to == 'B':
        # Specchia la traiettoria: palla spawna a x>0 e si muove verso x<0
        x0, vx = -x0, -vx
    data.qpos[0:3] = [x0, y0, z0]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[0:3] = [vx, vy, vz]
    wx = rng.uniform(-LAUNCH_SPIN, LAUNCH_SPIN)
    wy = rng.uniform(-LAUNCH_SPIN, LAUNCH_SPIN)
    wz = rng.uniform(-LAUNCH_SPIN * 0.5, LAUNCH_SPIN * 0.5)
    data.qvel[3:6] = [wx, wy, wz]
    mujoco.mj_forward(model, data)


# ── Frame stack ─────────────────────────────────────────────────────────────────

class _FrameStack:
    def __init__(self, n: int) -> None:
        self._n   = n
        self._buf: deque[np.ndarray] = deque(maxlen=n)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self._buf.clear()
        for _ in range(self._n):
            self._buf.append(obs.copy())
        return np.concatenate(list(self._buf)).astype(np.float32)

    def step(self, obs: np.ndarray) -> np.ndarray:
        self._buf.append(obs.copy())
        return np.concatenate(list(self._buf)).astype(np.float32)


# ── Loop principale ─────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:  # noqa: C901
    # ── Risolvi path modello ─────────────────────────────────────────────────
    if args.model:
        model_path = str(Path(args.model).with_suffix(""))
        run_dir    = Path(model_path).parent
    else:
        candidates = sorted(
            Path("models_mujoco").glob("*/best_model.zip"),
            key=lambda p: p.stat().st_mtime,
        )
        if not candidates:
            raise FileNotFoundError("Nessun modello trovato. Usa --model.")
        model_path = str(candidates[-1].with_suffix(""))
        run_dir    = candidates[-1].parent
        print(f"Modello auto-rilevato: {model_path}.zip")

    joints_mode = args.action_mode == "joints"
    obs_dim     = 18 + (6 if joints_mode else 0)   # 18 o 24 per frame
    n_stack     = max(1, args.n_stack)

    # ── Carica SB3 ──────────────────────────────────────────────────────────
    AlgoCls = SAC if args.algo == "sac" else DDPG
    agent   = AlgoCls.load(f"{model_path}.zip")
    print(f"Caricato: {model_path}.zip  [{args.algo.upper()}, "
          f"action_mode={args.action_mode}, n_stack={n_stack}]")

    # ── VecNormalize (opzionale) ─────────────────────────────────────────────
    vn      = None
    vn_path = run_dir / "vecnormalize.pkl"
    if vn_path.exists():
        from ping_pong_mujoco.envs.ping_pong_env_v2 import PingPongEnvV2
        _dummy = DummyVecEnv([lambda: PingPongEnvV2(action_mode=args.action_mode)])
        vn = VecNormalize.load(str(vn_path), _dummy)
        vn.training    = False
        vn.norm_reward = False
        print(f"VecNormalize: {vn_path}")

    def _normalize(obs: np.ndarray) -> np.ndarray:
        if vn is not None:
            return vn.normalize_obs(obs.reshape(1, -1))[0]
        return obs

    def _predict(obs: np.ndarray) -> np.ndarray:
        action, _ = agent.predict(_normalize(obs), deterministic=True)
        return action

    # ── Setup MuJoCo ────────────────────────────────────────────────────────
    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    mj_data  = mujoco.MjData(mj_model)
    sm       = _SensorMap(mj_model)
    rng      = np.random.default_rng(args.seed)

    def _gid(name: str) -> int:
        return mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, name)

    GID_BALL      = _gid("ball")
    GID_RACKET_A  = _gid("racket_geom")
    GID_RACKET_B  = _gid("racket_geom_b")
    GID_TABLE_OWN = _gid("table_own")   # x>0 (lato A)
    GID_TABLE_OPP = _gid("table_opp")   # x<0 (lato B)

    # ── Frame stack per i due robot ─────────────────────────────────────────
    fs_A = _FrameStack(n_stack)
    fs_B = _FrameStack(n_stack)

    # ── Viewer ───────────────────────────────────────────────────────────────
    viewer = mujoco.viewer.launch_passive(mj_model, mj_data)
    viewer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.distance  = 6.5
    viewer.cam.azimuth   = 180.0
    viewer.cam.elevation = -18.0
    viewer.cam.lookat[:] = [0.0, 0.0, 0.90]
    print("Viewer aperto. Inizio valutazione...\n")

    # ── Statistiche ─────────────────────────────────────────────────────────
    total_rallies = 0
    score_A = 0   # A segna sul lato di B
    score_B = 0   # B segna sul lato di A

    # ── Funzioni di reset ────────────────────────────────────────────────────

    def _full_reset(serve_to: str) -> dict:
        """Reset completo: robot a home, palla respawnata."""
        mujoco.mj_resetData(mj_model, mj_data)
        mj_data.qpos[7:13]  = HOME_QPOS
        mj_data.qpos[13:19] = HOME_QPOS
        mj_data.ctrl[0:6]   = HOME_QPOS
        mj_data.ctrl[6:12]  = HOME_QPOS
        mujoco.mj_forward(mj_model, mj_data)
        _spawn_ball(mj_model, mj_data, rng, serve_to)
        sd = mj_data.sensordata
        obs_a_raw = _build_obs_A(sd, sm, joints_mode)
        obs_b_raw = _build_obs_B(sd, sm, joints_mode)
        return {
            "phase":          serve_to,          # chi è attivo
            "phase_steps":    0,
            "obs_a":          fs_A.reset(obs_a_raw),
            "obs_b":          fs_B.reset(obs_b_raw),
            "prev_contact_a": False,
            "prev_contact_b": False,
            "bounce_a":       0,                 # rimbalzi sul lato A
            "bounce_b":       0,                 # rimbalzi sul lato B
            "prev_table_a":   False,
            "prev_table_b":   False,
            "last_hitter":    None,
            "home_delay":     0,     # passi rimanenti prima di attivare il rientro a home
        }

    # ── Loop rallies ────────────────────────────────────────────────────────
    serve_to = 'A'
    state    = _full_reset(serve_to)
    rally_n  = 0

    while rally_n < args.rallies and viewer.is_running():
        t_ctrl = time.monotonic()
        sd     = mj_data.sensordata

        # ── Applica azioni ───────────────────────────────────────────────────
        if state["phase"] == 'A':
            _apply_A(mj_data, sd, sm, _predict(state["obs_a"]), joints_mode)
            # B torna a home solo dopo il delay post-colpo
            if state["home_delay"] == 0:
                mj_data.ctrl[6:12] = HOME_QPOS
        else:
            _apply_B(mj_data, sd, sm, _predict(state["obs_b"]), joints_mode)
            # A torna a home solo dopo il delay post-colpo
            if state["home_delay"] == 0:
                mj_data.ctrl[0:6] = HOME_QPOS

        if state["home_delay"] > 0:
            state["home_delay"] -= 1

        # ── Simula SIM_STEPS_PER_CTRL passi fisici ───────────────────────────
        hit_a     = False
        hit_b     = False
        table_a   = False   # palla toccato lato A in questo ctrl step
        table_b   = False

        for _ in range(SIM_STEPS_PER_CTRL):
            mujoco.mj_step(mj_model, mj_data)
            for ci in range(mj_data.ncon):
                c  = mj_data.contact[ci]
                g1, g2 = c.geom1, c.geom2
                if g1 == GID_BALL or g2 == GID_BALL:
                    other = g2 if g1 == GID_BALL else g1
                    if   other == GID_RACKET_A:  hit_a   = True
                    elif other == GID_RACKET_B:  hit_b   = True
                    elif other == GID_TABLE_OWN: table_a = True
                    elif other == GID_TABLE_OPP: table_b = True

        # ── Aggiorna osservazioni ────────────────────────────────────────────
        sd        = mj_data.sensordata
        ball_pos  = sd[sm.ball_pos].copy()

        obs_a_raw = _build_obs_A(sd, sm, joints_mode)
        obs_b_raw = _build_obs_B(sd, sm, joints_mode)
        state["obs_a"] = fs_A.step(obs_a_raw)
        state["obs_b"] = fs_B.step(obs_b_raw)

        # ── Rising edge racchetta ────────────────────────────────────────────
        hit_a_edge = hit_a and not state["prev_contact_a"]
        hit_b_edge = hit_b and not state["prev_contact_b"]
        state["prev_contact_a"] = hit_a
        state["prev_contact_b"] = hit_b

        # ── Rimbalzi sul tavolo (rising edge) ───────────────────────────────
        new_bounce_a = table_a and not state["prev_table_a"]
        new_bounce_b = table_b and not state["prev_table_b"]
        if new_bounce_a:
            state["bounce_a"] += 1
        if new_bounce_b:
            state["bounce_b"] += 1
        state["prev_table_a"] = table_a
        state["prev_table_b"] = table_b

        state["phase_steps"] += 1

        # ── Punteggio (solo al PRIMO atterraggio dopo il colpo) ─────────────
        # table_own = lato A (x>0);  table_opp = lato B (x<0)
        if new_bounce_b and state["last_hitter"] == 'A':
            score_A += 1
            print(f"  Rally {total_rallies+1:3d}: PUNTO A  ({score_A}–{score_B})")
        if new_bounce_a and state["last_hitter"] == 'B':
            score_B += 1
            print(f"  Rally {total_rallies+1:3d}: PUNTO B  ({score_A}–{score_B})")

        # ── Cambio fase: chi ha colpito la palla? ────────────────────────────
        switched = False
        if state["phase"] == 'A' and hit_a_edge:
            state["last_hitter"] = 'A'
            state["phase"]       = 'B'
            state["phase_steps"] = 0
            state["bounce_b"]    = 0
            state["home_delay"]  = HOME_RETURN_DELAY   # A non torna subito a home
            # Resetta frame stack di B: nuovo "episodio" per B
            state["obs_b"] = fs_B.reset(obs_b_raw)
            switched = True

        elif state["phase"] == 'B' and hit_b_edge:
            state["last_hitter"] = 'B'
            state["phase"]       = 'A'
            state["phase_steps"] = 0
            state["bounce_a"]    = 0
            state["home_delay"]  = HOME_RETURN_DELAY   # B non torna subito a home
            state["obs_a"] = fs_A.reset(obs_a_raw)
            switched = True

        # ── Fine rally ───────────────────────────────────────────────────────
        rally_over = False
        reason     = ""

        if _ball_dead(ball_pos):
            rally_over = True
            reason     = "OOB/pavimento"
        elif state["phase"] == 'A' and state["bounce_a"] >= 2:
            rally_over = True
            reason     = "doppio rimbalzo lato A"
        elif state["phase"] == 'B' and state["bounce_b"] >= 2:
            rally_over = True
            reason     = "doppio rimbalzo lato B"
        elif state["phase_steps"] >= 500:
            rally_over = True
            reason     = "timeout"

        if rally_over:
            total_rallies += 1
            rally_n       += 1
            if args.verbose:
                print(f"  Rally {total_rallies:3d} terminato: {reason}  "
                      f"(passi fase={state['phase_steps']})")
            if rally_n < args.rallies:
                serve_to = 'B' if serve_to == 'A' else 'A'
                state    = _full_reset(serve_to)

        # ── Render ───────────────────────────────────────────────────────────
        viewer.sync()
        if args.realtime > 0.0:
            gap = CTRL_DT / args.realtime - (time.monotonic() - t_ctrl)
            if gap > 0:
                time.sleep(gap)

    viewer.close()

    print(f"\n{'='*50}")
    print(f"Rally totali : {total_rallies}")
    print(f"Punti A      : {score_A}")
    print(f"Punti B      : {score_B}")
    print(f"{'='*50}")


def _ball_dead(pos: np.ndarray) -> bool:
    return (pos[2] < OOB_Z[0]
            or pos[0] < OOB_X[0] or pos[0] > OOB_X[1]
            or pos[1] < OOB_Y[0] or pos[1] > OOB_Y[1]
            or pos[2] > OOB_Z[1])


# ── CLI ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser(description="Two-player ping pong evaluation")
    p.add_argument("--model",        type=str,   default=None,
                   help="Path al file .zip (o directory) del modello")
    p.add_argument("--algo",         type=str,   default="sac",
                   choices=["sac", "ddpg"])
    p.add_argument("--action-mode",  type=str,   default="joints",
                   choices=["joints", "cartesian"])
    p.add_argument("--n-stack",      type=int,   default=1,
                   help="Frame stack (usa 4 per modelli fs4)")
    p.add_argument("--rallies",      type=int,   default=20,
                   help="Numero di rally totali da simulare")
    p.add_argument("--realtime",     type=float, default=1.0,
                   help="Fattore realtime (1=tempo reale, 0=massima velocità)")
    p.add_argument("--seed",         type=int,   default=42)
    p.add_argument("--verbose",      action="store_true")
    main_args = p.parse_args()
    run(main_args)


if __name__ == "__main__":
    main()
