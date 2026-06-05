"""
Domain Randomization wrapper per PingPongEnv.

Scopo principale: valutazione della robustezza sim-to-sim MuJoCo → Gazebo.
  - Train con DR attivo  → policy esposta a fisica variabile durante l'apprendimento
  - Eval con DR attivo   → misura del degradation su fisica mai vista (out-of-distribution)
  - Confronto DR vs no-DR→ indice di robustezza della policy

Componenti:
  1. Physics randomization  — restituzione palla/tavolo (ODE ≠ MuJoCo solver),
                              smorzamento e frictionloss giunti (residuo numerico)
  2. Velocity EMA filter    — filtro esponenziale su vel. palla e racket: modella la
                              stima via differenze finite + EMA di ros_interface.py
  3. Timestep jitter        — variazione durata step MuJoCo per modellare scheduling non-RT
  4. Action delay           — latenza 1 step strutturale (ros_gz_bridge locale)
  5. Observation delay      — buffer osservazione 0-1 step (callback ROS in locale)

Nota sul modello di velocità Gazebo/ROS:
  In ros_interface.py la velocità è stimata come:
      v(t) = 0.8 * Δpos/Δt + 0.2 * v(t-1)
  ovvero, nella notazione standard EMA con α = peso sull'estimate precedente:
      α_ros = 0.2  (peso 0.8 sul nuovo campione → filtro quasi trasparente)
  MuJoCo usa un sensore di velocità diretto → nessuna derivazione, nessun lag.
  Il DR modella questa differenza con vel_ema_alpha campionato per episodio
  nell'intorno di α_ros=0.2, con variazione che copre jitter di callback e
  variazioni di rate publish.
  Posizioni e orientamenti in Gazebo sono geometricamente esatti (no rumore hardware):
  il DR non modifica pos/rpy, solo le velocità tramite EMA.

Sviluppo futuro (Gazebo/ROS):
  Il wrapper modifica direttamente i buffer MuJoCo (model.body_mass, geom_solref, …)
  e non dipende da ROS. Per il passaggio a Gazebo basterà adattare la factory make_env_dr
  con il driver Gazebo senza modificare la logica DR.
  Attrito con rolling friction e Magnus effect richiedono plugin Gazebo (vedi DRConfig).

Integrazione con train.py (--dr-train / --dr-eval):
    python train.py --preset train_sac_cartesian --dr-train --dr-preset full
    python train.py --preset eval_sac            --dr-eval  --dr-preset full
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple

import mujoco
import numpy as np
import gymnasium as gym

from ping_pong_mujoco.ping_pong_env import PingPongEnv


# ── Configurazione ────────────────────────────────────────────────────────────

@dataclass
class DRConfig:
    """
    Parametri di domain randomization.

    Range fisici: fattori moltiplicativi attorno ai valori nominali del modello.
      factor > 1 → parametro aumenta rispetto al nominale
      factor < 1 → parametro diminuisce rispetto al nominale

    EMA velocità: α = peso sull'estimate precedente (notazione standard).
      α=0.0 → pass-through (MuJoCo-like, velocità istantanea)
      α=0.2 → valore nominale ros_interface (0.8·v_new + 0.2·v_old)
      α=0.5 → filtraggio moderato
    """

    # ── Restituzione palla / tavolo ───────────────────────────────────────────
    # Il modello di contatto ODE (Gazebo) e MuJoCo usano formalismi diversi:
    # MuJoCo usa impedenza [-kp, -kd] (solref), ODE usa restitution + ERP/CFM.
    # Anche a parità di parametro numerico, il comportamento del rimbalzo differisce
    # → principale fonte di errore fisico sim-to-sim, non eliminabile per accordatura.
    ball_restitution_range:  Tuple[float, float] = (0.85, 1.10)
    table_restitution_range: Tuple[float, float] = (0.85, 1.10)

    # ── Giunti robot ─────────────────────────────────────────────────────────
    # Damping e frictionloss possono essere accordati a valori identici in Gazebo,
    # ma il trattamento numerico dell'integratore ODE vs MuJoCo introduce un residuo
    # comportamentale. Randomizzazione ridotta per coprire solo questo residuo.
    joint_damping_range:  Tuple[float, float] = (0.85, 1.15)   # ±15% residuo numerico
    joint_friction_range: Tuple[float, float] = (0.70, 1.30)   # ±30% residuo numerico

    # Magnus effect — NON implementato.

    # ── Filtro EMA velocità ───────────────────────────────────────────────────
    # Modella la stima di velocità in ros_interface.py via differenze finite + EMA:
    #   v_obs(t) = (1-α) · v_true(t) + α · v_obs(t-1)
    # α campionato per episodio in [lo, hi].
    #   α=0.0 → velocità istantanea (MuJoCo sensor)
    #   α=0.2 → valore nominale ros_interface (peso 0.8 su nuovo campione)
    #   α=0.5 → filtraggio moderato (jitter callback ROS, undersampling)
    # Range DR_FULL: (0.0, 0.50) copre da MuJoCo-like a filtraggio moderato,
    # con il valore reale ros_interface (α≈0.2) nella metà inferiore del range.
    vel_ema_alpha_range: Tuple[float, float] = (0.0, 0.50)

    # ── Jitter timestep ───────────────────────────────────────────────────────
    # ROS locale: jitter schedulazione ≈ ±1–2 ms → ±2 step a 500 Hz interni.
    timestep_jitter_steps: int = 2

    # ── Latenza azione ────────────────────────────────────────────────────────
    # 1 step = 20 ms: delay strutturale minimo da ros_gz_bridge in locale.
    action_delay_steps: int = 1

    # ── Latenza osservazione ──────────────────────────────────────────────────
    # ROS locale: callback su loopback → delay 0–1 step.
    # 0 → nessun delay, 1 → 20 ms (un ciclo Gazebo in coda prima della lettura)
    max_obs_delay_steps: int = 1

    # ── Attivazione componenti ────────────────────────────────────────────────
    randomize_physics: bool = True
    smooth_obs_vel:    bool = True   # controlla il filtro EMA sulle velocità
    apply_obs_delay:   bool = True


# Preset pronti all'uso
DR_OFF = DRConfig(
    randomize_physics=False, smooth_obs_vel=False,
    apply_obs_delay=False,
    action_delay_steps=0,    timestep_jitter_steps=0,
    max_obs_delay_steps=0,
)

DR_LIGHT = DRConfig(
    # Restituzione ridotta
    ball_restitution_range=(0.92, 1.04),
    table_restitution_range=(0.92, 1.04),
    # Giunti: già ai livelli DR_FULL (±15% e ±30% sono i default)
    # EMA velocità leggero: copre α=0.0 (MuJoCo) → α=0.30
    vel_ema_alpha_range=(0.0, 0.30),
    # Timing locale leggero
    timestep_jitter_steps=1, action_delay_steps=0,
    max_obs_delay_steps=1,
)

DR_FULL = DRConfig()   # default = configurazione completa per sim2sim/sim2real


# ── Wrapper ───────────────────────────────────────────────────────────────────

class PingPongEnvDR(gym.Wrapper):
    """
    Domain Randomization wrapper per PingPongEnv.

    Ad ogni reset():
      • Randomizza parametri fisici MuJoCo (fisica + guadagni)
      • Campiona per-episode: alpha EMA velocità, delay osservazione

    Ad ogni step():
      • Applica ritardo azione → jitter timestep
      • Applica filtro EMA sulle velocità dell'osservazione
      • Applica delay osservazione (buffer)

    Compatibile con SB3 SubprocVecEnv + VecNormalize.
    """

    def __init__(
        self,
        env: gym.Env,
        config: Optional[DRConfig] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(env)
        self._cfg = config or DRConfig()
        self._rng = np.random.default_rng(seed)

        inner: PingPongEnv = self.unwrapped
        m = inner.model

        # ── ID geom rilevanti ─────────────────────────────────────────────
        def _gid(name: str) -> int:
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        self._geom_ids = {
            "ball":      _gid("ball"),
            "racket":    _gid("racket_geom"),
            "table_own": _gid("table_own"),
            "table_opp": _gid("table_opp"),
        }
        self._nom_solref = {k: m.geom_solref[gid].copy() for k, gid in self._geom_ids.items()}

        # ── Giunti braccio ────────────────────────────────────────────────
        _arm_joint_names = ["waist_joint", "shoulder_joint", "elbow_joint",
                            "x_wrist_joint", "y_wrist_joint", "z_wrist_joint"]
        self._joint_dof_ids: list[int] = []
        for jname in _arm_joint_names:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self._joint_dof_ids.append(int(m.jnt_dofadr[jid]))

        if self._joint_dof_ids:
            self._nom_damping      = m.dof_damping[self._joint_dof_ids].copy()
            self._nom_frictionloss = m.dof_frictionloss[self._joint_dof_ids].copy()
        else:
            self._nom_damping      = np.zeros(0)
            self._nom_frictionloss = np.zeros(0)

        # ── Timing ───────────────────────────────────────────────────────
        self._nom_sim_steps: int = inner._sim_steps_per_ctrl

        # ── Buffer latenza azione ─────────────────────────────────────────
        delay = max(0, self._cfg.action_delay_steps)
        self._action_buffer: deque[np.ndarray] = deque(maxlen=delay + 1)
        self._zero_action = np.zeros(env.action_space.shape, dtype=np.float32)

        # ── Filtro EMA velocità (per-episode) ─────────────────────────────
        # Stato interno in float64 per evitare accumulo errori di arrotondamento
        self._ball_vel_ema      = np.zeros(3, dtype=np.float64)
        self._racket_vel_ema    = np.zeros(3, dtype=np.float64)
        self._racket_angvel_ema = np.zeros(3, dtype=np.float64)
        self._obs_vel_alpha: float = 0.0   # campionato per episodio

        # ── Observation delay ─────────────────────────────────────────────
        self._max_obs_delay   = max(0, self._cfg.max_obs_delay_steps)
        self._obs_delay_steps: int = 0
        self._obs_delay_buffer: Optional[deque] = (
            deque(maxlen=self._max_obs_delay + 1) if self._max_obs_delay > 0 else None
        )

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self._cfg.randomize_physics:
            self._randomize_physics()

        # Per-episode: EMA velocità
        if self._cfg.smooth_obs_vel:
            lo, hi = self._cfg.vel_ema_alpha_range
            self._obs_vel_alpha = float(self._rng.uniform(lo, hi))
        else:
            self._obs_vel_alpha = 0.0

        self._action_buffer.clear()

        obs, info = self.env.reset(seed=seed, options=options)

        # Inizializza EMA state alle velocità vere del reset (→ primo obs esatto)
        self._ball_vel_ema[:]     = obs[3:6].astype(np.float64)
        self._racket_vel_ema[:]   = obs[12:15].astype(np.float64)
        self._racket_angvel_ema[:] = obs[15:18].astype(np.float64)

        transformed = self._transform_obs(obs)

        # Per-episode: delay osservazione
        if self._cfg.apply_obs_delay and self._max_obs_delay > 0:
            self._obs_delay_steps = int(self._rng.integers(0, self._max_obs_delay + 1))
            self._obs_delay_buffer.clear()
            for _ in range(self._max_obs_delay + 1):
                self._obs_delay_buffer.append(transformed)
        else:
            self._obs_delay_steps = 0

        return transformed, info

    def step(self, action: np.ndarray):
        # 1. Delay azione
        to_execute = self._get_delayed_action(action)

        # 2. Jitter timestep
        inner = self.unwrapped
        if self._cfg.timestep_jitter_steps > 0:
            jitter = int(self._rng.integers(
                -self._cfg.timestep_jitter_steps,
                self._cfg.timestep_jitter_steps + 1,
            ))
            inner._sim_steps_per_ctrl = max(1, self._nom_sim_steps + jitter)

        obs, reward, terminated, truncated, info = self.env.step(to_execute)

        if self._cfg.timestep_jitter_steps > 0:
            inner._sim_steps_per_ctrl = self._nom_sim_steps

        # 3. Trasforma osservazione (EMA velocità)
        transformed = self._transform_obs(obs)

        # 4. Delay osservazione
        if self._cfg.apply_obs_delay and self._obs_delay_steps > 0 and self._obs_delay_buffer is not None:
            self._obs_delay_buffer.append(transformed)
            return_obs = self._obs_delay_buffer[-(self._obs_delay_steps + 1)]
        else:
            return_obs = transformed

        return return_obs, reward, terminated, truncated, info

    # ── Deleghe ───────────────────────────────────────────────────────────────

    def seed(self, seed=None):
        """Reinitializza il generatore DR.

        Chiamato da VecEnv.seed() prima di ogni eval batch (API gymnasium legacy).
        Garantisce che eval batch con lo stesso seed vedano la stessa sequenza
        di parametri fisici → confronto baseline/DR equo.
        """
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        return self.env.seed(seed)

    def set_difficulty(self, difficulty: float) -> None:
        self.unwrapped.set_difficulty(difficulty)

    # ── Helpers interni ───────────────────────────────────────────────────────

    def _randomize_physics(self) -> None:
        """Randomizza parametri fisici MuJoCo all'inizio dell'episodio."""
        m = self.unwrapped.model
        rng = self._rng
        cfg = self._cfg

        def _scale(nom: float, rng_: Tuple[float, float]) -> float:
            lo, hi = rng_
            f = float(rng.uniform(lo, hi))
            if abs(nom) < 1e-9:
                return 1e-9 * f
            return nom * f

        # Restituzione palla / racchetta
        for key in ("ball", "racket"):
            gid = self._geom_ids[key]
            nom = self._nom_solref[key]
            factor = float(rng.uniform(*cfg.ball_restitution_range))
            new_ref = nom.copy()
            new_ref[1] = nom[1] / factor
            m.geom_solref[gid] = new_ref

        # Restituzione tavolo
        for key in ("table_own", "table_opp"):
            gid = self._geom_ids[key]
            nom = self._nom_solref[key]
            factor = float(rng.uniform(*cfg.table_restitution_range))
            new_ref = nom.copy()
            new_ref[1] = nom[1] / factor
            m.geom_solref[gid] = new_ref

        # Smorzamento e frictionloss giunti
        for i, dof_id in enumerate(self._joint_dof_ids):
            m.dof_damping[dof_id]      = _scale(self._nom_damping[i],      cfg.joint_damping_range)
            m.dof_frictionloss[dof_id] = _scale(self._nom_frictionloss[i], cfg.joint_friction_range)

    def _get_delayed_action(self, action: np.ndarray) -> np.ndarray:
        """Ritarda l'azione di N step (latenza strutturale ros_gz_bridge)."""
        delay = self._cfg.action_delay_steps
        if delay <= 0:
            return action
        self._action_buffer.append(action.copy())
        if len(self._action_buffer) <= delay:
            return self._zero_action
        return self._action_buffer[0]

    def _transform_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Trasforma l'osservazione per modellare la pipeline Gazebo/ROS.

        Posizioni (ball, racket): geometricamente esatte in Gazebo → invariate.

        Velocità (ball, racket lin/ang): stimate via differenze finite + EMA in
        ros_interface.py → modellate con filtro EMA α campionato per episodio.
          α=0   → velocità istantanea (come MuJoCo, baseline)
          α=0.2 → valore nominale ros_interface (0.8·v_new + 0.2·v_old)
          α>0.2 → variabilità di callback rate / scheduling ROS
        """
        out = obs.copy()

        if self._cfg.smooth_obs_vel and self._obs_vel_alpha > 0.0:
            α = self._obs_vel_alpha

            self._ball_vel_ema = α * self._ball_vel_ema + (1.0 - α) * obs[3:6].astype(np.float64)
            out[3:6] = self._ball_vel_ema.astype(np.float32)

            self._racket_vel_ema = α * self._racket_vel_ema + (1.0 - α) * obs[12:15].astype(np.float64)
            out[12:15] = self._racket_vel_ema.astype(np.float32)

            self._racket_angvel_ema = α * self._racket_angvel_ema + (1.0 - α) * obs[15:18].astype(np.float64)
            out[15:18] = self._racket_angvel_ema.astype(np.float32)

        return out


# ── Factory per integrazione con train.py ─────────────────────────────────────

def make_env_dr(
    rank: int,
    run_dir,
    args,
    dr_config: Optional[DRConfig] = None,
    render: bool = False,
    difficulty: float = 1.0,
):
    """Factory compatibile con make_env_fn di train.py, con DR wrappato."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))

    from stable_baselines3.common.monitor import Monitor
    from ping_pong_mujoco.ping_pong_env import PingPongEnv

    base_env = Monitor(
        PingPongEnv(
            max_episode_steps=args.max_episode_steps,
            control_freq_hz=args.control_freq_hz,
            sim_freq_hz=args.sim_freq_hz,
            render_mode="human" if render else None,
            seed=rank,
            realtime_factor=args.realtime_factor,
            action_mode=args.action_mode,
            difficulty=difficulty,
        ),
        str(run_dir / "monitors" / f"monitor_{rank}"),
    )
    return PingPongEnvDR(base_env, config=dr_config or DRConfig(), seed=rank)


# ── Diagnostica rapida ────────────────────────────────────────────────────────

if __name__ == "__main__":
    """
    Lancia 3 episodi con DR attivo e stampa le statistiche dei parametri campionati.

    Uso:
        cd ping_pong_mujoco
        python domain_randomization.py
    """
    from ping_pong_mujoco.ping_pong_env import PingPongEnv

    cfg = DRConfig()
    base = PingPongEnv(max_episode_steps=50, seed=0)
    env  = PingPongEnvDR(base, config=cfg, seed=42)

    nom_steps = env._nom_sim_steps
    j = cfg.timestep_jitter_steps
    freq_lo = 1000 / (nom_steps + j) if j else 1000 / nom_steps
    freq_hi = 1000 / max(1, nom_steps - j) if j else 1000 / nom_steps

    print("=== Domain Randomization — diagnostica ===")
    print(f"  Jitter steps      : ±{j} step  →  freq reale {freq_lo:.0f}–{freq_hi:.0f} Hz")
    print(f"  Action delay      : {cfg.action_delay_steps} step ({cfg.action_delay_steps * 20} ms)")
    print(f"  Obs delay max     : {cfg.max_obs_delay_steps} step ({cfg.max_obs_delay_steps * 20} ms max)")
    lo_e, hi_e = cfg.vel_ema_alpha_range
    print(f"  Vel EMA α range   : [{lo_e:.2f}, {hi_e:.2f}]  (ros_interface nominale α=0.20)")
    print()

    for ep in range(3):
        obs, _ = env.reset()
        m = env.unwrapped.model

        gid_b = env._geom_ids["ball"]
        gid_t = env._geom_ids["table_own"]
        print(f"Episodio {ep + 1}:")
        print(f"  ball_kd       : {abs(m.geom_solref[gid_b][1]):.2f}  (nom {abs(env._nom_solref['ball'][1]):.2f})")
        print(f"  table_kd      : {abs(m.geom_solref[gid_t][1]):.2f}  (nom {abs(env._nom_solref['table_own'][1]):.2f})")
        if env._joint_dof_ids:
            print(f"  joint_damping : {m.dof_damping[env._joint_dof_ids[0]]:.4f}  (nom {env._nom_damping[0]:.4f})")
            print(f"  joint_friction: {m.dof_frictionloss[env._joint_dof_ids[0]]:.4f}  (nom {env._nom_frictionloss[0]:.4f})")
        print(f"  vel_ema_alpha : {env._obs_vel_alpha:.3f}  (ros_interface nom 0.200)")
        print(f"  obs_delay     : {env._obs_delay_steps} step")

        total_r = 0.0
        done = False
        while not done:
            a = env.action_space.sample()
            obs, r, terminated, truncated, _ = env.step(a)
            total_r += r
            done = terminated or truncated
        print(f"  ep_return     : {total_r:.2f}")
        print()

    env.close()
    print("Diagnostica completata.")
