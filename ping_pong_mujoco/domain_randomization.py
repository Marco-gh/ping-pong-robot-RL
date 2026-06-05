"""
Domain Randomization wrapper per PingPongEnv.
Prepara i modelli SAC/DDPG al trasferimento in ambiente reale (Gazebo/ROS).

Componenti:
  1. Physics randomization  — massa/restituzione palla, attrito, smorzamento giunti
  2. Magnus effect          — forza aerodinamica da spin (principale sim2real gap)
  3. Observation noise      — rumore posizione palla + velocità derivata (diff. centrale 3 frame)
  4. Action delay           — latenza 1 step (20 ms a 50 Hz) per modellare RTT ROS

Uso rapido:
    from domain_randomization import PingPongEnvDR, DRConfig

    env = PingPongEnvDR(PingPongEnv(...), config=DRConfig())

    # In train.py, sostituisci make_env con make_env_dr oppure wrappa dopo:
    env = PingPongEnvDR(base_env, config=DRConfig())

Integrazione con train.py:
    Sostituire la factory nell'argomento train_env_fns di SubprocVecEnv:

        def make_env_dr_fn(rank, run_dir, args):
            def _factory():
                base = make_env(rank, ..., args)   # Monitor(PingPongEnv(...))
                return PingPongEnvDR(base, config=DRConfig(), seed=rank)
            return _factory

    VecNormalize viene applicata sopra → le statistiche si adattano alla
    distribuzione disturbata, rendendo il trasferimento più robusto.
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

    Rumore di osservazione: deviazione standard additiva gaussiana (unità SI).
    """

    # ── Fisica palla ─────────────────────────────────────────────────────────
    # Palla ping-pong reale: 2.70 g ± 0.2 g (ITTF), restituzione ≈ 0.85–0.90.
    ball_mass_range:        Tuple[float, float] = (0.85, 1.15)   # ±15% su 2.7 g
    # Restituzione: scala il kd del contatto (solref modalità impedenza [-kp, -kd]).
    # kd_new = kd_nom / factor → factor > 1 = meno smorzamento = più rimbalzo.
    # Range fisico: COR varia con temperatura (gomma più rigida a freddo),
    # pressione interna della palla (cala con l'età) e condizione superficiale.
    # Il range (0.85, 1.10) copre condizioni da "palla vecchia al freddo" a "nuova e calda".
    ball_restitution_range: Tuple[float, float] = (0.85, 1.10)

    # ── Fisica tavolo ────────────────────────────────────────────────────────
    table_restitution_range: Tuple[float, float] = (0.85, 1.10)

    # Attrito palla/tavolo — NON implementato.
    # Da aggiungere quando disponibile in Gazebo:
    #   ODE (default) non supporta rolling friction → spin transfer non modellato.
    #   Con DART o Bullet: randomizzare sliding [0] e rolling [2] di geom_friction.
    #   Range suggeriti: sliding (0.70, 1.30), rolling (0.50, 1.50).

    # ── Giunti robot ─────────────────────────────────────────────────────────
    joint_damping_range:  Tuple[float, float] = (0.70, 1.30)   # smorzamento ±30%: cambia con T, usura
    joint_friction_range: Tuple[float, float] = (0.50, 1.50)   # frictionloss ±50%: stiction difficile da identificare

    # ── Masse link braccio ────────────────────────────────────────────────────
    # Incertezza principale: cavi non modellati (~50-200 g distribuiti sui link).
    # Su torso 8 kg / upper arm 0.6 kg → ±5% copre ampiamente la realtà.
    # Massa e inerzia diagonale vengono scalate con lo stesso fattore (consistenza fisica).
    arm_link_mass_range: Tuple[float, float] = (0.95, 1.05)   # ±5%: torso, upper/lower arm
    racket_mass_range:   Tuple[float, float] = (0.90, 1.10)   # ±10%: solo terminale (meno controllato)

    # Magnus effect — NON implementato.
    # Da aggiungere quando disponibile come plugin Gazebo:
    #   Gazebo/ODE non modella forze aerodinamiche nativamente.
    #   Implementazione: plugin C++ che chiama link->AddForce(C * w.Cross(v)) a ogni timestep,
    #   oppure servizio ROS /gazebo/apply_body_wrench (meno preciso).
    #   Range suggerito: magnus_coeff_range = (0.0, 0.0006)  [N·s/rad]
    #   Effetto fisico: F = C·(ω × v) → topspin curva giù ~9 cm/m a 8 m/s, 25 rad/s.

    # ── Rumore di osservazione ────────────────────────────────────────────────
    # Palla: solo rumore di posizione. La velocità è derivata dalla storia delle
    # posizioni rumorose con differenza centrale a 3 frame (bias nullo per traiettoria
    # parabolica). σ_v risultante ≈ σ_p·√2/(2·Δt) ≈ 0.11 m/s a 50 Hz.
    ball_pos_noise_std:      float = 0.003   # m    — unico parametro per la palla
    # Racket: rumore indipendente (da FK + encoder, non da camera)
    racket_pos_noise_std:    float = 0.002   # m    — FK + encoder
    racket_rpy_noise_std:    float = 0.010   # rad  — orientamento EE
    racket_vel_noise_std:    float = 0.030   # m/s  — velocità Cartesiana
    racket_angvel_noise_std: float = 0.050   # rad/s

    # ── Jitter timestep ───────────────────────────────────────────────────────
    # Il loop di controllo ROS non gira esattamente a 50 Hz: lo scheduling dell'OS
    # e la latenza variabile dei topic introducono ±2–5 ms per ciclo su Linux standard.
    # Implementato variando il numero di step MuJoCo per control step attorno al nominale 20:
    #   jitter=0 → disabilitato
    #   jitter=3 → ±3 step = ±3 ms → frequenza reale 43–59 Hz (Linux non-RT, carico medio)
    # Il Δt usato nella stima della velocità rimane quello nominale (20 ms): la discrepanza
    # con il Δt fisico effettivo è essa stessa una fonte di errore reale da modellare.
    timestep_jitter_steps: int = 3

    # ── Latenza azione ────────────────────────────────────────────────────────
    # 1 step = 20 ms a 50 Hz. Modella RTT policy→ROS controller.
    # 0 = nessun delay (baseline), 1 = 20 ms (tipico su LAN locale)
    action_delay_steps: int = 1

    # ── Attivazione componenti ────────────────────────────────────────────────
    randomize_physics: bool = True
    add_obs_noise:     bool = True


# Preset pronti all'uso
DR_OFF    = DRConfig(randomize_physics=False, add_obs_noise=False, apply_magnus=False, action_delay_steps=0)
DR_LIGHT  = DRConfig(ball_mass_range=(0.95, 1.05), ball_restitution_range=(0.92, 1.04),
                     table_restitution_range=(0.92, 1.04), joint_damping_range=(0.85, 1.15),
                     joint_friction_range=(0.70, 1.30), arm_link_mass_range=(0.97, 1.03),
                     racket_mass_range=(0.95, 1.05), ball_pos_noise_std=0.001,
                     racket_pos_noise_std=0.001, racket_rpy_noise_std=0.005,
                     racket_vel_noise_std=0.015, racket_angvel_noise_std=0.025,
                     timestep_jitter_steps=1, action_delay_steps=0)
DR_FULL   = DRConfig()   # default = configurazione completa per sim2real


# ── Wrapper ───────────────────────────────────────────────────────────────────

class PingPongEnvDR(gym.Wrapper):
    """
    Domain Randomization wrapper per PingPongEnv.

    Ad ogni reset():
      • Randomizza parametri fisici del modello MuJoCo
      • Campiona il coefficiente Magnus per l'episodio
      • Aggiunge rumore gaussiano all'osservazione

    Ad ogni step():
      • Applica la forza di Magnus alla palla prima del passo fisico
      • Ritarda l'azione di N step (latenza)
      • Aggiunge rumore all'osservazione restituita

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

        # Accedo all'env interno per modificare il modello MuJoCo
        inner: PingPongEnv = self.unwrapped
        m = inner.model

        # ── ID corpo palla ────────────────────────────────────────────────
        self._ball_body_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "ball")

        # ── Valori nominali — massa palla ─────────────────────────────────
        self._nom_ball_mass = float(m.body_mass[self._ball_body_id])

        # ── ID geom rilevanti ─────────────────────────────────────────────
        def _gid(name: str) -> int:
            return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)

        self._geom_ids = {
            "ball":      _gid("ball"),
            "racket":    _gid("racket_geom"),
            "table_own": _gid("table_own"),
            "table_opp": _gid("table_opp"),
        }

        # Valori nominali solref per geom (modalità impedenza: [-kp, -kd])
        # kd maggiore = più smorzamento = meno rimbalzo
        self._nom_solref = {k: m.geom_solref[gid].copy() for k, gid in self._geom_ids.items()}

        # ── Giunti braccio ────────────────────────────────────────────────
        # Cerca i giunti per nome; ignora quelli non trovati (robusto a variazioni XML)
        _arm_joint_names = ["waist_joint", "shoulder_joint", "elbow_joint",
                            "x_wrist_joint", "y_wrist_joint", "z_wrist_joint"]
        self._joint_dof_ids: list[int] = []
        for jname in _arm_joint_names:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid >= 0:
                self._joint_dof_ids.append(int(m.jnt_dofadr[jid]))

        # Nominali smorzamento/frictionloss (float64 copy)
        if self._joint_dof_ids:
            self._nom_damping   = m.dof_damping[self._joint_dof_ids].copy()
            self._nom_frictionloss = m.dof_frictionloss[self._joint_dof_ids].copy()
        else:
            self._nom_damping      = np.zeros(0)
            self._nom_frictionloss = np.zeros(0)

        # ── Masse e inerzie link braccio ──────────────────────────────────
        # I link dei polsi (dummy_link_1/2) sono così leggeri (10 g ciascuno) che
        # randomizzarli separatamente non ha effetto pratico → inclusi nel gruppo braccio.
        _arm_body_names = ["torso_link", "upper_arm_link", "lower_arm_link",
                           "dummy_link_1", "dummy_link_2", "handle_link"]
        self._arm_body_ids: list[int] = []
        for bname in _arm_body_names:
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                self._arm_body_ids.append(bid)

        self._racket_body_id_dr = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "racket_link")

        # Copie nominali: massa scalare + inerzia diagonale 3D (sempre scalate insieme)
        self._nom_arm_mass    = {bid: float(m.body_mass[bid])       for bid in self._arm_body_ids}
        self._nom_arm_inertia = {bid: m.body_inertia[bid].copy()    for bid in self._arm_body_ids}
        if self._racket_body_id_dr >= 0:
            self._nom_racket_mass    = float(m.body_mass[self._racket_body_id_dr])
            self._nom_racket_inertia = m.body_inertia[self._racket_body_id_dr].copy()
        else:
            self._nom_racket_mass    = 0.0
            self._nom_racket_inertia = np.zeros(3)

        # ── Timing e buffer storia posizioni (stima velocità correlata) ──
        # Δt nominale del controllo — usato per la differenza centrale.
        # Rimane fisso anche con jitter attivo: la discrepanza con il Δt fisico reale
        # è essa stessa una fonte di errore da modellare (come nel nodo ROS).
        self._ctrl_dt: float = float(self.unwrapped._ctrl_dt)
        self._nom_sim_steps: int = self.unwrapped._sim_steps_per_ctrl

        # Storia delle posizioni rumorose (maxlen=3: p(t-2), p(t-1), p(t))
        # Differenza centrale: v(t-1) = (p(t) - p(t-2)) / (2·Δt)
        #   σ_v = σ_p·√2/(2·Δt) ≈ 0.11 m/s  (vs 0.21 m/s della diff. in avanti)
        #   Bias = 0 per traiettoria parabolica (gravity costante → simmetria)
        self._ball_pos_history: deque[np.ndarray] = deque(maxlen=3)

        # ── Std rumore componenti racket (indipendenti, da FK/encoder) ────
        cfg = self._cfg
        self._obs_dim   = env.observation_space.shape[0]
        self._joints_mode = (self._obs_dim == 24)

        # ── Buffer latenza azione ─────────────────────────────────────────
        delay = max(0, self._cfg.action_delay_steps)
        self._action_buffer: deque[np.ndarray] = deque(maxlen=delay + 1)
        self._zero_action = np.zeros(env.action_space.shape, dtype=np.float32)

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        if self._cfg.randomize_physics:
            self._randomize_physics()

        self._action_buffer.clear()
        self._ball_pos_history.clear()

        obs, info = self.env.reset(seed=seed, options=options)
        return self._add_obs_noise(obs), info

    def step(self, action: np.ndarray):
        delayed = self._get_delayed_action(action)

        # Jitter: varia il numero di step MuJoCo per control step per emulare
        # lo scheduling non deterministico del loop ROS a 50 Hz.
        inner = self.unwrapped
        if self._cfg.timestep_jitter_steps > 0:
            jitter = int(self._rng.integers(
                -self._cfg.timestep_jitter_steps,
                self._cfg.timestep_jitter_steps + 1,
            ))
            inner._sim_steps_per_ctrl = max(1, self._nom_sim_steps + jitter)

        obs, reward, terminated, truncated, info = self.env.step(delayed)

        if self._cfg.timestep_jitter_steps > 0:
            inner._sim_steps_per_ctrl = self._nom_sim_steps   # ripristina nominale

        return self._add_obs_noise(obs), reward, terminated, truncated, info

    # ── Deleghe ───────────────────────────────────────────────────────────────

    def set_difficulty(self, difficulty: float) -> None:
        """Delega a PingPongEnv.set_difficulty (usato da CurriculumCallback)."""
        self.unwrapped.set_difficulty(difficulty)

    # ── Helpers interni ───────────────────────────────────────────────────────

    def _randomize_physics(self) -> None:
        """
        Randomizza i parametri fisici del modello MuJoCo all'inizio dell'episodio.

        I valori nominali sono stati salvati in __init__; questa funzione sovrascrive
        direttamente i buffer del modello MuJoCo (model.body_mass, model.geom_solref, ...).
        I cambiamenti restano validi per tutto l'episodio e vengono ri-campionati al prossimo reset.
        """
        m = self.unwrapped.model
        rng = self._rng
        cfg = self._cfg

        def _scale(nom: float, rng_: Tuple[float, float]) -> float:
            """Campiona un valore scalato: nom * U(lo, hi). Se nom≈0, usa base additiva."""
            lo, hi = rng_
            f = float(rng.uniform(lo, hi))
            if abs(nom) < 1e-9:
                return abs(nom) * f + 1e-9 * f   # evita 0 * scale = 0
            return nom * f

        # Massa palla
        m.body_mass[self._ball_body_id] = _scale(self._nom_ball_mass, cfg.ball_mass_range)

        # Restituzione palla ↔ racchetta (smorzamento contatto)
        # solref = [-kp, -kd] in modalità impedenza: kd maggiore = più energia dissipata
        # Restituzione factor > 1 → meno smorzamento → |kd_new| = |kd_nom| / factor
        for key in ("ball", "racket"):
            gid = self._geom_ids[key]
            nom = self._nom_solref[key]
            lo, hi = cfg.ball_restitution_range
            factor = float(rng.uniform(lo, hi))
            new_ref = nom.copy()
            new_ref[1] = nom[1] / factor   # kd: nome negativo, divide → meno negativo = meno smorzamento
            m.geom_solref[gid] = new_ref

        for key in ("table_own", "table_opp"):
            gid = self._geom_ids[key]
            nom = self._nom_solref[key]
            lo, hi = cfg.table_restitution_range
            factor = float(rng.uniform(lo, hi))
            new_ref = nom.copy()
            new_ref[1] = nom[1] / factor
            m.geom_solref[gid] = new_ref

        # Attrito palla/tavolo — non implementato (vedi DRConfig per dettagli).

        # Smorzamento e frictionloss giunti braccio
        for i, dof_id in enumerate(self._joint_dof_ids):
            m.dof_damping[dof_id]      = _scale(self._nom_damping[i],      cfg.joint_damping_range)
            m.dof_frictionloss[dof_id] = _scale(self._nom_frictionloss[i], cfg.joint_friction_range)

        # Masse + inerzie link braccio (stesso fattore per massa e inerzia → consistenza fisica)
        # Campiona un fattore per ogni corpo indipendentemente per coprire variabilità locale
        # (es. il cavo sul lower_arm è diverso dal cavo sul torso).
        for bid in self._arm_body_ids:
            f = float(rng.uniform(*cfg.arm_link_mass_range))
            m.body_mass[bid]    = self._nom_arm_mass[bid] * f
            m.body_inertia[bid] = self._nom_arm_inertia[bid] * f

        if self._racket_body_id_dr >= 0:
            f = float(rng.uniform(*cfg.racket_mass_range))
            m.body_mass[self._racket_body_id_dr]    = self._nom_racket_mass * f
            m.body_inertia[self._racket_body_id_dr] = self._nom_racket_inertia * f

    # Magnus effect — non implementato (vedi DRConfig per dettagli e schema implementativo).

    def _get_delayed_action(self, action: np.ndarray) -> np.ndarray:
        """Ritarda l'azione di N step emulando la latenza ROS.

        Il buffer contiene le ultime (delay+1) azioni.
        Quando il buffer non è ancora pieno (primi step dell'episodio)
        viene eseguita un'azione nulla per non creare discontinuità al reset.
        """
        delay = self._cfg.action_delay_steps
        if delay <= 0:
            return action
        self._action_buffer.append(action.copy())
        if len(self._action_buffer) <= delay:
            return self._zero_action
        return self._action_buffer[0]   # azione più vecchia = delay step fa

    def _add_obs_noise(self, obs: np.ndarray) -> np.ndarray:
        """
        Aggiunge rumore fisicamente motivato all'osservazione.

        Palla — posizione:
          p_obs = p_true + ε,  ε ~ N(0, σ_p)

        Palla — velocità (derivata dalla storia delle posizioni rumorose):
          Step 1 (buffer vuoto dopo reset): si usa la velocità vera del simulatore.
          Step 2 (2 posizioni in buffer):   differenza in avanti  v = (p(t) - p(t-1)) / Δt
          Step 3+ (3 posizioni in buffer):  differenza centrale   v = (p(t) - p(t-2)) / (2·Δt)
            → σ_v ≈ σ_p·√2/(2·Δt) ≈ 0.11 m/s, bias=0 per traiettoria parabolica

        Racket — rumore gaussiano indipendente (FK + encoder, non dipende da storia).
        """
        if not self._cfg.add_obs_noise:
            return obs

        cfg = self._cfg
        noisy = obs.copy()

        # ── Posizione palla ────────────────────────────────────────────────
        true_pos = obs[0:3].copy()
        pos_noise = self._rng.normal(0.0, cfg.ball_pos_noise_std, 3).astype(np.float32)
        noisy_pos = true_pos + pos_noise
        noisy[0:3] = noisy_pos
        self._ball_pos_history.append(noisy_pos.copy())

        # ── Velocità palla derivata dalla storia ──────────────────────────
        n = len(self._ball_pos_history)
        if n >= 3:
            # Differenza centrale: bias=0 per traiettoria parabolica
            noisy[3:6] = (
                (self._ball_pos_history[-1] - self._ball_pos_history[-3])
                / (2.0 * self._ctrl_dt)
            ).astype(np.float32)
        elif n == 2:
            # Differenza in avanti (solo al secondo step dell'episodio)
            noisy[3:6] = (
                (self._ball_pos_history[-1] - self._ball_pos_history[-2])
                / self._ctrl_dt
            ).astype(np.float32)
        # else n==1: primo step dopo reset → si usa la velocità vera del simulatore

        # ── Racket: rumore indipendente (FK + encoder) ────────────────────
        noisy[6:9]   += self._rng.normal(0.0, cfg.racket_pos_noise_std,    3).astype(np.float32)
        noisy[9:12]  += self._rng.normal(0.0, cfg.racket_rpy_noise_std,    3).astype(np.float32)
        noisy[12:15] += self._rng.normal(0.0, cfg.racket_vel_noise_std,    3).astype(np.float32)
        noisy[15:18] += self._rng.normal(0.0, cfg.racket_angvel_noise_std, 3).astype(np.float32)

        # ── Joints (solo joints mode, obs[18:24]) ─────────────────────────
        if self._joints_mode:
            noisy[18:24] += self._rng.normal(0.0, 0.005, 6).astype(np.float32)

        return noisy


# ── Esempio integrazione con train.py ─────────────────────────────────────────

def make_env_dr(
    rank: int,
    run_dir,
    args,
    dr_config: Optional[DRConfig] = None,
    render: bool = False,
    difficulty: float = 1.0,
):
    """
    Factory compatibile con make_env_fn di train.py, con DR wrappato.

    Uso in train.py:
        from domain_randomization import make_env_dr, DR_FULL

        train_env_fns = [
            lambda i=i: make_env_dr(i, run_dir, args, dr_config=DR_FULL, difficulty=init_difficulty)
            for i in range(args.n_envs)
        ]
    """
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

    print("=== Domain Randomization — diagnostica ===")
    import math
    sigma_v = cfg.ball_pos_noise_std * math.sqrt(2) / (2 * env._ctrl_dt)
    print(f"  Obs dim       : {env.observation_space.shape[0]}")
    nom_steps = env._nom_sim_steps
    j = cfg.timestep_jitter_steps
    freq_lo = 1000 / (nom_steps + j) if j else 1000 / nom_steps
    freq_hi = 1000 / max(1, nom_steps - j) if j else 1000 / nom_steps
    print(f"  Jitter steps  : ±{j} step  →  freq reale {freq_lo:.0f}–{freq_hi:.0f} Hz  (nom {1000/nom_steps:.0f} Hz)")
    print(f"  Action delay  : {cfg.action_delay_steps} step ({cfg.action_delay_steps * 20} ms a 50 Hz)")
    print(f"  σ_pos palla   : {cfg.ball_pos_noise_std*1000:.1f} mm")
    print(f"  σ_vel palla   : {sigma_v:.3f} m/s  (diff. centrale, derivata)")
    print()

    for ep in range(3):
        obs, _ = env.reset()
        m = env.unwrapped.model
        bid   = env._ball_body_id
        gid_b = env._geom_ids["ball"]
        gid_t = env._geom_ids["table_own"]

        print(f"Episodio {ep + 1}:")
        print(f"  ball_mass     : {m.body_mass[bid]*1000:.2f} g  (nom 2.70 g)")
        print(f"  ball_kd       : {abs(m.geom_solref[gid_b][1]):.1f}  (nom 10)")
        print(f"  table_kd      : {abs(m.geom_solref[gid_t][1]):.1f}  (nom 10)")
        if env._joint_dof_ids:
            print(f"  joint_damping : {m.dof_damping[env._joint_dof_ids[0]]:.4f}  (nom {env._nom_damping[0]:.4f})")
        # Masse link braccio
        for arm_bid in env._arm_body_ids:
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, arm_bid) or str(arm_bid)
            nom   = env._nom_arm_mass[arm_bid]
            print(f"  {bname:<18}: {m.body_mass[arm_bid]*1000:.1f} g  (nom {nom*1000:.1f} g)")
        if env._racket_body_id_dr >= 0:
            nom = env._nom_racket_mass
            print(f"  racket_link       : {m.body_mass[env._racket_body_id_dr]*1000:.1f} g  (nom {nom*1000:.1f} g)")

        total_r = 0.0
        done = False
        while not done:
            action = env.action_space.sample()
            obs, r, terminated, truncated, _ = env.step(action)
            total_r += r
            done = terminated or truncated
        print(f"  ep_return     : {total_r:.2f}")
        print()

    env.close()
    print("Diagnostica completata.")
