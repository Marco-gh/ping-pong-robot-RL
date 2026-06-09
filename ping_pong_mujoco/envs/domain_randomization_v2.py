"""
domain_randomization_v2.py — PingPongEnv con osservazioni palla ritardate.

Modella il gap Gazebo/realtà → MuJoCo:
  - MuJoCo:  ball_pos e ball_vel istantanei e sincroni con lo step di controllo
  - Gazebo:  ball_pos da topic (ritardata), ball_vel stimata da N posizioni storiche

Due sorgenti di ritardo indipendenti per ciascun topic, modellate separatamente:

  1. Desincronizzazione control step / sorgente dati
     [U(0, *_SAMPLE_EVERY - 1) step fisici]

     MuJoCo: osservazione istantanea e sincrona con lo step di controllo (delay=0).
     Gazebo:  il PosePublisher pubblica a frequenza fissa (200 Hz), il loop di
              controllo arriva in momento casuale rispetto al frame più recente.
     Realtà:  la camera (fisica o simulata) acquisisce a fps propri, non allineati
              al loop di controllo del robot.
     In tutti i casi non-MuJoCo l'età dell'ultimo dato disponibile è U(0, T_sorgente).

  2. Ritardo di elaborazione e trasmissione
     [U(0, *_RECEIVE_DELAY_MAX) step fisici]

     MuJoCo: zero (sensore diretto).
     Gazebo:  latency variabile del bridge ros_gz_bridge (scheduling ROS, IPC).
     Realtà:  pipeline di percezione completa:
                - acquisizione immagine
                - inferenza rete neurale di computer vision (rilevamento/tracking
                  della palla) — onerosa su hardware embedded di un braccio robotico
                - trasmissione del risultato al controller via rete
              Per la racchetta il percorso è più corto, ma modelliamo lo stesso range per robustezza.

I ritardi di palla e racchetta vengono estratti indipendentemente perché usano
pipeline hardware e topic distinti.

Palla — MuJoCo: sensore istantaneo  |  Gazebo: /model/ping_pong_ball/pose  |  Realtà: pipeline CV
    delay_ball = U(0, RECEIVE_DELAY_MAX) + U(0, SAMPLE_EVERY-1)
               ∈ [0,  RECEIVE_DELAY_MAX + SAMPLE_EVERY - 1] step fisici

Racchetta — MuJoCo: sensore istantaneo  |  Gazebo: /joint_states  |  Realtà: encoder bus
    delay_arm  = U(0, ARM_RECEIVE_DELAY_MAX) + U(0, ARM_SAMPLE_EVERY-1)
               ∈ [0,  ARM_RECEIVE_DELAY_MAX + ARM_SAMPLE_EVERY - 1] step fisici

Nota: non c'è jitter sull'intervallo di campionamento della palla. Le posizioni
del topic sono prodotte a frequenza fissa dal PosePublisher (sincrono con la
fisica Gazebo). Nel passaggio a una camera reale il jitter di acquisizione andrà
modellato esplicitamente.

Stima balistico-corretta:
    La palla in volo segue pos(t) = pos₀ + v·t + ½·g·t².
    Sottraendo ½·g·t_k² da ogni campione il fit LS diventa lineare e privo di
    bias da gravità, per qualunque N e spacing uniforme obs_dt.

Parametri DR — ritardi:
    n_positions          (N) : campioni di posizione per la stima di ball_vel
    sample_every         (M) : intervallo nominale [step fisici]  obs_dt = M·sim_dt
    receive_delay_max    (D) : max ritardo ricezione ROS bridge [step fisici]

Esempio — camera 200 Hz, simulazione MuJoCo 1000 Hz:
    M = 5, D = 4   →   delay_ball ∈ [0, 8] step = [0, 8 ms]

Guadagni attuatori (randomizzazione per episodio):
    MuJoCo usa position actuator PD con kp/kd fissi in training. Su Gazebo i
    guadagni PID possono differire, su robot reale possono variare tra deployment.

    Per ogni episodio si campionano kp, kd indipendenti per braccio e polso:
        kp_arm, kd_arm     ~ U[ARM_KP_RANGE],   U[ARM_KD_RANGE]
        kp_wrist, kd_wrist ~ U[WRIST_KP_RANGE], U[WRIST_KD_RANGE]

    I range coprono baseline MuJoCo (kp_arm=500, kd=30 | kp_wrist=50, kd=8)
    e Gazebo attuale (kp_arm=800, kd=45 | kp_wrist=80, kd=4) con margine.
    I guadagni vengono scritti in model.actuator_gainprm/biasprm → le dinamiche
    di inseguimento cambiano effettivamente episodio per episodio.

Rumore di misura (posizione palla):
    In deployment la posizione della palla è stimata da una pipeline CV con
    accuratezza limitata. Si aggiunge rumore gaussiano isotropo i.i.d. a ciascuno
    degli N campioni di posizione prima della stima LS della velocità:
        ball_pos_noisy[k] = ball_pos[k] + N(0, σ²·I₃)
    In questo modo ball_vel eredita il rumore in modo coerente con il processo
    fisico (la pipeline CV differenzia posizioni rumorose).
        σ = BALL_POS_NOISE_STD  [m] — un valore per tutti e tre gli assi.

Curriculum DR (dr_factor ∈ [0, 1]):
    Tutti i range di perturbazione vengono scalati con dr_factor.
        guadagni:  U[mid - f·hw,  mid + f·hw]   (mid = nominale, hw = metà ampiezza)
        ritardi:   _sample_delay(f, max_full)    (interpolazione lineare tra uniformi)
        rumore:    σ_eff = f · σ_full
    Da impostare tramite set_dr_factor(f) durante il training per curriculum graduale.

    Il campionamento dei ritardi discreti segue un'interpolazione continua:
    a f=k/D il ritardo è U{0,...,k}; tra due valori interi la distribuzione
    interpola linearmente, introducendo il nuovo valore senza gradini.
"""

from __future__ import annotations

from collections import deque
from typing import Optional, Tuple

import mujoco
import numpy as np

from ping_pong_mujoco.envs.ping_pong_env import _quat_to_rpy
from ping_pong_mujoco.envs.ping_pong_env_v2 import PingPongEnvV2


# ── Iperparametri DR ───────────────────────────────────────────────────────────

N_POSITIONS: int = 4
# Campioni di posizione per la stima di ball_vel (regressione LS uniforme).
#
# Età della stima di ball_vel rispetto alla posizione osservata (anchor):
#   La stima LS è centrata sul punto medio della finestra di N campioni, quindi
#   ball_vel corrisponde a un istante (N-1)/2 × obs_dt più vecchio di ball_pos:
#       N=3 → vel è M     =  8 ms più vecchia della pos
#       N=4 → vel è 1.5*M = 12 ms più vecchia della pos  (+4 ms rispetto a N=3)
#
# Tradeoff rumore/ritardo (con obs_dt=8 ms, σ_pos=8 mm):
#   N=3: σ_vel = √(12/(3×8)) × σ_pos/obs_dt ≈ 0.71 m/s
#   N=4: σ_vel = √(12/(4×15)) × σ_pos/obs_dt ≈ 0.45 m/s  (-37%, +4 ms di lag)
#   N=5: σ_vel ≈ 0.32 m/s  (-29% ulteriore, +4 ms)
#   N=4 bilancia bene: lag aggiuntivo trascurabile rispetto ai 22 ms totali di delay.

SAMPLE_EVERY: int = 8
# Intervallo nominale di campionamento [step fisici di simulazione].
# = sim_freq_hz / camera_hz = 1000 / 125 ≈ 120fps  →  obs_dt = 8 ms

RECEIVE_DELAY_MAX: int = 15
# Max ritardo di elaborazione e trasmissione della palla [step fisici]. Campionato U(0, D).
# Modella: inferenza CV + latenza ROS/rete (~15 ms tipici per tracking dedicato).
# →  max delay = 15 ms a 1000 Hz.
# Delay totale palla: U(0, 15) + U(0, 7) ∈ [0, 22] ms.

# Parametri DR per il topic /joint_states (racchetta) / encoder bus (realtà).
# Encoder a 200 Hz → sample ogni 5 ms. Latenza ROS ~10 ms.
# Pipeline hardware distinta dalla camera, delay estratto indipendentemente.
ARM_SAMPLE_EVERY: int = 5
ARM_RECEIVE_DELAY_MAX: int = 10

ACTION_DELAY_MAX: int = 0
# Ritardo applicazione azione [step fisici]. Campionato U(0, D).
# Modella: tempo di inferenza della policy.
# Il joint controller non ha frequenza di campionamento fissa: riceve il comando
# non appena disponibile (nessun desync aggiuntivo oltre l'inference time).
# Disattivato (=0): il curriculum degradava bruscamente quando l'action delay
# diventava effettivo (~dr_factor 0.26); da riabilitare con frame-stacking nell'obs.

# ── Range randomizzazione guadagni attuatori ──────────────────────────────────
# ±10% attorno ai valori nominali MuJoCo (kp_arm=500, kd_arm=30, kp_wrist=50, kd_wrist=8).
ARM_KP_RANGE:   Tuple[float, float] = (450.0, 550.0)   # nominal 500 ±10%
ARM_KD_RANGE:   Tuple[float, float] = (27.0,  33.0)    # nominal 30  ±10%
WRIST_KP_RANGE: Tuple[float, float] = (45.0,  55.0)    # nominal 50  ±10%
WRIST_KD_RANGE: Tuple[float, float] = (7.2,   8.8)     # nominal 8   ±10%

# ── Range randomizzazione attrito giunti braccio ──────────────────────────────
# Fattore moltiplicativo sui valori nominali di frictionloss e damping (dof 6-11).
# frictionloss: ampio perché varia molto con usura e lubrificazione.
# damping:      range più stretto, smorzamento viscoso più stabile.
FRICTIONLOSS_SCALE_RANGE: Tuple[float, float] = (0.5, 2.0)
DAMPING_SCALE_RANGE:      Tuple[float, float] = (0.7, 1.3)

# ── Rumore posizione palla ─────────────────────────────────────────────────────
BALL_POS_NOISE_STD: float = 0.008  # [m] σ rumore gaussiano isotropo per asse (motion blur su palla veloce)


class PingPongEnvDR(PingPongEnvV2):
    """
    PingPongEnv con osservazioni ritardate, azioni ritardate e dinamiche PID randomizzate.

    Osservazioni — ritardo campionato per palla e racchetta indipendentemente:
        obs[0:3]   ←  posizione palla dal buffer step-fisico di `delay` step fa
        obs[3:6]   ←  velocità palla stimata via LS su N posizioni storiche
        obs[6:18]  ←  stato racchetta dal buffer step-fisico di `arm_delay` step fa

    Azione — ritardo campionato U(0, ACTION_DELAY_MAX):
        step(action) applica action[t - d] invece di action[t],
        dove d ~ U_int{0, ..., ACTION_DELAY_MAX} step fisici.

    Guadagni attuatori — campionati per episodio da range uniformi:
        kp_arm, kd_arm   ~ U[ARM_KP_RANGE],   U[ARM_KD_RANGE]
        kp_wrist, kd_wrist ~ U[WRIST_KP_RANGE], U[WRIST_KD_RANGE]
        Modificano direttamente model.actuator_gainprm / biasprm → le dinamiche
        di inseguimento del braccio variano episodio per episodio.

    Rumore posizione palla — aggiunto a ogni campione prima della stima LS:
        ball_pos_noisy[k] = ball_pos[k] + N(0, σ²·I₃),  σ = ball_pos_noise_std
        ball_vel stimata da posizioni rumorose → rumore coerente tra pos e vel.

    Curriculum — set_dr_factor(f) scala tutti i range da 0 (MuJoCo nominale) a 1 (DR completa).

    Override:
        _on_sim_step  — popola i buffer per-step ad ogni mj_step
        _get_obs      — applica il ritardo sull'osservazione
        step          — applica il ritardo sull'azione
        reset         — bootstrappa buffer e campiona i guadagni
    """

    def __init__(
        self,
        *args,
        n_positions:           int                    = N_POSITIONS,
        sample_every:          int                    = SAMPLE_EVERY,
        receive_delay_max:     int                    = RECEIVE_DELAY_MAX,
        arm_sample_every:      int                    = ARM_SAMPLE_EVERY,
        arm_receive_delay_max: int                    = ARM_RECEIVE_DELAY_MAX,
        action_delay_max:      int                    = ACTION_DELAY_MAX,
        arm_kp_range:              Tuple[float, float]    = ARM_KP_RANGE,
        arm_kd_range:              Tuple[float, float]    = ARM_KD_RANGE,
        wrist_kp_range:            Tuple[float, float]    = WRIST_KP_RANGE,
        wrist_kd_range:            Tuple[float, float]    = WRIST_KD_RANGE,
        randomize_gains:           bool                   = True,
        frictionloss_scale_range:  Tuple[float, float]    = FRICTIONLOSS_SCALE_RANGE,
        damping_scale_range:       Tuple[float, float]    = DAMPING_SCALE_RANGE,
        randomize_friction:        bool                   = True,
        ball_pos_noise_std:        float                  = BALL_POS_NOISE_STD,
        dr_factor:                 float                  = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self._dr_n:        int = n_positions
        self._dr_m:        int = sample_every
        self._dr_recv:     int = receive_delay_max
        self._dr_arm_m:    int = arm_sample_every
        self._dr_arm_recv: int = arm_receive_delay_max

        self._dr_obs_dt: float = float(self.model.opt.timestep) * sample_every
        self._dr_weights: np.ndarray = _ls_weights(n_positions, self._dr_obs_dt)

        # Correzione balistico: grav_corr[k] = ½·g·t_k²  (shape: N×3)
        # t_k relativo al campione più recente della finestra di stima (t_{N-1} = 0).
        g_vec = self.model.opt.gravity.copy()
        t_k = (np.arange(n_positions) - (n_positions - 1)) * self._dr_obs_dt
        self._dr_grav_corr: np.ndarray = (
            0.5 * t_k[:, None] ** 2 * g_vec[None, :]
        ).astype(np.float64)

        # Buffer per-step palla: deve coprire il lookback massimo per la stima LS.
        #   anchor_max = recv + (M - 1)  +  (N - 1) * M
        max_lookback = receive_delay_max + (sample_every - 1) + (n_positions - 1) * sample_every
        self._dr_step_buf: deque[np.ndarray] = deque(maxlen=max_lookback + 1)

        # Buffer per-step racchetta: solo pos+rpy+vel+angvel (12 valori), nessuna stima LS.
        #   anchor_max = arm_recv + (arm_M - 1)
        arm_max_lookback = arm_receive_delay_max + (arm_sample_every - 1)
        self._dr_arm_buf: deque[np.ndarray] = deque(maxlen=arm_max_lookback + 1)

        # Buffer azioni: mantiene gli ultimi D+1 comandi per il delay sull'applicazione.
        self._dr_act_delay_max: int = action_delay_max
        self._dr_act_buf: deque[np.ndarray] = deque(maxlen=action_delay_max + 1)

        # Guadagni PID — lookup indici attuatori per nome
        _aid = lambda name: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        self._arm_act_ids:   np.ndarray = np.array([_aid("act_waist"), _aid("act_shoulder"), _aid("act_elbow")])
        self._wrist_act_ids: np.ndarray = np.array([_aid("act_x_wrist"), _aid("act_y_wrist"), _aid("act_z_wrist")])

        self._arm_kp_range:   Tuple[float, float] = arm_kp_range
        self._arm_kd_range:   Tuple[float, float] = arm_kd_range
        self._wrist_kp_range: Tuple[float, float] = wrist_kp_range
        self._wrist_kd_range: Tuple[float, float] = wrist_kd_range
        self._randomize_gains: bool = randomize_gains

        # Attrito giunti braccio (dof 6-11: waist, shoulder, elbow, x/y/z_wrist)
        self._arm_dof_ids: np.ndarray = np.arange(6, 12)
        self._nom_frictionloss: np.ndarray = self.model.dof_frictionloss[self._arm_dof_ids].copy()
        self._nom_damping:      np.ndarray = self.model.dof_damping[self._arm_dof_ids].copy()
        self._frictionloss_scale_range: Tuple[float, float] = frictionloss_scale_range
        self._damping_scale_range:      Tuple[float, float] = damping_scale_range
        self._randomize_friction: bool = randomize_friction

        self._ball_pos_noise_std: float = ball_pos_noise_std
        self._dr_factor: float = float(np.clip(dr_factor, 0.0, 1.0))

    # ── Gymnasium API ──────────────────────────────────────────────────────────

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = super().reset(seed=seed, options=options)
        # Re-semina np_random da _rng ad ogni reset (un draw fisso per episodio),
        # esattamente come _rng viene usato per lo spawn della palla. Questo rende
        # i ritardi e il rumore DR riproducibili tra eval run diverse, indipendente
        # dalla lunghezza degli episodi precedenti.
        self.np_random = np.random.default_rng(int(self._rng.integers(0, 2**31)))
        self._bootstrap(obs)
        f = self._dr_factor
        def _scaled(lo: float, hi: float) -> float:
            mid = (lo + hi) * 0.5
            hw  = (hi - lo) * 0.5 * f
            return float(self.np_random.uniform(mid - hw, mid + hw))

        if self._randomize_gains:
            self._apply_actuator_gains(_scaled(*self._arm_kp_range),   _scaled(*self._arm_kd_range),   self._arm_act_ids)
            self._apply_actuator_gains(_scaled(*self._wrist_kp_range), _scaled(*self._wrist_kd_range), self._wrist_act_ids)

        if self._randomize_friction:
            # _scale_factor: midpoint=1.0 (nominale) a f=0, range [lo, hi] a f=1.
            def _scale_factor(lo: float, hi: float) -> float:
                return float(self.np_random.uniform(1.0 - (1.0 - lo) * f, 1.0 + (hi - 1.0) * f))
            fl_scale  = _scale_factor(*self._frictionloss_scale_range)
            dmp_scale = _scale_factor(*self._damping_scale_range)
            self.model.dof_frictionloss[self._arm_dof_ids] = self._nom_frictionloss * fl_scale
            self.model.dof_damping[self._arm_dof_ids]      = self._nom_damping      * dmp_scale

        return self._replace_obs(obs), info

    def step(self, action: np.ndarray):
        self._dr_act_buf.append(np.asarray(action, dtype=np.float32))
        d = _sample_delay(self.np_random, self._dr_factor, self._dr_act_delay_max)
        return super().step(self._dr_act_buf[-1 - d])

    # ── Guadagni attuatori ────────────────────────────────────────────────────

    def _apply_actuator_gains(self, kp: float, kd: float, act_ids: np.ndarray) -> None:
        """Imposta kp e kd sugli attuatori indicati modificando gainprm e biasprm.

        Per un position actuator MuJoCo: F = gainprm[0]*ctrl + biasprm[1]*qpos + biasprm[2]*qvel
                                           = kp*(ctrl - qpos) - kd*qvel
        """
        for i in act_ids:
            self.model.actuator_gainprm[i, 0] = kp
            self.model.actuator_biasprm[i, 1] = -kp
            self.model.actuator_biasprm[i, 2] = -kd

    def set_dr_factor(self, factor: float) -> None:
        """Scala tutti i range DR in [0, 1]: 0 = MuJoCo nominale, 1 = DR completa."""
        self._dr_factor = float(np.clip(factor, 0.0, 1.0))

    # ── Hook fisico ────────────────────────────────────────────────────────────

    def _on_sim_step(self, _: int) -> None:
        """Campiona ball_pos e stato racchetta ad ogni step fisico per il lookback sub-frame."""
        sd = self.data.sensordata
        self._dr_step_buf.append(
            sd[self._sl_ball_pos].copy().astype(np.float64)
        )
        racket_state = np.concatenate([
            sd[self._sl_racket_pos],
            _quat_to_rpy(sd[self._sl_racket_quat]),
            sd[self._sl_racket_vel],
            sd[self._sl_racket_angvel],
        ]).astype(np.float64)
        self._dr_arm_buf.append(racket_state)

    # ── Obs override ───────────────────────────────────────────────────────────

    def _get_obs(self) -> np.ndarray:
        return self._replace_obs(super()._get_obs())

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _bootstrap(self, obs: np.ndarray) -> None:
        """Popola i buffer al reset con traiettorie estrapolate a ritroso."""
        # Palla: estrapolazione lineare a ritroso dalla posizione e velocità correnti
        pos    = obs[0:3].astype(np.float64)
        vel    = obs[3:6].astype(np.float64)
        sim_dt = float(self.model.opt.timestep)
        n_ball = self._dr_step_buf.maxlen
        self._dr_step_buf.clear()
        for k in range(n_ball - 1, -1, -1):
            self._dr_step_buf.append(pos - k * sim_dt * vel)

        # Racchetta: al reset è ferma → riempi il buffer con lo stato corrente
        racket_state = obs[6:18].astype(np.float64)
        n_arm = self._dr_arm_buf.maxlen
        self._dr_arm_buf.clear()
        for _ in range(n_arm):
            self._dr_arm_buf.append(racket_state.copy())

        # Azione: al reset nessuna azione precedente → buffer con delta nullo
        self._dr_act_buf.clear()
        neutral = np.zeros(self.action_space.shape, dtype=np.float32)
        for _ in range(self._dr_act_buf.maxlen):
            self._dr_act_buf.append(neutral)

    def _replace_obs(self, obs: np.ndarray) -> np.ndarray:
        """
        Sostituisce obs[0:3] e obs[3:6] con posizione e velocità ritardate.

        Anchor = recv_delay + desync step fisici fa rispetto all'istante corrente.
        I delay discreti sono campionati con _sample_delay (interpolazione lineare
        tra distribuzioni uniformi successive, vedere docstring della funzione).
        """
        buf = self._dr_step_buf
        if len(buf) < buf.maxlen:
            return obs

        # ── Palla ─────────────────────────────────────────────────────────────
        f = self._dr_factor
        recv:   int = _sample_delay(self.np_random, f, self._dr_recv)
        desync: int = _sample_delay(self.np_random, f, self._dr_m - 1)
        anchor: int = recv + desync

        positions = [
            buf[-1 - (anchor + k * self._dr_m)]
            for k in range(self._dr_n - 1, -1, -1)
        ]
        pos_stack = np.stack(positions, axis=0)

        eff_noise = f * self._ball_pos_noise_std
        if eff_noise > 0.0:
            noise = self.np_random.normal(0.0, eff_noise, pos_stack.shape)
            pos_stack = pos_stack + np.clip(noise, -3.0 * eff_noise, 3.0 * eff_noise)

        pos_corrected = pos_stack - self._dr_grav_corr
        out      = obs.copy()
        out[0:3] = pos_stack[-1].astype(np.float32)
        out[3:6] = (self._dr_weights @ pos_corrected).astype(np.float32)

        # ── Racchetta ──────────────────────────────────────────────────────────
        arm_buf = self._dr_arm_buf
        if len(arm_buf) >= arm_buf.maxlen:
            arm_recv:   int = _sample_delay(self.np_random, f, self._dr_arm_recv)
            arm_desync: int = _sample_delay(self.np_random, f, self._dr_arm_m - 1)
            arm_anchor: int = arm_recv + arm_desync
            out[6:18] = arm_buf[-1 - arm_anchor].astype(np.float32)

        return out


# ── Utility ────────────────────────────────────────────────────────────────────

def _sample_delay(rng: np.random.Generator, dr_factor: float, d_max: int) -> int:
    """
    Campiona un ritardo intero in {0, ..., d_max} con distribuzione che cresce
    continuamente con dr_factor (interpolazione lineare tra uniformi successive).

    Proprietà chiave per D=d_max:
        f=0          → sempre 0
        f=k/D        → U{0,...,k}          (per k intero)
        f tra k/D e (k+1)/D → interpolazione:
            con prob α      campiona U{0,...,k+1}
            con prob (1-α)  campiona U{0,...,k}
            dove α = f*D - k  (parte frazionaria di f*D)

    Esempi per d_max=2:
        f=0.00 → P(0)=1
        f=0.25 → P(0)=3/4, P(1)=1/4
        f=0.50 → P(0)=P(1)=1/2
        f=0.75 → P(0)=P(1)=5/12, P(2)=1/6
        f=1.00 → P(0)=P(1)=P(2)=1/3
    """
    if d_max == 0:
        return 0
    k_cont = dr_factor * d_max
    n      = int(k_cont)          # floor
    alpha  = k_cont - n           # parte frazionaria
    if rng.random() < alpha:
        return int(rng.integers(0, n + 2))   # U{0,...,n+1}
    return int(rng.integers(0, n + 1))       # U{0,...,n}  (= 0 se n==0)


def _ls_weights(N: int, dt: float) -> np.ndarray:
    """
    Pesi per stima velocità via regressione lineare su N campioni uniformi.

    Restituisce w (shape N,) tale che:  v_est = w @ pos_stack  con pos_stack (N, 3).

    Derivazione: fit y = a + b·x con x_i = i·dt, centrato; b è la velocità.
        w_i = c_i / (dt · Σ c_j²)   con c_i = i - (N-1)/2

    Casi notevoli:
        N=2 → [-1,  1] / dt
        N=3 → [-1,  0,  1] / (2·dt)
        N=5 → [-2, -1,  0,  1,  2] / (10·dt)
    """
    i = np.arange(N, dtype=np.float64)
    c = i - (N - 1) / 2.0
    return (c / (dt * float(np.sum(c ** 2)))).astype(np.float64)
