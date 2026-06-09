"""
benchmark_gpu.py — Misura il costo reale del gradient step SAC vs env step.

Esegui con:
    python -m ping_pong_mujoco.tools.benchmark_gpu

Output: ms per grad step, ms per env step, ts/s teorico massimo.
"""
import time
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer
import gymnasium as gym

# ── Config uguale al preset train_sac_joints ──────────────────────────────
OBS_DIM    = 24       # joints mode
ACT_DIM    = 6
BATCH_SIZE = 512
NET_ARCH   = [400, 300]
N_WARMUP   = 200      # gradient steps di warmup (non misurati)
N_MEASURE  = 500      # gradient steps misurati
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU   : {torch.cuda.get_device_name(0)}")
torch.backends.cudnn.benchmark = True

# ── Env sintetico con le dimensioni corrette (niente MuJoCo) ─────────────
obs_space = gym.spaces.Box(-np.inf, np.inf, shape=(OBS_DIM,), dtype=np.float32)
act_space = gym.spaces.Box(-1.0, 1.0, shape=(ACT_DIM,), dtype=np.float32)

class _DummyEnv(gym.Env):
    observation_space = obs_space
    action_space      = act_space
    def reset(self, **_): return obs_space.sample(), {}
    def step(self, _):    return obs_space.sample(), 0.0, False, False, {}

# ── Modello SAC con stessa architettura del preset ────────────────────────
model = SAC(
    "MlpPolicy",
    _DummyEnv(),
    policy_kwargs=dict(net_arch=NET_ARCH),
    batch_size=BATCH_SIZE,
    device=DEVICE,
    verbose=0,
)

# Replay buffer con le dimensioni corrette
model.replay_buffer = ReplayBuffer(
    buffer_size       = 100_000,
    observation_space = obs_space,
    action_space      = act_space,
    device            = DEVICE,
    n_envs            = 1,
    handle_timeout_termination = False,
)

# Riempie il buffer con dati casuali
print("Riempimento replay buffer con dati casuali...")
for _ in range(10_000):
    obs  = obs_space.sample()
    act  = act_space.sample()
    nobs = obs_space.sample()
    model.replay_buffer.add(obs, nobs, act, np.array([0.0]), np.array([False]), [{}])

# ── Benchmark gradient step ───────────────────────────────────────────────
# Inizializza il logger e lo stato interno di SB3 (normalmente fatto da model.learn())
from stable_baselines3.common.logger import configure as sb3_configure
model.set_logger(sb3_configure(format_strings=[]))   # logger silenzioso
model._current_progress_remaining = 1.0
model._n_updates = 0
model._episode_num = 0
model.num_timesteps = 0

print(f"\nWarmup ({N_WARMUP} gradient steps)...", end=" ", flush=True)
for _ in range(N_WARMUP):
    model.train(batch_size=BATCH_SIZE, gradient_steps=1)
print("fatto")

if DEVICE == "cuda":
    torch.cuda.synchronize()

print(f"Misura ({N_MEASURE} gradient steps)...", end=" ", flush=True)
t0 = time.perf_counter()
for _ in range(N_MEASURE):
    model.train(batch_size=BATCH_SIZE, gradient_steps=1)
if DEVICE == "cuda":
    torch.cuda.synchronize()
t1 = time.perf_counter()
print("fatto")

grad_ms = (t1 - t0) / N_MEASURE * 1000
print(f"\n--- Risultati ---")
print(f"  ms per gradient step : {grad_ms:.2f} ms")
print(f"  Gradient steps/s     : {1000/grad_ms:.0f}")

# ── ts/s teorico massimo se il grad step fosse l'unico costo ─────────────
# Con gradient_steps=-1 e n_envs=8: ogni iterazione fa 8 env steps + 8 grad steps
# Se i due costi fossero uguali, ts/s_max = 8 / (8 * grad_ms/1000)
for n_envs in [1, 2, 4, 8]:
    ts_s_max = n_envs / (n_envs * grad_ms / 1000)
    print(f"  ts/s teorico (n_envs={n_envs}, solo grad) : {ts_s_max:.0f}")

print(f"\n  → Se il tuo ts/s reale è vicino a questi valori,")
print(f"    il gradient step è il collo di bottiglia confermato.")
print(f"  → Se il ts/s reale è molto più basso,")
print(f"    c'è overhead aggiuntivo (IPC, scheduling, altro).")
