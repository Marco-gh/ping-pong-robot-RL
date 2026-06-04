"""
train.py — DDPG training entry point for PingPongEnv.

Usage:
    python training/train.py --preset joints_fast
    python training/train.py --preset joints_fast --model models_mujoco/joints2
    python training/train.py --preset visual_eval
"""

from __future__ import annotations

import argparse
import atexit
import json
import sys
from collections import deque
from stable_baselines3.common.logger import configure as sb3_configure
from datetime import datetime
from pathlib import Path
from typing import Callable, Any

from tqdm import tqdm

from fps_callback import RollingFPSCallback

# Allow imports from project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from stable_baselines3 import DDPG, SAC
from stable_baselines3.common.callbacks import (
    BaseCallback,
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from ping_pong_env import PingPongEnv
from two_player_env import TwoPlayerPingPongEnv


# ── Paths ─────────────────────────────────────────────────────────────────
LOG_DIR   = PROJECT_ROOT / "logs_mujoco"
MODEL_DIR = PROJECT_ROOT / "models_mujoco"
LOG_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# ── Hyperparameters ───────────────────────────────────────────────────────
# tensorboard_log is NOT set here — it's assigned per-run in train()
DDPG_KWARGS = dict(
    learning_rate   = 1e-3,
    buffer_size     = 1_000_000,
    learning_starts = 10_000,
    batch_size      = 256,
    tau             = 0.005,
    gamma           = 0.99,
    train_freq      = (1, "episode"),
    gradient_steps  = -1,
    policy_kwargs   = dict(
        net_arch = [400, 300],
    ),
    # Evita la copia duplicata di next_observations (~900 MB con n_envs=12, buffer=1M).
    # Incompatibile con handle_timeout_termination=True: gli episodi troncati a max_steps
    # vengono trattati come terminati (Q-value non bootstrappato al confine), effetto
    # trascurabile perché qui la maggior parte degli episodi termina naturalmente.
    replay_buffer_kwargs = dict(
        optimize_memory_usage      = True,
        handle_timeout_termination = False,
    ),
    verbose = 1,
)


SAC_KWARGS = dict(
    learning_rate   = 3e-4,
    buffer_size     = 1_000_000,
    learning_starts = 10_000,
    batch_size      = 256,
    tau             = 0.005,
    gamma           = 0.99,
    train_freq      = (1, "step"),
    gradient_steps  = 1,
    ent_coef        = "auto",
    policy_kwargs   = dict(
        net_arch = [400, 300],
    ),
    # SAC gestisce optimize_memory_usage internamente (non supportato via replay_buffer_kwargs).
    replay_buffer_kwargs = dict(
        handle_timeout_termination = False,
    ),
    verbose = 1,
)


PRESET_CONFIGS: dict[str, dict[str, object]] = {
    "cartesian_fast": {
        "timesteps": 50_000_000,
        "device": "cuda",
        "n_envs": 20,            # post-fix torch (run_train.py): worker commit ~200 MB; 36 proc totali ok
        "n_eval_envs": 2,        # 4 eval env
        "vec_env": "subproc",
        "batch_size": 512,       # RTX 3060 Ti 8 GB: 256 era troppo piccolo (GPU al 20%)
        "buffer_size": 500_000,  # 500k: ~625 MB con opt_mem (vs ~2.1 GB a 1M senza)
        "learning_starts": 10_000,
        "learning_rate": 1e-4,
        "end_learning_rate": 1e-4,
        "lr_schedule": False,
        "train_freq": 1,
        "train_unit": "step",
        "gradient_steps": -1,    # UTD 1:1: DDPG instabile ad alto UTD
        "normalize": True,
        "max_episode_steps": 500,
        "control_freq_hz": 50,
        "sim_freq_hz": 1000,
        "checkpoint_freq": 50_000,
        "eval_freq": 50_000,
        "eval_episodes": 100,
        "realtime_factor": 0.0,
        "action_mode": "cartesian",
        "model": None,
        "resume": True,
    },
    "joints_fast": {
        "timesteps": 32_000_000,
        "device": "cuda",
        "n_envs": 12,            # i7-12700F: 12 bilancia CPU/RAM (come cartesian_fast)
        "n_eval_envs": 2,        # 2 eval env paralleli: eval 2× più veloce (+~400 MB RAM)
        "vec_env": "subproc",
        "batch_size": 512,       # RTX 3060 Ti 8 GB: batch più grande per GPU util
        "buffer_size": 500_000,  # 500k: ~625 MB con opt_mem (vs ~2.1 GB a 1M senza)
        "learning_starts": 10_000,
        "learning_rate": 1e-4,
        "end_learning_rate": 1e-4,
        "lr_schedule": False,
        "train_freq": 1,
        "train_unit": "step",
        "gradient_steps": -1,    # UTD 1:1: DDPG instabile ad alto UTD
        "normalize": True,
        "max_episode_steps": 500,
        "control_freq_hz": 50,
        "sim_freq_hz": 1000,
        "checkpoint_freq": 50_000,
        "eval_freq": 50_000,
        "eval_episodes": 100,
        "realtime_factor": 0.0,
        "action_mode": "joints",
        "model": None,
        "resume": False,
    },
    "cartesian_curriculum": {
        "timesteps": 8_000_000,
        "device": "cuda",
        "n_envs": 20,
        "n_eval_envs": 2,
        "vec_env": "subproc",
        "batch_size": 512,
        "buffer_size": 500_000,
        "learning_starts": 10_000,
        "learning_rate": 5e-5,        # LR basso: fine-tuning su modello esistente
        "end_learning_rate": 5e-5,
        "lr_schedule": False,
        "train_freq": 1,
        "train_unit": "step",
        "gradient_steps": -1,
        "normalize": True,
        "max_episode_steps": 500,
        "control_freq_hz": 50,
        "sim_freq_hz": 1000,
        "checkpoint_freq": 50_000,
        "eval_freq": 50_000,
        "eval_episodes": 100,
        "realtime_factor": 0.0,
        "action_mode": "cartesian",
        "model": None,
        "resume": False,
        "curriculum": True,
        "curriculum_start_difficulty": 0,  # parte già semi-difficile (modello non è a zero)
        "curriculum_end_fraction": 0.7,     # difficoltà=1.0 al 70% della sessione
    },
    "cartesian_sac": {
        "timesteps": 2_500_000,
        "device": "cuda",
        "n_envs": 8,
        "n_eval_envs": 4,
        "vec_env": "subproc",
        "batch_size": 512,
        "buffer_size": 500_000,
        "learning_starts": 10_000,
        "learning_rate": 3e-4,
        "end_learning_rate": 3e-4,
        "lr_schedule": False,
        "train_freq": 1,
        "train_unit": "step",
        "gradient_steps": -1,
        "normalize": True,
        "max_episode_steps": 500,
        "control_freq_hz": 50,
        "sim_freq_hz": 1000,
        "checkpoint_freq": 50_000,
        "eval_freq": 50_000,
        "eval_episodes": 100,
        "realtime_factor": 0.0,
        "action_mode": "cartesian",
        "algo": "sac",
        "model": None,
        "resume": True,
        "curriculum": True,
        "curriculum_start_difficulty": 1.0,
        "curriculum_end_difficulty": 1.0,
        "curriculum_end_fraction": 0.00,
    },
    "visual_eval_two_player": {
        "eval":            True,
        "two_player":      True,
        "realtime_factor": 1.0,
        "eval_episodes":   10,
        "model":           "models_mujoco/sac_cartesian5/best_model.zip",
        "opponent_model":  None,   # None → stesso modello dell'agente (self-play)
        "action_mode":     "cartesian",
        "algo":            "sac",
    },
    "visual_eval": {
        "eval": True,
        "realtime_factor": 1.0,
        "eval_episodes": 20,
        #"model": "models_mujoco\cartesian6\latest_model.zip",
        "model": "models_mujoco/cartesian6/latest_model.zip",
        "action_mode": "cartesian",
    },
    "visual_eval_sac": {
        "eval": True,
        "realtime_factor": 0.50,
        "eval_episodes": 20,
        # "model": "models_mujoco\sac_cartesian5\best_model.zip",
        "model": "models_mujoco/sac_cartesian5/best_model.zip",
        "action_mode": "cartesian",
        "algo": "sac",
    },
    "debug": {
        "timesteps": 10_000,
        "device": "cuda",
        "n_envs": 2,
        "vec_env": "subproc",
        "batch_size": 256,
        "learning_starts": 500,
        "train_freq": 1,
        "train_unit": "step",
        "gradient_steps": 1,
        "max_episode_steps": 500,
        "control_freq_hz": 50,
        "sim_freq_hz": 1000,
        "checkpoint_freq": 10_000,
        "eval_freq": 5_000,
        "realtime_factor": 0.25,
        "action_mode": "cartesian",
    },
}


# ── Callbacks personalizzati ───────────────────────────────────────────────

class LatestModelCallback(BaseCallback):
    """
    Saves latest_model.zip, latest_replay_buffer.pkl, and vecnormalize.pkl
    at every checkpoint interval so the files are always up-to-date after a crash.
    """

    def __init__(self, run_dir: Path, save_freq: int, normalize: bool = False,
                 train_env=None, verbose: int = 1):
        super().__init__(verbose)
        self._run_dir   = run_dir
        self._save_freq = save_freq
        self._normalize = normalize
        self._train_env = train_env

    def _on_step(self) -> bool:
        if self.n_calls % self._save_freq == 0:
            self.model.save(str(self._run_dir / "latest_model"))
            self.model.save_replay_buffer(str(self._run_dir / "latest_replay_buffer"))
            if self._normalize and self._train_env is not None:
                self._train_env.save(str(self._run_dir / "vecnormalize.pkl"))
            if self.verbose >= 1:
                print(f"  → latest_model aggiornato ({self.num_timesteps:,} steps)")
        return True


class EvalCallbackWithBuffer(EvalCallback):
    """
    EvalCallback esteso: salva best_replay_buffer.pkl ogni volta che
    best_model.zip viene aggiornato, in modo che i due file rimangano
    sempre sincronizzati.
    """

    def _on_step(self) -> bool:
        prev_best = self.best_mean_reward
        result = super()._on_step()
        # Se best_mean_reward è migliorato, EvalCallback ha appena scritto best_model.zip
        if self.best_mean_reward > prev_best and self.best_model_save_path is not None:
            buf_path = str(Path(self.best_model_save_path) / "best_replay_buffer")
            self.model.save_replay_buffer(buf_path)
            # Persiste il punteggio best in modo che alla ripresa non venga subito sovrascritto
            score_path = Path(self.best_model_save_path) / "best_eval_score.json"
            score_path.write_text(json.dumps({"best_mean_reward": float(self.best_mean_reward)}))
            if self.verbose >= 1:
                print(f"  → Replay buffer best salvato: {buf_path}.pkl")
        return result


# ── Progress bar ───────────────────────────────────────────────────────────

class TqdmProgressCallback(BaseCallback):
    """
    Barra di avanzamento tqdm per il training DDPG.

    Mostra timestep correnti / totali del preset, FPS istantaneo e
    mean episode reward. Funziona sia con fresh start che con resume:
    SB3 imposta model._total_timesteps = target globale (preset) e
    model.num_timesteps = offset al checkpoint, quindi la barra parte
    da dove si era fermata e arriva al target del preset.

    Gestisce anche Ctrl+C: atexit chiude la barra anche se _on_training_end
    non viene chiamato (SB3 non lo chiama in caso di eccezione non catturata).
    """

    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
        self._pbar: tqdm | None = None
        self._prev_ts: int = 0

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def _on_training_start(self) -> None:
        # _total_timesteps = checkpoint_ts + args.timesteps  (impostato da SB3 in _setup_learn)
        # La barra mostra sempre 0 → args.timesteps indipendentemente dal resume,
        # così si vede quanti step sono stati fatti IN QUESTA SESSIONE di training.
        self._initial_ts  = self.model.num_timesteps     # offset (0 fresh, checkpoint se resume)
        session_total     = self.model._total_timesteps - self._initial_ts  # = args.timesteps

        self._pbar = tqdm(
            total         = session_total,
            initial       = 0,              # sempre parte da 0 per la sessione corrente
            desc          = "Training",
            unit          = " step",
            unit_scale    = True,
            unit_divisor  = 1_000,
            dynamic_ncols = True,
            colour        = "cyan",
            smoothing     = 0.05,   # EMA leggero: stima del tempo rimanente meno nervosa
        )
        self._prev_ts = self._initial_ts
        atexit.register(self._cleanup)   # chiude la barra anche su Ctrl+C

    def _on_step(self) -> bool:
        current = self.model.num_timesteps
        delta   = current - self._prev_ts
        if delta <= 0:
            return True

        self._prev_ts = current

        postfix: dict[str, str] = {}
        if self.model.ep_info_buffer:
            ep_rew = float(np.mean([ep["r"] for ep in self.model.ep_info_buffer]))
            postfix["rew"] = f"{ep_rew:.0f}"

        self._pbar.set_postfix(postfix, refresh=False)
        self._pbar.update(delta)
        return True

    def _on_training_end(self) -> None:
        self._cleanup()

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _cleanup(self) -> None:
        if self._pbar is not None:
            self._pbar.refresh()
            self._pbar.close()
            self._pbar = None


# ── Curriculum ────────────────────────────────────────────────────────────

class CurriculumCallback(BaseCallback):
    """
    Aumenta linearmente la difficoltà dell'ambiente da start_difficulty a 1.0
    nell'arco della sessione di training corrente.

    - Prima del warmup (fraction < warmup=0.05): difficoltà fissa a start_difficulty
    - Tra warmup e end_fraction: rampa lineare → 1.0
    - Dopo end_fraction: difficoltà fissa a 1.0
    - Eval env: sempre a difficoltà 1.0 (non viene toccato)
    """

    def __init__(
        self,
        session_timesteps: int,
        start_difficulty: float = 0.3,
        end_difficulty: float = 1.0,
        warmup_fraction: float = 0.05,
        end_fraction: float = 0.70,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self._session_ts        = session_timesteps
        self._start_difficulty  = start_difficulty
        self._end_difficulty    = end_difficulty
        self._warmup            = warmup_fraction
        self._end               = end_fraction
        self._current_difficulty = -1.0   # forza aggiornamento al primo step
        self._start_ts           = 0

    def _on_training_start(self) -> None:
        self._start_ts = self.num_timesteps
        self._apply(self._start_difficulty)

    def _on_step(self) -> bool:
        progress = (self.num_timesteps - self._start_ts) / max(1, self._session_ts)
        if progress < self._warmup:
            d = self._start_difficulty
        elif progress >= self._end:
            d = self._end_difficulty
        else:
            t = (progress - self._warmup) / (self._end - self._warmup)
            d = self._start_difficulty + t * (self._end_difficulty - self._start_difficulty)

        if abs(d - self._current_difficulty) >= 0.01:
            self._apply(d)
        self.logger.record("curriculum/difficulty", self._current_difficulty)
        return True

    def _apply(self, difficulty: float) -> None:
        self._current_difficulty = difficulty
        self.training_env.env_method("set_difficulty", difficulty)
        if self.verbose >= 1:
            print(f"[Curriculum] difficulty → {difficulty:.2f}  ({self.num_timesteps:,} steps)")


# ── Opponent wrapper ──────────────────────────────────────────────────────

class _NormalizedOpponent:
    """
    Wraps an SB3 policy + VecNormalize stats for use as frozen opponent in TwoPlayerPingPongEnv.
    The raw obs_b from the env is normalized with the same stats used during training.
    """
    def __init__(self, model, vec_normalize=None):
        self._model = model
        self._vn    = vec_normalize

    def predict(self, obs: np.ndarray, deterministic: bool = True):
        if self._vn is not None:
            obs = self._vn.normalize_obs(obs)
        return self._model.predict(obs, deterministic=deterministic)


# ── Run naming ─────────────────────────────────────────────────────────────

def _run_prefix(action_mode: str, algo: str = "ddpg") -> str:
    mode = "joints" if action_mode == "joints" else "cartesian"
    # DDPG mantiene il prefisso storico (cartesian1, joints1) per backward compat.
    return mode if algo == "ddpg" else f"{algo}_{mode}"


def _next_run_name(base: Path, action_mode: str, algo: str = "ddpg") -> str:
    """Return the next available name: joints1, joints2, cartesian1, sac_cartesian1, ..."""
    prefix = _run_prefix(action_mode, algo)
    nums = []
    if base.exists():
        for d in base.iterdir():
            if d.is_dir() and d.name.startswith(prefix):
                suffix = d.name[len(prefix):]
                if suffix.isdigit():
                    nums.append(int(suffix))
    return f"{prefix}{max(nums, default=0) + 1}"


def _latest_run_dir(base: Path, action_mode: str, algo: str = "ddpg") -> Path | None:
    """Return the most recently modified run dir for the given action mode and algo."""
    prefix = _run_prefix(action_mode, algo)
    dirs = [
        d for d in base.iterdir()
        if d.is_dir() and d.name.startswith(prefix) and d.name[len(prefix):].isdigit()
    ] if base.exists() else []
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def _append_params(run_dir: Path, args: argparse.Namespace, resumed: bool) -> None:
    """Append a training session entry to params.json inside the run dir."""
    params_path = run_dir / "params.json"
    sessions: list = []
    if params_path.exists():
        try:
            with open(params_path) as f:
                sessions = json.load(f)
        except (json.JSONDecodeError, OSError):
            sessions = []
    entry = vars(args).copy()
    entry["training_start"] = datetime.now().isoformat()
    entry["resumed"] = resumed
    sessions.append(entry)
    with open(params_path, "w") as f:
        json.dump(sessions, f, indent=2, default=str)


# ── Preset / CLI helpers ───────────────────────────────────────────────────

def apply_preset_overrides(
    args: argparse.Namespace,
    provided_flags: set[str],
) -> None:
    """Apply selected preset and keep explicit CLI flags as highest priority."""
    if not args.preset:
        return

    preset_values = PRESET_CONFIGS[args.preset]
    for key, value in preset_values.items():
        flag_name = f"--{key.replace('_', '-')}"
        if flag_name not in provided_flags:
            setattr(args, key, value)

    if args.n_envs > 1 and args.train_unit == "episode":
        raise ValueError("train_unit='episode' richiede n_envs=1. Usa train_unit='step' con n_envs>1.")


def make_env(seed: int = 0, render: bool = False, realtime_factor: float = 0.0,
             log_dir: Path = MODEL_DIR, action_mode: str = "cartesian",
             max_episode_steps: int = 500,
             control_freq_hz: int = 50,
             sim_freq_hz: int = 1000,
             difficulty: float = 1.0) -> PingPongEnv:
    env = PingPongEnv(
        max_episode_steps = max_episode_steps,
        control_freq_hz   = control_freq_hz,
        sim_freq_hz       = sim_freq_hz,
        render_mode       = "human" if render else None,
        seed              = seed,
        realtime_factor   = realtime_factor,
        action_mode       = action_mode,
        difficulty        = difficulty,
    )
    log_dir.mkdir(parents=True, exist_ok=True)
    return Monitor(env, str(log_dir / f"monitor_{seed}"))


def make_env_fn(
    rank: int,
    run_dir: Path,
    args: argparse.Namespace,
    *,
    render: bool = False,
    difficulty: float = 1.0,
) -> Callable[[], PingPongEnv]:
    def _factory() -> PingPongEnv:
        return make_env(
            seed=rank,
            render=render,
            realtime_factor=args.realtime_factor,
            log_dir=run_dir / "monitors",
            action_mode=args.action_mode,
            max_episode_steps=args.max_episode_steps,
            control_freq_hz=args.control_freq_hz,
            sim_freq_hz=args.sim_freq_hz,
            difficulty=difficulty,
        )
    return _factory


def custom_lr_schedule(start_lr: float, end_lr: float, end_fraction: float = 0.5) -> Callable[[float], float]:
    """
    Decadimento lineare da start_lr a end_lr nella prima metà dell'addestramento,
    poi rimane costante su end_lr per impedire il congelamento della rete off-policy.
    """
    def func(progress_remaining: float) -> float:
        progress_made = 1.0 - progress_remaining
        if progress_made >= end_fraction:
            return end_lr
        else:
            ratio = progress_made / end_fraction
            return start_lr - ratio * (start_lr - end_lr)
    return func


# ── Training ───────────────────────────────────────────────────────────────

def train(args: argparse.Namespace) -> None:
    # ── PyTorch performance settings ──────────────────────────────────────
    # cuDNN autotuner: sceglie il kernel più veloce per ogni layer size (one-time cost).
    torch.backends.cudnn.benchmark = True
    # Limita i thread interni di PyTorch: con SubprocVecEnv i MuJoCo workers
    # girano su CPU separati; PyTorch al default userebbe tutti i logical core
    # togliendo cicli ai worker. 4 thread sono abbondanti per MlpPolicy.
    torch.set_num_threads(4)

    # ── Determine run directory ────────────────────────────────────────────
    resume_dir = None
    vec_normalize_path = None

    if args.resume:
        if args.model:
            resume_dir = Path(args.model).resolve()
            if resume_dir.is_file():
                resume_dir = resume_dir.parent
            if resume_dir.name == "checkpoints":
                resume_dir = resume_dir.parent
        else:
            resume_dir = _latest_run_dir(MODEL_DIR, args.action_mode, args.algo)

        if resume_dir:
            vec_normalize_path = resume_dir / "vecnormalize.pkl"

    if args.resume and resume_dir:
        run_name = resume_dir.name
        run_dir  = resume_dir
    else:
        run_name = _next_run_name(MODEL_DIR, args.action_mode, args.algo)
        run_dir  = MODEL_DIR / run_name

    run_dir.mkdir(parents=True, exist_ok=True)
    _append_params(run_dir, args, resumed=bool(args.resume and resume_dir))

    print("=" * 60)
    print(f"  Ping Pong Robot — {args.algo.upper()} Training")
    print(f"  Run name    : {run_name}")
    print(f"  Action mode : {args.action_mode}")
    print(f"  Device      : {args.device}")
    print(f"  Vec env     : {args.vec_env} ({args.n_envs} train envs, {args.n_eval_envs} eval envs)")
    print(f"  Timesteps   : {args.timesteps:,}")
    if args.resume:
        if resume_dir:
            print(f"  Resumed from: {resume_dir}")
        else:
            print("  Resumed from: not found, starting fresh.")
    print(f"  Run dir     : {run_dir}")
    print(f"  CUDA avail  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA device : {torch.cuda.get_device_name(torch.cuda.current_device())}")
    print("=" * 60)

    # ── Environments ──────────────────────────────────────────────────────
    init_difficulty = args.curriculum_start_difficulty if args.curriculum else 1.0
    train_env_fns = [make_env_fn(i, run_dir, args, difficulty=init_difficulty) for i in range(args.n_envs)]
    VecEnvCls = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    train_env = VecEnvCls(train_env_fns) if args.n_envs > 1 else DummyVecEnv(train_env_fns)

    # Eval env: seed fisso (42, 43, …) per riproducibilità tra evaluation.
    # Con n_eval_envs > 1 gli episodi girano in parallelo → eval più veloce.
    # render solo sul primo env per non aprire finestre multiple.
    eval_env_fns = [
        make_env_fn(42 + i, run_dir, args, render=(args.render_eval and i == 0))
        for i in range(args.n_eval_envs)
    ]
    eval_env = VecEnvCls(eval_env_fns) if args.n_eval_envs > 1 else DummyVecEnv(eval_env_fns)

    if args.normalize:
        if args.resume and vec_normalize_path and vec_normalize_path.exists():
            train_env = VecNormalize.load(str(vec_normalize_path), train_env)
            train_env.training = True
            train_env.norm_reward = True
            eval_env  = VecNormalize.load(str(vec_normalize_path), eval_env)
            eval_env.training = False
            eval_env.norm_reward = False
            print(f"Loaded VecNormalize statistics from {vec_normalize_path}")
        else:
            train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
            eval_env  = VecNormalize(eval_env,  norm_obs=True, norm_reward=False,
                                     training=False, clip_obs=10.0)

    # ── Action noise (solo DDPG; SAC esplora via entropia) ────────────────
    if args.algo == "ddpg":
        n_actions = train_env.action_space.shape[0]
        action_noise = NormalActionNoise(
            mean  = np.zeros(n_actions),
            sigma = 0.15 * np.ones(n_actions),
        )
    else:
        action_noise = None

    lr_value = custom_lr_schedule(args.learning_rate, args.end_learning_rate) if args.lr_schedule else args.learning_rate

    base_kwargs = dict(SAC_KWARGS if args.algo == "sac" else DDPG_KWARGS)
    algo_kwargs = {**base_kwargs,
        "batch_size":      args.batch_size,
        "buffer_size":     args.buffer_size,
        "learning_starts": args.learning_starts,
        "learning_rate":   lr_value,
        "train_freq":      (args.train_freq, args.train_unit),
        "gradient_steps":  args.gradient_steps,
    }

    # ── Model ─────────────────────────────────────────────────────────────
    if args.resume and resume_dir:
        if args.model and Path(args.model).is_file() and args.model.endswith(".zip"):
            target_model = Path(args.model)
        else:
            target_model = (
                resume_dir / "latest_model.zip"
                if (resume_dir / "latest_model.zip").exists()
                else resume_dir / "best_model.zip"
            )

        if target_model.exists():
            print(f"Resuming from {target_model}")
            AlgoCls = SAC if args.algo == "sac" else DDPG
            load_kwargs = dict(env=train_env, learning_rate=lr_value, device=args.device)
            if action_noise is not None:
                load_kwargs["action_noise"] = action_noise
            model = AlgoCls.load(str(target_model.with_suffix("")), **load_kwargs)
            # Cerca il buffer sincronizzato con il modello caricato,
            # poi prova l'altro file fisso, infine fallback ai vecchi .pkl numerati.
            _rb_candidates = []
            if target_model.stem == "latest_model":
                _rb_candidates = ["latest_replay_buffer.pkl", "best_replay_buffer.pkl"]
            elif target_model.stem == "best_model":
                _rb_candidates = ["best_replay_buffer.pkl", "latest_replay_buffer.pkl"]
            else:
                # checkpoint numerico: usa latest se disponibile
                _rb_candidates = ["latest_replay_buffer.pkl", "best_replay_buffer.pkl"]

            rb_path = next(
                (resume_dir / name for name in _rb_candidates
                 if (resume_dir / name).exists()),
                None,
            )
            # Fallback legacy: checkpoints/*_replay_buffer.pkl
            if rb_path is None:
                _legacy = sorted((resume_dir / "checkpoints").glob("*_replay_buffer.pkl"))
                if _legacy:
                    rb_path = _legacy[-1]

            if rb_path is not None:
                model.load_replay_buffer(str(rb_path))
                buf_n_envs   = model.replay_buffer.n_envs
                buf_opt_mem  = getattr(model.replay_buffer, "optimize_memory_usage", False)
                cur_opt_mem  = base_kwargs.get("replay_buffer_kwargs", {}).get("optimize_memory_usage", False)
                _mismatch = []
                if buf_n_envs != args.n_envs:
                    _mismatch.append(f"n_envs {buf_n_envs}→{args.n_envs}")
                if buf_opt_mem != cur_opt_mem:
                    _mismatch.append(f"optimize_memory_usage {buf_opt_mem}→{cur_opt_mem}")
                if _mismatch:
                    print(f"⚠  Buffer incompatibile ({', '.join(_mismatch)}): scartato, si riparte vuoto.")
                    rb_kwargs = dict(getattr(model, "replay_buffer_kwargs", None) or {})
                    rb_kwargs["n_envs"] = args.n_envs
                    model.replay_buffer = type(model.replay_buffer)(
                        model.buffer_size,
                        model.observation_space,
                        model.action_space,
                        device = model.device,
                        **rb_kwargs,
                    )
                else:
                    print(f"Replay buffer caricato: {rb_path.name} ({model.replay_buffer.size()} transizioni)")
            else:
                print("Nessun replay buffer trovato — si riparte con buffer vuoto.")
        else:
            args.resume = False
            print(f"Nessun modello trovato in {target_model}. Inizio da zero.")

    if not args.resume or not resume_dir:
        AlgoCls = SAC if args.algo == "sac" else DDPG
        create_kwargs = dict(policy="MlpPolicy", env=train_env, device=args.device, **algo_kwargs)
        if action_noise is not None:
            create_kwargs["action_noise"] = action_noise
        model = AlgoCls(**create_kwargs)

    print(f"Model running on device: {model.device}")

    # Fixed TensorBoard directory — all sessions append to the same folder so
    # the timeseries is continuous across resumes.
    tb_dir = run_dir / "tb"
    tb_dir.mkdir(exist_ok=True)
    model.set_logger(sb3_configure(str(tb_dir), ["stdout", "tensorboard"]))
    model.tensorboard_log = None  # prevent _setup_learn from overriding with a new auto-incremented subdir
    model.ep_info_buffer = deque(maxlen=1000)  # wider rolling window for ep_rew_mean (default is 100)

    # ── Callbacks ─────────────────────────────────────────────────────────
    ckpt_freq = max(1, args.checkpoint_freq // args.n_envs)
    ev_freq   = max(1, args.eval_freq       // args.n_envs)

    checkpoint_cb = CheckpointCallback(
        save_freq          = ckpt_freq,
        save_path          = str(run_dir / "checkpoints"),
        name_prefix        = "ddpg_ping_pong",
        save_replay_buffer = False,   # i .pkl per-checkpoint pesano ~220 MB l'uno
        save_vecnormalize  = args.normalize,
    )

    eval_cb = EvalCallbackWithBuffer(
        eval_env             = eval_env,
        best_model_save_path = str(run_dir),
        log_path             = str(run_dir / "eval"),
        eval_freq            = ev_freq,
        n_eval_episodes      = args.eval_episodes,
        deterministic        = True,
        render               = args.render_eval,
        verbose              = 1,
    )
    # Alla ripresa, ripristina il best_mean_reward della sessione precedente
    # così best_model.zip non viene sovrascritto finché non si supera davvero il best storico.
    _score_path = run_dir / "best_eval_score.json"
    if args.resume and _score_path.exists():
        _prev_best = json.loads(_score_path.read_text()).get("best_mean_reward", float("-inf"))
        eval_cb.best_mean_reward = _prev_best
        print(f"Eval callback: best_mean_reward ripristinato a {_prev_best:.2f}")

    latest_cb = LatestModelCallback(
        run_dir    = run_dir,
        save_freq  = ckpt_freq,
        normalize  = args.normalize,
        train_env  = train_env if args.normalize else None,
        verbose    = 1,
    )
    # Callback stack (ordine irrilevante):
    #   CheckpointCallback     — numbered .zip checkpoints in /checkpoints/
    #   EvalCallbackWithBuffer — periodic evaluation + best_model.zip + best_replay_buffer.pkl
    #   LatestModelCallback    — latest_model.zip + latest_replay_buffer.pkl ad ogni checkpoint
    #   RollingFPSCallback     — throughput env-steps/sec su finestra 60 s → TensorBoard
    #   TqdmProgressCallback   — barra tqdm con ETA e ep reward
    #   CurriculumCallback     — (opzionale) rampa lineare difficulty 0→1
    cb_list = [checkpoint_cb, eval_cb, latest_cb, RollingFPSCallback(window_seconds=60.0), TqdmProgressCallback()]
    if args.curriculum:
        cb_list.append(CurriculumCallback(
            session_timesteps      = args.timesteps,
            start_difficulty       = args.curriculum_start_difficulty,
            end_difficulty         = args.curriculum_end_difficulty,
            end_fraction           = args.curriculum_end_fraction,
            verbose                = 1,
        ))
    callbacks = CallbackList(cb_list)

    # ── Training ──────────────────────────────────────────────────────────
    try:
        model.learn(
            total_timesteps     = args.timesteps,
            callback            = callbacks,
            log_interval        = 100,
            reset_num_timesteps = not args.resume,
        )
    except KeyboardInterrupt:
        print("\n[!] Training interrotto dall'utente. Salvataggio di sicurezza in corso...")
    finally:
        if args.normalize:
            train_env.save(str(run_dir / "vecnormalize.pkl"))
            print(f"Salvato VecNormalize in {run_dir / 'vecnormalize.pkl'}")

        model.save(str(run_dir / "latest_model"))
        model.save_replay_buffer(str(run_dir / "latest_replay_buffer"))
        print(f"Processo fermato. Ultimo modello salvato in {run_dir / 'latest_model'}")
        print(f"Replay buffer latest salvato in {run_dir / 'latest_replay_buffer.pkl'}")


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate(args: argparse.Namespace) -> None:
    """Run a visual evaluation of a saved model."""
    if args.model:
        model_path = args.model
        run_dir = Path(model_path)
        if run_dir.is_file():
            run_dir = run_dir.parent
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
    else:
        latest = _latest_run_dir(MODEL_DIR, args.action_mode)
        if latest is None:
            raise FileNotFoundError(f"Nessuna run trovata in {MODEL_DIR}. Usa --model per specificare il percorso.")
        run_dir = latest
        model_path = str(run_dir / "best_model")

    print(f"Evaluating: {model_path}")

    env_fns = [make_env_fn(None, run_dir=run_dir, args=args, render=True)]  # seed=None → OS entropy → episodi diversi ad ogni lancio
    env = DummyVecEnv(env_fns)

    vec_normalize_path = run_dir / "vecnormalize.pkl"
    if vec_normalize_path.exists():
        env = VecNormalize.load(str(vec_normalize_path), env)
        env.training = False
        env.norm_reward = False
        print(f"Loaded VecNormalize statistics from {vec_normalize_path}")

    AlgoCls = SAC if args.algo == "sac" else DDPG
    model = AlgoCls.load(model_path, env=env)

    n_episodes = args.eval_episodes
    successes  = 0
    ep_returns = []

    for ep in range(n_episodes):
        obs = env.reset()
        done = False
        ep_return = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_arr, info = env.step(action)
            ep_return += reward[0]
            done = done_arr[0]
            if isinstance(info, list) and len(info) > 0 and info[0].get("success"):
                successes += 1
            elif isinstance(info, dict) and info.get("success"):
                successes += 1
        ep_returns.append(ep_return)

        info_dict = info[0] if isinstance(info, list) and len(info) > 0 else (info if isinstance(info, dict) else {})
        print(f"  Episode {ep+1:3d}: return={ep_return:7.2f}  success={info_dict.get('success', False)}")

    env.close()
    print(f"\nSuccess rate: {successes}/{n_episodes} ({100*successes/n_episodes:.1f}%)")
    print(f"Mean return : {np.mean(ep_returns):.2f} ± {np.std(ep_returns):.2f}")


# ── Two-player visual evaluation ──────────────────────────────────────────

def evaluate_two_player(args: argparse.Namespace) -> None:
    """
    Visual evaluation: robot A (trained agent) vs robot B (frozen opponent).
    By default both sides use the same model (self-play mirror).
    Override with --opponent-model for asymmetric match-ups.
    """
    # ── Resolve agent model path ──────────────────────────────────────────
    if args.model:
        agent_path = Path(args.model)
        run_dir    = agent_path.parent if agent_path.is_file() else agent_path
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
        model_path = str(agent_path.with_suffix("")) if agent_path.suffix == ".zip" else str(agent_path)
    else:
        run_dir = _latest_run_dir(MODEL_DIR, args.action_mode, args.algo)
        if run_dir is None:
            raise FileNotFoundError(f"Nessuna run trovata in {MODEL_DIR}. Usa --model.")
        model_path = str(run_dir / "best_model")

    opp_path = str(
        Path(args.opponent_model).with_suffix("")
        if args.opponent_model
        else Path(model_path)
    )

    print("=" * 60)
    print("  Two-Player Visual Evaluation")
    print(f"  Agent    : {model_path}")
    print(f"  Opponent : {opp_path}  {'(self-play)' if opp_path == str(Path(model_path)) else ''}")
    print("=" * 60)

    # ── VecNormalize stats (used for both agent obs and opponent obs_b) ───
    vn_path = run_dir / "vecnormalize.pkl"
    vn = None
    if vn_path.exists():
        _dummy = DummyVecEnv([lambda: PingPongEnv(action_mode=args.action_mode)])
        vn = VecNormalize.load(str(vn_path), _dummy)
        vn.training   = False
        vn.norm_reward = False
        print(f"  VecNorm  : {vn_path}")

    # ── Create two-player env (no opponent yet, render_mode=human) ────────
    tp_env = TwoPlayerPingPongEnv(
        opponent         = None,
        render_mode      = "human",
        realtime_factor  = args.realtime_factor,
        max_episode_steps= 1000,
        seed             = 42,
    )

    # ── Load models ───────────────────────────────────────────────────────
    AlgoCls = SAC if args.algo == "sac" else DDPG
    agent   = AlgoCls.load(model_path)
    opp_raw = AlgoCls.load(opp_path)
    tp_env.set_opponent(_NormalizedOpponent(opp_raw, vn))

    # ── Eval loop ─────────────────────────────────────────────────────────
    returns   = []
    landings  = 0
    concedes  = 0

    for ep in range(args.eval_episodes):
        obs_raw, _ = tp_env.reset()
        obs = vn.normalize_obs(obs_raw) if vn is not None else obs_raw
        ep_return = 0.0
        step = 0
        while True:
            action, _ = agent.predict(obs, deterministic=True)
            obs_raw, reward, terminated, truncated, info = tp_env.step(action)
            obs = vn.normalize_obs(obs_raw) if vn is not None else obs_raw
            ep_return += float(reward)
            step += 1
            if terminated or truncated:
                break

        returns.append(ep_return)
        scored  = "r_landing_a"  in info
        conceded= "r_concede"    in info
        if scored:   landings += 1
        if conceded: concedes += 1
        print(f"  ep {ep+1:3d}: steps={step:4d}  return={ep_return:8.1f}"
              f"  {'✓ score' if scored else '✗ concede' if conceded else '—'}")

    tp_env.close()
    print(f"\n  Scored  : {landings}/{args.eval_episodes}")
    print(f"  Conceded: {concedes}/{args.eval_episodes}")
    print(f"  Mean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")


# ── CLI ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ping Pong Robot DDPG Training")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=sorted(PRESET_CONFIGS.keys()),
        help="Load a training preset and allow manual override of any specific flag",
    )
    parser.add_argument("--timesteps",          type=int,   default=2_000_000)
    parser.add_argument("--device",             type=str,   default="auto",
                        help="PyTorch device (auto/cpu/cuda/cuda:0)")
    parser.add_argument("--n-envs",             type=int,   default=4)
    parser.add_argument("--n-eval-envs",        type=int,   default=1)
    parser.add_argument("--vec-env",            type=str,   default="subproc", choices=["dummy", "subproc"])
    parser.add_argument("--batch-size",         type=int,   default=256)
    parser.add_argument("--buffer-size",        type=int,   default=1_000_000)
    parser.add_argument("--learning-starts",    type=int,   default=10_000)
    parser.add_argument("--learning-rate",      type=float, default=1e-3)
    parser.add_argument("--end-learning-rate",  type=float, default=1e-4)
    parser.add_argument("--lr-schedule",        action="store_true")
    parser.add_argument("--train-freq",         type=int,   default=1)
    parser.add_argument("--train-unit",         type=str,   default="step", choices=["step", "episode"])
    parser.add_argument("--gradient-steps",     type=int,   default=-1)
    parser.add_argument("--max-episode-steps",  type=int,   default=500)
    parser.add_argument("--control-freq-hz",    type=int,   default=50)
    parser.add_argument("--sim-freq-hz",        type=int,   default=1000)
    parser.add_argument("--checkpoint-freq",    type=int,   default=50_000)
    parser.add_argument("--eval-freq",          type=int,   default=20_000)
    parser.add_argument("--algo",               type=str,   default="ddpg", choices=["ddpg", "sac"])
    parser.add_argument("--resume",             action="store_true")
    parser.add_argument("--normalize",          action="store_true")
    parser.add_argument("--eval",               action="store_true")
    parser.add_argument("--model",              type=str,   default=None,
                        help="Path to a model .zip or a run folder")
    parser.add_argument("--eval-episodes",      type=int,   default=20)
    parser.add_argument("--render-eval",                 action="store_true")
    parser.add_argument("--two-player",                  action="store_true",
                        help="Avvia valutazione visiva two-player (usa con --eval)")
    parser.add_argument("--opponent-model",    type=str, default=None,
                        help="Modello avversario per visual_eval_two_player (default: stesso di --model)")
    parser.add_argument("--curriculum",                  action="store_true")
    parser.add_argument("--curriculum-start-difficulty", type=float, default=0.3)
    parser.add_argument("--curriculum-end-difficulty",   type=float, default=1.0)
    parser.add_argument("--curriculum-end-fraction",     type=float, default=0.70)
    parser.add_argument("--realtime-factor",    type=float, default=0.0)
    parser.add_argument("--action-mode",        type=str,   default="cartesian",
                        choices=["cartesian", "joints"])

    provided_flags = {token.split("=", 1)[0] for token in sys.argv[1:] if token.startswith("--")}
    args = parser.parse_args()
    try:
        apply_preset_overrides(args, provided_flags)
    except ValueError as exc:
        parser.error(str(exc))

    if args.eval:
        if getattr(args, "two_player", False):
            evaluate_two_player(args)
        else:
            evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
