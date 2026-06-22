"""
train.py — Training entry point for PingPongEnv (DDPG / SAC).

Usage:
    python -m ping_pong_mujoco.tools.train --preset cartesian_fast
    python -m ping_pong_mujoco.tools.train --preset cartesian_fast --resume
    python -m ping_pong_mujoco.tools.train --preset debug

For evaluation / visual playback, use evaluate.py.
For statistical analysis with plots, use diagnostic.py.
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

# Allow imports from project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.utils.fps_callback import RollingFPSCallback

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
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecNormalize

from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv
from ping_pong_mujoco.envs.ping_pong_env_v2 import PingPongEnvV2
from ping_pong_mujoco.envs.two_player_env import TwoPlayerPingPongEnv


# ── Paths ─────────────────────────────────────────────────────────────────
LOG_DIR   = PROJECT_ROOT / "doc" / "generated" / "training" / "logs"
MODEL_DIR = PROJECT_ROOT / "models_mujoco"
LOG_DIR.mkdir(parents=True, exist_ok=True)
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


from ping_pong_mujoco.utils.presets import PRESET_CONFIGS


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
            if self._normalize:
                _vn = self.model.get_vec_normalize_env()
                if _vn is not None:
                    _vn.save(str(self._run_dir / "vecnormalize.pkl"))
            if self.verbose >= 1:
                print(f"  → latest_model aggiornato ({self.num_timesteps:,} steps)")
        return True


class EvalCallbackWithBuffer(EvalCallback):
    """
    EvalCallback esteso: salva best_replay_buffer.pkl ogni volta che best_model.zip
    viene aggiornato. Supporta due criteri di selezione via `criterion`:
      - "reward"       : best_model quando mean_reward migliora (default, comportamento SB3)
      - "success_rate" : best_model quando il tasso di successo migliora
    """

    def __init__(self, *args, criterion: str = "reward", **kwargs):
        super().__init__(*args, **kwargs)
        self._criterion = criterion
        self.best_success_rate: float = -np.inf
        n_envs = self.eval_env.num_envs
        if self.n_eval_episodes % n_envs != 0:
            nearest = round(self.n_eval_episodes / n_envs) * n_envs
            raise ValueError(
                f"n_eval_episodes ({self.n_eval_episodes}) deve essere divisibile per "
                f"n_eval_envs ({n_envs}). Suggerimento: usa {nearest}."
            )

    def _on_step(self) -> bool:
        if self.eval_freq <= 0 or self.n_calls % self.eval_freq != 0:
            return True

        # Sincronizza statistiche VecNormalize train→eval
        if self.model.get_vec_normalize_env() is not None:
            try:
                from stable_baselines3.common.vec_env import sync_envs_normalization
                sync_envs_normalization(self.training_env, self.eval_env)
            except Exception:
                pass

        # Raccoglie esattamente n_eval_episodes episodi riproducibili:
        # ogni env viene seedato con un seed fisso (0, 1, ..., n_envs-1) e
        # contribuisce esattamente eps_per_env episodi. Poiché il _rng progredisce
        # deterministicamente tra un reset e l'altro, ogni eval simula sempre
        # gli stessi n_eval_episodes episodi.
        n_envs      = self.eval_env.num_envs
        eps_per_env = self.n_eval_episodes // n_envs   # n_eval_episodes deve essere multiplo di n_envs

        self.eval_env.seed(42)
        obs = self.eval_env.reset()

        ep_reward_buf  = np.zeros(n_envs, dtype=np.float64)
        ep_done_count  = np.zeros(n_envs, dtype=int)
        episode_rewards: list[float] = []
        successes:       list[bool]  = []

        while len(episode_rewards) < self.n_eval_episodes:
            actions, _ = self.model.predict(obs, deterministic=self.deterministic)
            obs, rewards, dones, infos = self.eval_env.step(actions)
            ep_reward_buf += rewards
            for i, (done, info) in enumerate(zip(dones, infos)):
                if done:
                    if ep_done_count[i] < eps_per_env:
                        episode_rewards.append(float(ep_reward_buf[i]))
                        successes.append(bool(info.get("success", False)))
                        ep_done_count[i] += 1
                    ep_reward_buf[i] = 0.0

        mean_reward  = float(np.mean(episode_rewards))
        success_rate = float(np.mean(successes))
        self.last_mean_reward = mean_reward

        if self.verbose >= 1:
            print(f"Eval ({self.n_eval_episodes} ep): "
                  f"mean_reward={mean_reward:.1f}  success_rate={success_rate:.1%}")

        self.logger.record("eval/mean_reward",  mean_reward)
        self.logger.record("eval/success_rate", success_rate)

        if self._criterion == "reward":
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                if self.best_model_save_path is not None:
                    self.model.save(str(Path(self.best_model_save_path) / "best_model"))
                    self._save_best_artifacts()
                    if self.verbose >= 1:
                        print(f"  → Nuovo best! mean_reward={mean_reward:.1f}")
        else:  # success_rate
            self.best_mean_reward = max(self.best_mean_reward, mean_reward)
            if success_rate > self.best_success_rate:
                self.best_success_rate = success_rate
                if self.best_model_save_path is not None:
                    self.model.save(str(Path(self.best_model_save_path) / "best_model"))
                    self._save_best_artifacts()
                    if self.verbose >= 1:
                        print(f"  → Nuovo best! success_rate={success_rate:.1%}  "
                              f"mean_reward={mean_reward:.1f}")

        self.logger.dump(self.num_timesteps)
        return True

    def _save_best_artifacts(self) -> None:
        path = Path(self.best_model_save_path)
        buf_path = str(path / "best_replay_buffer")
        self.model.save_replay_buffer(buf_path)
        score: dict = {"best_mean_reward": float(self.best_mean_reward)}
        if self._criterion == "success_rate":
            score["best_success_rate"] = float(self.best_success_rate)
        (path / "best_eval_score.json").write_text(json.dumps(score))
        if self.verbose >= 1:
            print(f"  → Replay buffer best salvato: {buf_path}.pkl")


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

class CriticWarmupCallback(BaseCallback):
    """
    Congela i parametri dell'actor per i primi `warmup_steps` timestep in modo
    che solo il critic venga aggiornato. Necessario quando il critic è stato
    re-inizializzato casualmente (surgery path): stime Q casuali + termine
    entropico SAC distruggerebbero la policy pre-addestrata prima che il critic
    converga. Dopo warmup_steps l'actor viene scongelato e il training SAC
    procede normalmente.
    """

    def __init__(self, warmup_steps: int, verbose: int = 1):
        super().__init__(verbose)
        self._warmup_steps = warmup_steps
        self._done = False

    def _on_training_start(self) -> None:
        for p in self.model.actor.parameters():
            p.requires_grad_(False)
        # Congela α impostando lr=0 sull'optimizer (non requires_grad=False, che
        # romperebbe ent_coef_loss.backward()). Con actor fisso l'entropia osservata
        # non è quella di equilibrio → α deriverebbe verso valori alti → collasso al thaw.
        self._saved_ent_lr: float | None = None
        if hasattr(self.model, "ent_coef_optimizer"):
            pg = self.model.ent_coef_optimizer.param_groups[0]
            self._saved_ent_lr = pg["lr"]
            pg["lr"] = 0.0
        if self.verbose >= 1:
            _alpha = float(self.model.log_ent_coef.exp()) if hasattr(self.model, "log_ent_coef") else "?"
            print(f"[CriticWarmup] Actor + α congelati per i primi {self._warmup_steps:,} step "
                  f"(α={_alpha:.4f}, critic warmup in corso)")

    def _on_step(self) -> bool:
        if not self._done and self.num_timesteps >= self._warmup_steps:
            for p in self.model.actor.parameters():
                p.requires_grad_(True)
            # Ripristina lr di α e azzera i momenti Adam accumulati durante warmup
            # (momenti sul gradiente zero sarebbero stale al primo aggiornamento).
            if self._saved_ent_lr is not None and hasattr(self.model, "ent_coef_optimizer"):
                self.model.ent_coef_optimizer.param_groups[0]["lr"] = self._saved_ent_lr
                self.model.ent_coef_optimizer.state.clear()
            self._done = True
            if self.verbose >= 1:
                print(f"[CriticWarmup] Actor + α scongelati a {self.num_timesteps:,} step — "
                      f"training SAC completo ripristinato")
        return True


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

        if abs(d - self._current_difficulty) >= 0.01 or (d == self._end_difficulty and self._current_difficulty != self._end_difficulty):
            self._apply(d)
        self.logger.record("curriculum/difficulty", self._current_difficulty)
        return True

    def _apply(self, difficulty: float) -> None:
        self._current_difficulty = difficulty
        self.training_env.env_method("set_difficulty", difficulty)
        if self.verbose >= 1:
            print(f"[Curriculum] difficulty → {difficulty:.2f}  ({self.num_timesteps:,} steps)")


class CurriculumDRCallback(BaseCallback):
    """
    Aumenta linearmente dr_factor da start_factor a end_factor
    nell'arco della sessione di training corrente (analogo a CurriculumCallback).

    Chiama env_method("set_dr_factor", f) su tutti i training env ad ogni step.
    """

    def __init__(
        self,
        session_timesteps: int,
        start_factor:      float = 0.0,
        end_factor:        float = 1.0,
        warmup_fraction:   float = 0.05,
        end_fraction:      float = 1.0,
        verbose:           int   = 1,
    ):
        super().__init__(verbose)
        self._session_ts   = session_timesteps
        self._start        = start_factor
        self._end          = end_factor
        self._warmup       = warmup_fraction
        self._end_fraction = end_fraction
        self._current      = -1.0
        self._start_ts     = 0

    def _on_training_start(self) -> None:
        self._start_ts = self.num_timesteps
        self._apply(self._start)

    def _on_step(self) -> bool:
        progress = (self.num_timesteps - self._start_ts) / max(1, self._session_ts)
        if progress < self._warmup:
            f = self._start
        elif progress >= self._end_fraction:
            f = self._end
        else:
            t = (progress - self._warmup) / (self._end_fraction - self._warmup)
            f = self._start + t * (self._end - self._start)

        if abs(f - self._current) >= 0.01 or (f == self._end and self._current != self._end):
            self._apply(f)
        self.logger.record("curriculum/dr_factor", self._current)
        return True

    def _apply(self, f: float) -> None:
        self._current = f
        self.training_env.env_method("set_dr_factor", f)
        if self.verbose >= 1:
            print(f"[CurriculumDR] dr_factor → {f:.2f}  ({self.num_timesteps:,} steps)")


# ── Run naming ─────────────────────────────────────────────────────────────

def _run_prefix(action_mode: str, algo: str = "ddpg", n_stack: int = 1) -> str:
    mode = "joints" if action_mode == "joints" else "cartesian"
    # DDPG mantiene il prefisso storico (cartesian1, joints1) per backward compat.
    base = mode if algo == "ddpg" else f"{algo}_{mode}"
    return f"{base}_fs{n_stack}_" if n_stack > 1 else base


def _next_run_name(base: Path, action_mode: str, algo: str = "ddpg", n_stack: int = 1) -> str:
    """Return the next available name: joints1, joints2, cartesian1, sac_cartesian1, sac_cartesian_fs41, ..."""
    prefix = _run_prefix(action_mode, algo, n_stack)
    nums = []
    if base.exists():
        for d in base.iterdir():
            if d.is_dir() and d.name.startswith(prefix):
                suffix = d.name[len(prefix):]
                if suffix.isdigit():
                    nums.append(int(suffix))
    return f"{prefix}{max(nums, default=0) + 1}"


def _latest_run_dir(base: Path, action_mode: str, algo: str = "ddpg", n_stack: int = 1) -> Path | None:
    """Return the most recently modified run dir for the given action mode and algo."""
    prefix = _run_prefix(action_mode, algo, n_stack)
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
             difficulty: float = 1.0,
             env_version: str = "v1", two_player: bool = False,
             rally_assist: bool = False,
             terminate_on_faults: bool = False) -> Monitor:
    if two_player:
        env = TwoPlayerPingPongEnv(
            max_episode_steps=max_episode_steps,
            control_freq_hz=control_freq_hz,
            sim_freq_hz=sim_freq_hz,
            render_mode="human" if render else None,
            seed=seed,
            realtime_factor=realtime_factor,
            difficulty=difficulty,
            terminate_on_faults=terminate_on_faults,
            rally_assist=rally_assist,
        )
    else:
        EnvCls = PingPongEnvV2 if env_version == "v2" else PingPongEnv
        env = EnvCls(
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
    dr_v2_factor: float | None = None,
) -> Callable[[], PingPongEnv]:
    def _factory():
        if dr_v2_factor is not None:
            from ping_pong_mujoco.envs.domain_randomization_v2 import PingPongEnvDR as _DRv2
            env = _DRv2(
                seed=rank,
                difficulty=difficulty,
                action_mode=args.action_mode,
                max_episode_steps=args.max_episode_steps,
                control_freq_hz=args.control_freq_hz,
                sim_freq_hz=args.sim_freq_hz,
                render_mode="human" if render else None,
                realtime_factor=args.realtime_factor,
                dr_factor=dr_v2_factor,
            )
            (run_dir / "monitors").mkdir(parents=True, exist_ok=True)
            return Monitor(env, str(run_dir / "monitors" / f"monitor_{rank}"))
        env = make_env(
            seed=rank,
            render=render,
            realtime_factor=args.realtime_factor,
            log_dir=run_dir / "monitors",
            action_mode=args.action_mode,
            max_episode_steps=args.max_episode_steps,
            control_freq_hz=args.control_freq_hz,
            sim_freq_hz=args.sim_freq_hz,
            difficulty=difficulty,
            env_version=getattr(args, "env_version", "v1"),
            two_player=getattr(args, "two_player", False),
            rally_assist=getattr(args, "rally_assist", False),
            terminate_on_faults=getattr(args, "terminate_on_faults", False),
        )
        return env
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


# ── Network surgery ───────────────────────────────────────────────────────

def _framestack_surgery(old_model: SAC, new_model: SAC, n_stack: int) -> None:
    """Copies weights from old_model into new_model, adapting the first input
    layer for VecFrameStack(n_stack).

    Last-frame-only init: W_new[:, -obs_dim:] = W_old, older slots = 0.
    At init the policy is identical to the old model; it learns to use history over time.
    Same scheme for the critic (obs columns in last slot, action columns unchanged).
    """
    obs_dim = old_model.observation_space.shape[0]
    act_dim = old_model.action_space.shape[0]

    old_sd = old_model.policy.state_dict()
    new_sd = new_model.policy.state_dict()

    adapted: dict = {}
    with torch.no_grad():
        for key, new_t in new_sd.items():
            if key not in old_sd:
                adapted[key] = new_t.clone()
                continue
            old_t = old_sd[key]
            if old_t.shape == new_t.shape:
                adapted[key] = old_t.clone()
            elif old_t.dim() == 2 and new_t.dim() == 2:
                old_h, old_in = old_t.shape
                new_h, new_in = new_t.shape
                if old_h == new_h and old_in == obs_dim and new_in == obs_dim * n_stack:
                    # Actor first layer: solo l'ultimo slot (frame più recente) = W_old,
                    # slot precedenti = 0. La policy si comporta come il vecchio modello
                    # al primo step; apprende gradualmente a usare i frame storici.
                    new_w = torch.zeros(old_h, new_in, dtype=old_t.dtype)
                    new_w[:, -obs_dim:] = old_t
                    adapted[key] = new_w
                elif (old_h == new_h and old_in == obs_dim + act_dim
                      and new_in == obs_dim * n_stack + act_dim):
                    # Critic first layer: [obs_slots | action] — stesso schema per obs
                    new_w = torch.zeros(old_h, new_in, dtype=old_t.dtype)
                    new_w[:, -(obs_dim + act_dim):-act_dim] = old_t[:, :obs_dim]
                    new_w[:, -act_dim:] = old_t[:, obs_dim:]
                    adapted[key] = new_w
                else:
                    adapted[key] = new_t.clone()
            else:
                adapted[key] = new_t.clone()

    new_model.policy.load_state_dict(adapted)
    print(f"[FrameStack surgery] pesi adattati: obs_dim {obs_dim} → {obs_dim * n_stack}, "
          f"n_stack={n_stack}")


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
            if resume_dir.is_file() or resume_dir.suffix == ".zip":
                resume_dir = resume_dir.parent
            if resume_dir.name == "checkpoints":
                resume_dir = resume_dir.parent
        else:
            resume_dir = _latest_run_dir(MODEL_DIR, args.action_mode, args.algo,
                                         n_stack=getattr(args, "n_stack", 1))

        if resume_dir:
            vec_normalize_path = resume_dir / "vecnormalize.pkl"

    if args.resume and resume_dir:
        run_name = resume_dir.name
        run_dir  = resume_dir
    else:
        run_name = _next_run_name(MODEL_DIR, args.action_mode, args.algo,
                                  n_stack=getattr(args, "n_stack", 1))
        run_dir  = MODEL_DIR / run_name

    run_dir.mkdir(parents=True, exist_ok=True)
    _append_params(run_dir, args, resumed=bool(args.resume and resume_dir))

    dr_v2_train     = getattr(args, "dr_v2_train", False)
    dr_v2_eval      = getattr(args, "dr_v2_eval",  False)

    print("=" * 60)
    print(f"  Ping Pong Robot — {args.algo.upper()} Training")
    print(f"  Run name    : {run_name}")
    print(f"  Env version : {getattr(args, 'env_version', 'v1').upper()}")
    print(f"  Action mode : {args.action_mode}")
    print(f"  Device      : {args.device}")
    print(f"  Vec env     : {args.vec_env} ({args.n_envs} train envs, {args.n_eval_envs} eval envs)")
    print(f"  Timesteps   : {args.timesteps:,}")
    if dr_v2_train:
        print(f"  DR v2 train : ON  (factor {getattr(args,'dr_v2_factor_start',0.0):.2f}→{getattr(args,'dr_v2_factor_end',1.0):.2f})")
    if dr_v2_eval:
        print(f"  DR v2 eval  : ON  (factor {getattr(args,'dr_v2_factor_end',1.0):.2f})")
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
    init_difficulty    = args.curriculum_start_difficulty if args.curriculum else 1.0
    dr_v2_train_factor = getattr(args, "dr_v2_factor_start", 0.0) if dr_v2_train else None
    dr_v2_eval_factor  = getattr(args, "dr_v2_eval_factor",  1.0) if dr_v2_eval  else None
    train_env_fns = [
        make_env_fn(i, run_dir, args, difficulty=init_difficulty, dr_v2_factor=dr_v2_train_factor)
        for i in range(args.n_envs)
    ]
    VecEnvCls = SubprocVecEnv if args.vec_env == "subproc" else DummyVecEnv
    train_env = VecEnvCls(train_env_fns) if args.n_envs > 1 else DummyVecEnv(train_env_fns)

    # Eval env: seed fisso (42, 43, …) per riproducibilità tra evaluation.
    # Con n_eval_envs > 1 gli episodi girano in parallelo → eval più veloce.
    # render solo sul primo env per non aprire finestre multiple.
    eval_env_fns = [
        make_env_fn(42 + i, run_dir, args, render=(args.render_eval and i == 0),
                    dr_v2_factor=dr_v2_eval_factor)
        for i in range(args.n_eval_envs)
    ]
    eval_env = VecEnvCls(eval_env_fns) if args.n_eval_envs > 1 else DummyVecEnv(eval_env_fns)

    # ── VecFrameStack (se n_stack > 1) — deve precedere VecNormalize ─────
    # Ordine corretto: SubprocVecEnv → VecFrameStack → VecNormalize
    # SB3 salva nel replay buffer le obs de-normalizzate via get_original_obs(),
    # che restituisce l'input di VecNormalize. Con questo ordine l'input di
    # VecNormalize è già a obs_dim*n_stack, quindi il buffer riceve le obs giuste.
    n_stack = getattr(args, "n_stack", 1)
    if n_stack > 1:
        train_env = VecFrameStack(train_env, n_stack=n_stack)
        eval_env  = VecFrameStack(eval_env,  n_stack=n_stack)
        print(f"VecFrameStack: n_stack={n_stack}, obs_dim={train_env.observation_space.shape[0]}")

    if args.normalize:
        if args.resume and vec_normalize_path and vec_normalize_path.exists():
            train_env = VecNormalize.load(str(vec_normalize_path), train_env)
            train_env.training = True
            train_env.norm_reward = True
            eval_env  = VecNormalize.load(str(vec_normalize_path), eval_env)
            eval_env.training = False
            eval_env.norm_reward = False
            print(f"Loaded VecNormalize statistics from {vec_normalize_path}")
            if getattr(args, "reset_reward_stats", False):
                from stable_baselines3.common.running_mean_std import RunningMeanStd
                train_env.ret_rms = RunningMeanStd(shape=())
                train_env.ret     = np.zeros(train_env.num_envs, dtype=np.float64)
                print("Reset reward normalization statistics (obs stats preserved)")
        elif getattr(args, "finetune", False) and args.model:
            _ft_dir = Path(args.model).parent if Path(args.model).is_file() else Path(args.model)
            _ft_vn  = _ft_dir / "vecnormalize.pkl"
            if _ft_vn.exists():
                if n_stack > 1:
                    # Il pkl sorgente ha obs_rms a single-frame dim; serve il tiling
                    # per adattarlo all'obs space impilato (obs_dim * n_stack).
                    import pickle
                    from stable_baselines3.common.running_mean_std import RunningMeanStd
                    with open(_ft_vn, "rb") as _f:
                        _old_vn = pickle.load(_f)
                    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
                    eval_env  = VecNormalize(eval_env,  norm_obs=True, norm_reward=False,
                                             training=False, clip_obs=10.0)
                    for _vn in (train_env, eval_env):
                        _vn.obs_rms.mean  = np.tile(_old_vn.obs_rms.mean, n_stack)
                        _vn.obs_rms.var   = np.tile(_old_vn.obs_rms.var,  n_stack)
                        _vn.obs_rms.count = _old_vn.obs_rms.count
                        _vn.ret_rms.mean  = _old_vn.ret_rms.mean
                        _vn.ret_rms.var   = _old_vn.ret_rms.var
                        _vn.ret_rms.count = _old_vn.ret_rms.count
                    _old_dim = _old_vn.obs_rms.mean.shape[0]
                    print(f"Fine-tune fs: VecNormalize obs_rms tiled "
                          f"{_old_dim}→{_old_dim * n_stack}-dim da {_ft_vn}")
                else:
                    train_env = VecNormalize.load(str(_ft_vn), train_env)
                    train_env.training    = True
                    train_env.norm_reward = True
                    eval_env  = VecNormalize.load(str(_ft_vn), eval_env)
                    eval_env.training    = False
                    eval_env.norm_reward = False
                    print(f"Fine-tune: VecNormalize caricato da {_ft_vn}")
            else:
                print(f"Fine-tune: vecnormalize.pkl non trovato in {_ft_dir}, partenza da zero.")
                train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
                eval_env  = VecNormalize(eval_env,  norm_obs=True, norm_reward=False,
                                         training=False, clip_obs=10.0)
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
    _target_entropy = getattr(args, "target_entropy", None)
    if _target_entropy is not None and args.algo == "sac":
        algo_kwargs["target_entropy"] = float(_target_entropy)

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
        if getattr(args, "finetune", False) and args.model:
            _ft_path = Path(args.model)
            _ft_dir  = _ft_path.parent if _ft_path.is_file() else _ft_path

            if n_stack > 1:
                # Network surgery: il vecchio modello ha obs_dim diverso da quello nuovo.
                # Carichiamo i pesi vecchi senza env, creiamo il nuovo modello con il nuovo
                # obs space (VecFrameStack), copiamo i pesi adattando il primo layer.
                old_model = AlgoCls.load(str(_ft_path.with_suffix("")), device=args.device)
                create_kw = dict(policy="MlpPolicy", env=train_env, device=args.device, **algo_kwargs)
                if action_noise is not None:
                    create_kw["action_noise"] = action_noise
                model = AlgoCls(**create_kw)
                _framestack_surgery(old_model, model, n_stack)

                # Copia log_ent_coef dal vecchio modello: α già all'equilibrio per
                # questa policy → nessun overshooting entropico all'inizio del training.
                if hasattr(old_model, "log_ent_coef") and hasattr(model, "log_ent_coef"):
                    model.log_ent_coef.data.copy_(old_model.log_ent_coef.data)
                    print(f"[Surgery] log_ent_coef copiato: α={float(old_model.log_ent_coef.exp()):.4f}")

                del old_model

                # Il critic è già adattato dalla surgery (last-frame-only init, come l'actor).
                # NON viene resettato: Q(s,a) parte calibrato per la policy sana, DR inizia
                # a 0 e rampa lentamente → il critic si aggiorna online senza instabilità.
                print("Fine-tune (surgery): actor + critic adattati, α copiato, buffer vuoto.")
            else:
                load_kw  = dict(env=train_env, learning_rate=lr_value, device=args.device)
                if action_noise is not None:
                    load_kw["action_noise"] = action_noise
                model = AlgoCls.load(str(_ft_path.with_suffix("")), **load_kw)

                # Replay buffer dalla sorgente
                _rb_names = ["best_replay_buffer.pkl", "latest_replay_buffer.pkl"]
                rb_path = next((_ft_dir / n for n in _rb_names if (_ft_dir / n).exists()), None)
                if rb_path and not getattr(args, "reset_replay_buffer", False):
                    model.load_replay_buffer(str(rb_path))
                    print(f"Fine-tune: replay buffer caricato — {model.replay_buffer.size()} transizioni")
                else:
                    print("Fine-tune: buffer non trovato o reset richiesto — buffer vuoto.")

            # With a fresh replay buffer, do not update SAC from the first
            # handful of transitions: its inherited critic is calibrated for
            # the single-player task, not this new two-player objective.
            # When a compatible buffer was retained, training can start now.
            model.num_timesteps = 0
            model._episode_num  = 0
            model.learning_starts = (
                args.learning_starts
                if getattr(args, "reset_replay_buffer", False)
                else 0
            )
            if _target_entropy is not None and hasattr(model, "target_entropy"):
                model.target_entropy = float(_target_entropy)
                print(f"Fine-tune: target_entropy sovrascritto → {_target_entropy:.2f}")
            print(
                f"Fine-tuning da {_ft_path.name} — episode tracking azzerato, "
                f"learning_starts={model.learning_starts}"
            )
        else:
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
        criterion            = args.best_model_criterion,
    )
    # Alla ripresa, ripristina la metrica best della sessione precedente
    # così best_model.zip non viene sovrascritto finché non si supera davvero il best storico.
    _score_path = run_dir / "best_eval_score.json"
    if args.resume and _score_path.exists():
        _score = json.loads(_score_path.read_text())
        _prev_best = _score.get("best_mean_reward", float("-inf"))
        eval_cb.best_mean_reward = _prev_best
        if args.best_model_criterion == "success_rate":
            eval_cb.best_success_rate = _score.get("best_success_rate", float("-inf"))
            print(f"Eval callback: best_success_rate ripristinato a {eval_cb.best_success_rate:.3f}")
        else:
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
    _critic_warmup = getattr(args, "critic_warmup_steps", 0)
    if _critic_warmup > 0:
        cb_list.append(CriticWarmupCallback(warmup_steps=_critic_warmup, verbose=1))
    if args.curriculum:
        cb_list.append(CurriculumCallback(
            session_timesteps      = args.timesteps,
            start_difficulty       = args.curriculum_start_difficulty,
            end_difficulty         = args.curriculum_end_difficulty,
            end_fraction           = args.curriculum_end_fraction,
            verbose                = 1,
        ))
    if dr_v2_train:
        cb_list.append(CurriculumDRCallback(
            session_timesteps = args.timesteps,
            start_factor      = getattr(args, "dr_v2_factor_start", 0.0),
            end_factor        = getattr(args, "dr_v2_factor_end",   1.0),
            end_fraction      = getattr(args, "dr_v2_end_fraction", 1.0),
            verbose           = 1,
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
            _vn_to_save = model.get_vec_normalize_env()
            if _vn_to_save is not None:
                _vn_to_save.save(str(run_dir / "vecnormalize.pkl"))
                print(f"Salvato VecNormalize in {run_dir / 'vecnormalize.pkl'}")

        model.save(str(run_dir / "latest_model"))
        model.save_replay_buffer(str(run_dir / "latest_replay_buffer"))
        print(f"Processo fermato. Ultimo modello salvato in {run_dir / 'latest_model'}")
        print(f"Replay buffer latest salvato in {run_dir / 'latest_replay_buffer.pkl'}")


# ── Evaluation ────────────────────────────────────────────────────────────

def _resolve_run_dir(model_arg, action_mode: str, algo: str):
    """Return (run_dir, model_path_stem) from --model arg or latest run dir."""
    if model_arg:
        p = Path(model_arg)
        run_dir = p.parent if p.is_file() else p
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
        stem = str(p.with_suffix("")) if p.suffix == ".zip" else str(p)
    else:
        run_dir = _latest_run_dir(MODEL_DIR, action_mode, algo)
        if run_dir is None:
            raise FileNotFoundError(f"No run found in {MODEL_DIR}. Use --model.")
        stem = str(run_dir / "best_model")
    return run_dir, stem


def evaluate(args: argparse.Namespace) -> None:
    """Headless or visual evaluation. Supports n_eval_envs parallel envs with seeded counting."""
    run_dir, model_path = _resolve_run_dir(args.model, args.action_mode, args.algo)
    n_envs    = max(1, args.n_eval_envs)
    n_eps     = args.eval_episodes
    rendering = args.render_eval

    if n_eps % n_envs != 0:
        nearest = round(n_eps / n_envs) * n_envs
        raise ValueError(
            f"eval_episodes ({n_eps}) deve essere divisibile per n_eval_envs ({n_envs}). "
            f"Suggerimento: usa {nearest}."
        )
    eps_per_env = n_eps // n_envs

    dr_v2_factor = (
        getattr(args, "dr_v2_eval_factor", 1.0)
        if getattr(args, "dr_v2_eval", False) else None
    )
    print(f"Evaluating: {model_path}  [{n_envs} envs × {eps_per_env} ep = {n_eps} ep total]"
          + (f"  DR factor={dr_v2_factor:.2f}" if dr_v2_factor is not None else ""))

    fns = [
        make_env_fn(42 + i, run_dir=run_dir, args=args, render=(rendering and i == 0),
                    dr_v2_factor=dr_v2_factor)
        for i in range(n_envs)
    ]
    env = SubprocVecEnv(fns) if n_envs > 1 else DummyVecEnv(fns)

    vn_path = run_dir / "vecnormalize.pkl"
    if vn_path.exists():
        env = VecNormalize.load(str(vn_path), env)
        env.training    = False
        env.norm_reward = False
        print(f"VecNormalize loaded from {vn_path}")

    AlgoCls = SAC if args.algo == "sac" else DDPG
    model   = AlgoCls.load(model_path, env=env)

    env.seed(42)
    obs = env.reset()

    ep_reward_buf = np.zeros(n_envs, dtype=np.float64)
    ep_done_count = np.zeros(n_envs, dtype=int)
    episode_rewards: list[float] = []
    successes:       list[bool]  = []

    while len(episode_rewards) < n_eps:
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward_buf += rewards
        for i, (done, info) in enumerate(zip(dones, infos)):
            if done:
                if ep_done_count[i] < eps_per_env:
                    ep_return = float(ep_reward_buf[i])
                    success   = bool(info.get("success", False))
                    episode_rewards.append(ep_return)
                    successes.append(success)
                    ep_done_count[i] += 1
                    ep_idx = len(episode_rewards)
                    print(f"  ep {ep_idx:4d}/{n_eps}: return={ep_return:7.2f}  success={success}")
                ep_reward_buf[i] = 0.0

    env.close()
    n = len(episode_rewards)
    sr = float(np.mean(successes))
    print(f"\nSuccess rate: {int(sr * n)}/{n} ({100*sr:.1f}%)")
    print(f"Mean return : {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")


def evaluate_two_player(args: argparse.Namespace) -> None:
    """Visual evaluation: single policy controls both robots alternately."""
    import pickle as _pickle
    run_dir, model_path = _resolve_run_dir(args.model, args.action_mode, args.algo)

    # Detect n_stack from vecnormalize.pkl (e.g. 72-dim obs → n_stack=4)
    vn_path = run_dir / "vecnormalize.pkl"
    n_stack = 1
    if vn_path.exists():
        with open(vn_path, "rb") as _f:
            _vn_raw = _pickle.load(_f)
        _vn_dim = _vn_raw.obs_rms.mean.shape[0]
        _base   = 18  # TwoPlayerPingPongEnv obs dim
        if _vn_dim % _base == 0 and _vn_dim // _base > 1:
            n_stack = _vn_dim // _base

    print("=" * 60)
    print("  Two-Player Visual Evaluation (single policy, alternating)")
    print(f"  Model  : {model_path}")
    print(f"  n_stack: {n_stack}")
    print("=" * 60)

    env = DummyVecEnv([lambda: TwoPlayerPingPongEnv(
        render_mode       = "human",
        realtime_factor   = args.realtime_factor,
        max_episode_steps = args.max_episode_steps,
        seed              = 42,
        terminate_on_faults = getattr(args, "terminate_on_faults", False),
        rally_assist        = getattr(args, "rally_assist", False),
    )])

    if n_stack > 1:
        env = VecFrameStack(env, n_stack=n_stack)

    if vn_path.exists():
        env = VecNormalize.load(str(vn_path), env)
        env.training    = False
        env.norm_reward = False
        print(f"  VecNorm: {vn_path}")

    AlgoCls = SAC if args.algo == "sac" else DDPG
    agent   = AlgoCls.load(model_path, env=env)

    returns       = []
    total_points  = 0
    total_returns = 0

    for ep in range(args.eval_episodes):
        obs       = env.reset()
        ep_return = 0.0
        step      = 0
        rally_points  = 0
        rally_returns = 0
        while True:
            action, _ = agent.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
            ep_return += float(rewards[0])
            step      += 1
            info       = infos[0]
            # A rally can contain several valid landings before it ends.  The
            # final info only describes the terminating step, so count events
            # as they happen rather than inspecting just that final dict.
            rally_points  += int("r_landing_a" in info)
            rally_returns += int("r_landing_b" in info)
            if dones[0]:
                break

        returns.append(ep_return)
        total_points  += rally_points
        total_returns += rally_returns
        end_reason = info.get("termination_reason", "unknown")
        print(
            f"  ep {ep+1:3d}: steps={step:4d}  return={ep_return:8.1f}"
            f"  points={rally_points}  returns={rally_returns}  end={end_reason}"
        )

    env.close()
    n = args.eval_episodes
    print(f"\n  Points scored : {total_points}")
    print(f"  Blue returns  : {total_returns}")
    print(f"  Points/rally  : {total_points / n:.2f}")
    print(f"  Mean return: {np.mean(returns):.2f} ± {np.std(returns):.2f}")


# ── CLI ───────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Ping Pong Robot — Training (DDPG / SAC)")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=sorted(PRESET_CONFIGS.keys()),
        help="Load a training preset; explicit flags override preset values",
    )
    parser.add_argument("--timesteps",          type=int,   default=2_000_000)
    parser.add_argument("--device",             type=str,   default="auto",
                        help="PyTorch device: auto / cpu / cuda / cuda:0")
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
    parser.add_argument("--model",              type=str,   default=None,
                        help="Path to a model .zip or a run folder (used with --resume)")
    parser.add_argument("--eval-episodes",      type=int,   default=20)
    parser.add_argument("--render-eval",        action="store_true")
    parser.add_argument("--curriculum",         action="store_true")
    parser.add_argument("--curriculum-start-difficulty", type=float, default=0.3)
    parser.add_argument("--curriculum-end-difficulty",   type=float, default=1.0)
    parser.add_argument("--curriculum-end-fraction",     type=float, default=0.70)
    parser.add_argument("--realtime-factor",    type=float, default=0.0)
    parser.add_argument("--action-mode",        type=str,   default="cartesian",
                        choices=["cartesian", "joints"])
    parser.add_argument("--reset-reward-stats",   action="store_true",
                        help="Azzera le statistiche reward di VecNormalize (mantiene obs stats); utile "
                             "quando si fa fine-tuning con una reward strutturalmente diversa")
    parser.add_argument("--best-model-criterion", type=str, default="reward",
                        choices=["reward", "success_rate"],
                        help="Criterio per salvare best_model: 'reward' (mean return) o 'success_rate'")
    parser.add_argument("--env-version",          type=str,   default="v1",
                        choices=["v1", "v2"],
                        help="Versione dell'env reward: v1=PingPongEnv (originale), "
                             "v2=PingPongEnvV2 (reward ridisegnata)")
    # ── Domain Randomization v2 (ritardi, rumore, guadagni) ───────────────
    parser.add_argument("--dr-v2-train",        action="store_true", default=False,
                        help="Usa PingPongEnvDR v2 per il training")
    parser.add_argument("--dr-v2-eval",         action="store_true", default=False,
                        help="Usa PingPongEnvDR v2 per la valutazione")
    parser.add_argument("--dr-v2-factor-start", type=float, default=0.0,
                        help="dr_factor iniziale per CurriculumDRCallback [0,1]")
    parser.add_argument("--dr-v2-factor-end",   type=float, default=1.0,
                        help="dr_factor finale per CurriculumDRCallback [0,1]")
    parser.add_argument("--dr-v2-eval-factor",  type=float, default=1.0,
                        help="dr_factor fisso per l'eval env [0,1]; default 1.0")
    parser.add_argument("--dr-v2-end-fraction", type=float, default=1.0,
                        help="Frazione di timestep entro cui completare la rampa DR v2")
    parser.add_argument("--n-stack",              type=int,   default=1,
                        help="VecFrameStack: numero di frame da impilare (1 = disabilitato). "
                             "Con n_stack>1 il fine-tuning usa network surgery per adattare i pesi.")
    parser.add_argument("--critic-warmup-steps", type=int,   default=0,
                        help="Step iniziali in cui l'actor è congelato (solo critic aggiornato). "
                             "Utile dopo reset del critic (surgery path con n_stack>1).")
    parser.add_argument("--finetune",            action="store_true", default=False,
                        help="Carica pesi+VecNormalize+buffer da --model in una nuova cartella, "
                             "azzerando il tracciamento degli episodi (num_timesteps, ep_info_buffer)")
    # Legacy --eval flag: delegates to evaluate.py (kept for preset backward compat)
    parser.add_argument("--eval",               action="store_true")
    parser.add_argument("--two-player",         action="store_true")
    parser.add_argument("--target-entropy",      type=float,  default=None,
                        help="Target entropy per SAC auto-tuning (default: -n_actions). "
                             "Valori meno negativi (es. -2) forzano più esplorazione.")
    parser.add_argument("--rally-assist",       action="store_true", default=False,
                        help="Abilita rally_assist in TwoPlayerPingPongEnv (stabilizza la traiettoria "
                             "della palla dopo ogni colpo per restare nella distribuzione di training)")
    parser.add_argument("--terminate-on-faults", action="store_true", default=False,
                        help="Nel two-player termina l'episodio al primo fallo regolamentare.")
    parser.add_argument("--opponent-model",     type=str,   default=None)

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
