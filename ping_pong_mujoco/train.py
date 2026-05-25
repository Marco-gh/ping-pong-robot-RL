"""
train.py — DDPG training entry point for PingPongEnv.

Usage:
    python training/train.py                          # default run
    python training/train.py --timesteps 2_000_000   # longer run
    python training/train.py --eval --model logs/best_model  # evaluate
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

# Allow imports from project root
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.callbacks import (
    CheckpointCallback,
    EvalCallback,
    CallbackList,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from ping_pong_env import PingPongEnv


# ── Paths ─────────────────────────────────────────────────────────────────
LOG_DIR   = PROJECT_ROOT / "logs_mujoco"
MODEL_DIR = PROJECT_ROOT / "models_mujoco"
LOG_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# ── Hyperparameters ───────────────────────────────────────────────────────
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
    verbose = 1,
    tensorboard_log = str(LOG_DIR / "tensorboard"),
)


def make_env(seed: int = 0, render: bool = False, realtime_factor: float = 0.0,
             log_dir: Path = LOG_DIR, action_mode: str = "cartesian") -> PingPongEnv:
    env = PingPongEnv(
        max_episode_steps = 500,
        control_freq_hz   = 50,
        render_mode       = "human" if render else None,
        seed              = seed,
        realtime_factor   = realtime_factor,
        action_mode       = action_mode,
    )
    return Monitor(env, str(log_dir / f"monitor_{seed}"))


def _latest_run_dir(base: Path) -> Path | None:
    """Return the most recent timestamped subdirectory, or None."""
    runs = sorted(base.glob("run_*"))
    return runs[-1] if runs else None


def train(args: argparse.Namespace) -> None:
    run_id      = datetime.now().strftime(f"run_%Y%m%d_%H%M%S_{args.action_mode}")
    run_log_dir   = LOG_DIR   / run_id
    run_model_dir = MODEL_DIR / run_id
    run_log_dir.mkdir(parents=True, exist_ok=True)
    run_model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  Ping Pong Robot — DDPG Training")
    print(f"  Run ID      : {run_id}")
    print(f"  Action mode : {args.action_mode}")
    print(f"  Timesteps   : {args.timesteps:,}")
    print(f"  Model dir   : {run_model_dir}")
    print(f"  Log dir     : {run_log_dir}")
    print("=" * 60)

    # ── Environments ──────────────────────────────────────────────────────
    train_env = DummyVecEnv([lambda: make_env(seed=0,  log_dir=run_log_dir, action_mode=args.action_mode)])
    eval_env  = DummyVecEnv([lambda: make_env(seed=42, log_dir=run_log_dir, action_mode=args.action_mode)])

    # Optional: normalize observations and rewards for faster convergence
    if args.normalize:
        train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
        eval_env  = VecNormalize(eval_env,  norm_obs=True, norm_reward=False,
                                 training=False, clip_obs=10.0)

    # ── Action noise (exploration) ─────────────────────────────────────
    n_actions = train_env.action_space.shape[0]
    action_noise = NormalActionNoise(
        mean  = np.zeros(n_actions),
        sigma = 0.1 * np.ones(n_actions),
    )

    # ── Model ──────────────────────────────────────────────────────────
    resume_dir = _latest_run_dir(MODEL_DIR)
    if args.resume and resume_dir and (resume_dir / "best_model.zip").exists():
        print(f"Resuming from {resume_dir / 'best_model.zip'}")
        model = DDPG.load(
            resume_dir / "best_model",
            env          = train_env,
            action_noise = action_noise,
            learning_rate = DDPG_KWARGS["learning_rate"],
        )
        rb_files = sorted((resume_dir / "checkpoints").glob("*_replay_buffer.pkl"))
        if rb_files:
            latest_rb = rb_files[-1]
            model.load_replay_buffer(str(latest_rb))
            print(f"Replay buffer caricato: {latest_rb.name} ({model.replay_buffer.size()} transizioni)")
    else:
        model = DDPG(
            policy       = "MlpPolicy",
            env          = train_env,
            action_noise = action_noise,
            **DDPG_KWARGS,
        )

    # ── Callbacks ─────────────────────────────────────────────────────
    checkpoint_cb = CheckpointCallback(
        save_freq      = 50_000,
        save_path      = str(run_model_dir / "checkpoints"),
        name_prefix    = "ddpg_ping_pong",
        save_replay_buffer = True,
    )

    eval_cb = EvalCallback(
        eval_env          = eval_env,
        best_model_save_path = str(run_model_dir),
        log_path          = str(run_log_dir / "eval"),
        eval_freq         = 20_000,
        n_eval_episodes   = 10,
        deterministic     = True,
        render            = False,
    )

    callbacks = CallbackList([checkpoint_cb, eval_cb])

    # ── Training ──────────────────────────────────────────────────────
    model.learn(
        total_timesteps  = args.timesteps,
        callback         = callbacks,
        log_interval     = 10,
        reset_num_timesteps = not args.resume,
    )

    model.save(str(run_model_dir / "final_model"))
    print(f"\nTraining complete. Model saved to {run_model_dir / 'final_model'}")


def evaluate(args: argparse.Namespace) -> None:
    """Run a visual evaluation of a saved model."""
    if args.model:
        model_path = args.model
    else:
        latest = _latest_run_dir(MODEL_DIR)
        if latest is None:
            raise FileNotFoundError(f"Nessuna run trovata in {MODEL_DIR}. Usa --model per specificare il percorso.")
        model_path = str(latest / "best_model")
    print(f"Evaluating: {model_path}")

    env = make_env(seed=99, render=True, realtime_factor=args.realtime_factor, action_mode=args.action_mode)
    model = DDPG.load(model_path, env=env)

    n_episodes = args.eval_episodes
    successes  = 0
    ep_returns = []

    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_return = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_return += reward
            done = terminated or truncated
            if info.get("success"):
                successes += 1
        ep_returns.append(ep_return)
        print(f"  Episode {ep+1:3d}: return={ep_return:7.2f}  success={info.get('success', False)}")

    env.close()
    print(f"\nSuccess rate: {successes}/{n_episodes} ({100*successes/n_episodes:.1f}%)")
    print(f"Mean return : {np.mean(ep_returns):.2f} ± {np.std(ep_returns):.2f}")


# ── CLI ───────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Ping Pong Robot DDPG Training")
    parser.add_argument("--timesteps",     type=int,   default=500_000)
    parser.add_argument("--resume",        action="store_true",
                        help="Resume from last checkpoint")
    parser.add_argument("--normalize",     action="store_true",
                        help="Use VecNormalize (obs + reward)")
    parser.add_argument("--eval",          action="store_true",
                        help="Evaluate a saved model (no training)")
    parser.add_argument("--model",         type=str,   default=None,
                        help="Path to saved model for --eval")
    parser.add_argument("--eval-episodes",   type=int,   default=20)
    parser.add_argument("--realtime-factor", type=float, default=1.0,
                        help="Speed multiplier for --eval viewer (1.0=real time, 0.5=half speed, 0.0=unlimited)")
    parser.add_argument("--action-mode",    type=str,   default="cartesian",
                        choices=["cartesian", "joints"],
                        help="Action space: 'cartesian' (racket pose + IK) or 'joints' (direct joint angles)")
    args = parser.parse_args()

    if args.eval:
        evaluate(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
