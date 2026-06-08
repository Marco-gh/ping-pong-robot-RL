"""
main.py - ROS/Gazebo real-time runner for MuJoCo-trained policies.

This runner stays deliberately small:
  - loads SB3 and VecNormalize before starting the ROS executor;
  - reads the observation from RosInterface;
  - asks the policy for one action;
  - sends the action using the same action-mode used in MuJoCo;
  - lets RosInterface handle Gazebo-specific smoothing/rate limiting.

Do not add filtering here. The sim-to-sim adapter belongs in ros_interface.py.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable

import numpy as np

from pp_proj.launch.config import (
    MIN_RACKET_X, MAX_RACKET_X,
    MIN_RACKET_Y, MAX_RACKET_Y,
    MIN_RACKET_Z, MAX_RACKET_Z,
    MIN_RACKET_ROLL, MAX_RACKET_ROLL,
    MIN_RACKET_PITCH, MAX_RACKET_PITCH,
    MIN_RACKET_YAW, MAX_RACKET_YAW,
)


ACTION_DIM = 6
OBS_DIM = {"cartesian": 18, "joints": 24}
JOINTS_DELTA_BOUND = 0.2

CART_DELTA_POS = 0.14
CART_DELTA_ROT = 0.20

GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

POSE_LOW = np.array(
    [
        MIN_RACKET_X, MIN_RACKET_Y, MIN_RACKET_Z,
        MIN_RACKET_ROLL, MIN_RACKET_PITCH, MIN_RACKET_YAW,
    ],
    dtype=np.float32,
)

POSE_HIGH = np.array(
    [
        MAX_RACKET_X, MAX_RACKET_Y, MAX_RACKET_Z,
        MAX_RACKET_ROLL, MAX_RACKET_PITCH, MAX_RACKET_YAW,
    ],
    dtype=np.float32,
)


def _find_project_root(start: Path) -> Path:
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "models_mujoco").is_dir() and (candidate / "ping_pong_mujoco").is_dir():
            return candidate
    return Path(__file__).resolve().parents[4]


PROJECT_ROOT = _find_project_root(Path(__file__).resolve())


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _as_vector(value, size: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32).reshape(size)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values: {arr}")
    return arr


def _state_from_ros(ros, action_mode: str) -> np.ndarray:
    obs_dim = OBS_DIM[action_mode]
    state = ros.get_full_state(include_joints=(action_mode == "joints"))
    state = _as_vector(state, obs_dim, "observation")
    return state


def _action_from_policy(model, normalize: Callable[[np.ndarray], np.ndarray], state: np.ndarray) -> np.ndarray:
    obs = normalize(state)
    action, _ = model.predict(obs, deterministic=True)
    return np.clip(_as_vector(action, ACTION_DIM, "policy action"), -1.0, 1.0)


def _cartesian_target(current_pose: np.ndarray, action: np.ndarray) -> np.ndarray:
    current_pose = _as_vector(current_pose, 6, "current racket pose")
    action = np.clip(_as_vector(action, ACTION_DIM, "cartesian action"), -1.0, 1.0)

    delta = np.array(
        [
            action[0] * CART_DELTA_POS,
            action[1] * CART_DELTA_POS,
            action[2] * CART_DELTA_POS,
            action[3] * CART_DELTA_ROT,
            action[4] * CART_DELTA_ROT,
            action[5] * CART_DELTA_ROT,
        ],
        dtype=np.float32,
    )

    target = current_pose + delta
    target[3:6] = _wrap_pi(target[3:6])
    return np.clip(target, POSE_LOW, POSE_HIGH).astype(np.float32)


def _model_zip_path(model_path: str) -> Path:
    path = Path(model_path)
    return path if path.suffix == ".zip" else path.with_suffix(".zip")


def _model_run_dir(model_path: str) -> Path:
    path = Path(model_path)
    if path.suffix == ".zip":
        return path.parent
    if path.name in ("best_model", "latest_model"):
        return path.parent
    if path.is_dir():
        return path
    return path.parent


def _is_lfs_pointer(path: Path) -> bool:
    if not path.is_file():
        return False
    with open(path, "rb") as f:
        return f.read(len(GIT_LFS_POINTER_PREFIX)) == GIT_LFS_POINTER_PREFIX


def _assert_artifact(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} non trovato: {path}")
    if _is_lfs_pointer(path):
        raise RuntimeError(
            f"{description} è un pointer Git LFS, non il file reale: {path}\n"
            "Scarica gli artefatti con Git LFS e riprova."
        )


def _resolve_model_path(model_path: str) -> Path:
    zip_path = _model_zip_path(model_path)
    path = zip_path if zip_path.exists() else Path(model_path)
    _assert_artifact(path, "Modello SB3")
    return path


def _load_model(model_path: str):
    # Import Torch/SB3 before RosManager starts the ROS executor thread.
    from stable_baselines3 import DDPG, SAC

    load_path = str(_resolve_model_path(model_path))
    errors = []
    for cls in (SAC, DDPG):
        try:
            return cls.load(load_path)
        except Exception as exc:  # try next algorithm, then report both if needed
            errors.append(f"{cls.__name__}: {exc}")

    raise RuntimeError("Impossibile caricare il modello:\n" + "\n".join(errors))


def _load_normalizer(model_path: str, *, obs_dim: int, allow_raw_obs: bool):
    candidates = [
        _model_run_dir(model_path) / "vecnormalize.pkl",
        _model_run_dir(model_path).parent / "vecnormalize.pkl",
    ]
    path = next((p for p in candidates if p.exists()), None)

    if path is None:
        if allow_raw_obs:
            return lambda obs: _as_vector(obs, obs_dim, "raw observation"), "raw_obs"
        raise FileNotFoundError("vecnormalize.pkl non trovato nella cartella del modello.")

    _assert_artifact(path, "VecNormalize")

    import cloudpickle

    with open(path, "rb") as f:
        vec_norm = cloudpickle.load(f)

    mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
    var = np.asarray(vec_norm.obs_rms.var, dtype=np.float32)
    clip = float(getattr(vec_norm, "clip_obs", 10.0))

    if mean.shape != (obs_dim,):
        raise RuntimeError(f"VecNormalize incompatibile: {mean.shape}, atteso {(obs_dim,)}")

    def normalize(obs: np.ndarray) -> np.ndarray:
        obs = _as_vector(obs, obs_dim, "observation")
        return np.clip((obs - mean) / np.sqrt(var + 1e-8), -clip, clip).astype(np.float32)

    return normalize, str(path)


def _check_model(model, *, action_mode: str) -> None:
    expected_obs = (OBS_DIM[action_mode],)
    expected_act = (ACTION_DIM,)
    if tuple(model.observation_space.shape) != expected_obs:
        raise RuntimeError(
            f"Observation space incompatibile: {model.observation_space.shape}, atteso {expected_obs}"
        )
    if tuple(model.action_space.shape) != expected_act:
        raise RuntimeError(
            f"Action space incompatibile: {model.action_space.shape}, atteso {expected_act}"
        )


def _prepare_policy(*, use_policy: bool, model_path: str, action_mode: str, allow_raw_obs: bool):
    obs_dim = OBS_DIM[action_mode]
    if not use_policy:
        return None, lambda obs: _as_vector(obs, obs_dim, "observation"), "policy_disabled"

    model = _load_model(model_path)
    _check_model(model, action_mode=action_mode)
    normalize, normalizer_source = _load_normalizer(
        model_path,
        obs_dim=obs_dim,
        allow_raw_obs=allow_raw_obs,
    )
    return model, normalize, normalizer_source


def _send_action(ros, action_mode: str, state: np.ndarray, action: np.ndarray) -> None:
    if action_mode == "joints":
        ros.apply_joint_delta(action, delta_bound=JOINTS_DELTA_BOUND)
        return

    current_pose = state[6:12].copy()
    current_pose[3:6] = _wrap_pi(current_pose[3:6])
    ros.send_command(_cartesian_target(current_pose, action))


def run_eval(
    ros,
    *,
    model,
    normalize: Callable[[np.ndarray], np.ndarray],
    model_path: str,
    normalizer_source: str,
    n_episodes: int,
    control_dt: float,
    max_steps: int,
    use_policy: bool,
    action_mode: str,
    log_first_steps: int,
) -> None:
    log = ros.get_logger()
    zero_action = np.zeros(ACTION_DIM, dtype=np.float32)
    rewards = []

    ros.wait_for_simulation_manager(timeout=30.0)
    log.info(
        f"mode={action_mode} | policy={use_policy} | episodes={n_episodes} | "
        f"control_dt={control_dt:.3f}s | max_steps={max_steps}"
    )
    if use_policy:
        log.info(f"model={_resolve_model_path(model_path)}")
        log.info(f"normalizer={normalizer_source}")

    for ep in range(1, n_episodes + 1):
        ros.reset_episode()
        state = _state_from_ros(ros, action_mode)
        ep_reward = 0.0
        done = False

        for step in range(1, max_steps + 1):
            hit = bool(ros.get_racket_hit())
            action = zero_action if (hit or not use_policy) else _action_from_policy(model, normalize, state)

            _send_action(ros, action_mode, state, action)
            ros.step_simulation(control_dt)

            reward, done = ros.get_reward_and_done()
            ep_reward += float(reward)
            state = _state_from_ros(ros, action_mode)

            if step <= log_first_steps:
                log.info(
                    f"[ep={ep} step={step}] hit={int(hit)} "
                    f"reward={float(reward):+.3f} action={np.round(action, 3).tolist()}"
                )

            if done:
                break

        rewards.append(ep_reward)
        reason = ros.get_termination_reason() if done and hasattr(ros, "get_termination_reason") else "TIMEOUT"
        log.info(
            f"[EP {ep:3d}/{n_episodes}] reward={ep_reward:+8.2f} | "
            f"steps={step:3d} | {reason[:80]}"
        )

    log.info(
        f"Reward media={np.mean(rewards):+.2f} std={np.std(rewards):.2f} "
        f"min={np.min(rewards):+.2f} max={np.max(rewards):+.2f}"
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="ROS/Gazebo real-time runner")
    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models_mujoco" / "sac_joints2" / "best_model"),
        help="Percorso modello SB3, con o senza .zip.",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=120)
    parser.add_argument("--use-policy", action="store_true")
    parser.add_argument("--action-mode", choices=["joints", "cartesian"], default="joints")
    parser.add_argument("--allow-raw-obs", action="store_true")
    parser.add_argument("--log-first-steps", type=int, default=0)

    # Legacy arguments kept for old run_sim.sh compatibility.
    # Tracking/freezing are handled inside RosInterface and SimulationManager.
    parser.add_argument("--track-pos-tol", type=float, default=None)
    parser.add_argument("--track-rot-tol", type=float, default=None)
    parser.add_argument("--no-freeze-after-hit", action="store_true")
    return parser.parse_args()


def main():
    args = _parse_args()

    if args.episodes <= 0 or args.max_steps <= 0 or args.control_dt <= 0.0:
        raise ValueError("episodes, max-steps e control-dt devono essere positivi")

    model, normalize, normalizer_source = _prepare_policy(
        use_policy=args.use_policy,
        model_path=args.model,
        action_mode=args.action_mode,
        allow_raw_obs=args.allow_raw_obs,
    )

    # Import after SB3/Torch load: RosManager starts a ROS executor thread.
    from pp_proj.rl_agent.ros_manager import RosManager

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        run_eval(
            ros,
            model=model,
            normalize=normalize,
            model_path=args.model,
            normalizer_source=normalizer_source,
            n_episodes=args.episodes,
            control_dt=args.control_dt,
            max_steps=args.max_steps,
            use_policy=args.use_policy,
            action_mode=args.action_mode,
            log_first_steps=args.log_first_steps,
        )
    finally:
        ros_manager.close()


if __name__ == "__main__":
    main()