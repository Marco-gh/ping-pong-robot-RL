"""
main.py - ROS/Gazebo real-time runner

Punto importante:
    RosManager avvia RosInterface e il suo executor in un thread separato.
    Per evitare race condition tra callback ROS/SciPy e import di torch,
    questo file carica Stable-Baselines3 / Torch PRIMA di creare RosManager.

Modalità:
    - default: hold test, action=zeros;
    - --use-policy --action-mode cartesian: applica i delta alla posa corrente,
      poi usa IK, come nel training MuJoCo cartesian;
    - --use-policy --action-mode joints: applica i delta direttamente ai target
      joint correnti, come nel training MuJoCo joints.

Comandi consigliati:
    ./run_sim.sh --episodes 3

Il runner rispetta il contratto MuJoCo della policy: tutte le 6 action vengono
applicate senza scaling/smoothing extra e l'orientamento e' sempre abilitato.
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


OBS_DIM_BASE = 18
OBS_DIM_JOINTS = 24
ACTION_DIM = 6
JOINTS_DELTA_BOUND = 0.2

GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"


def _find_project_root(start: Path) -> Path:
    """
    Trova la root del repo senza dipendere dalla profondità del package.
    In debug questo file può arrivare da src/, build/ o install/.
    """
    start = start.resolve()
    for candidate in [start, *start.parents]:
        if (
            (candidate / "models_mujoco").is_dir()
            and (candidate / "ping_pong_mujoco").is_dir()
        ):
            return candidate

    # Fallback conservativo per il layout sorgente corrente.
    return Path(__file__).resolve().parents[4]


PROJECT_ROOT = _find_project_root(Path(__file__).resolve())

# Stessi delta del training cartesian MuJoCo.
CART_DELTA_POS = 0.14
CART_DELTA_ROT = 0.20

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


def _fmt(arr, precision: int = 4) -> str:
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{x:+.{precision}f}" for x in arr) + "]"


def _wrap_pi(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _pose_error(current_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    current_pose = np.asarray(current_pose, dtype=np.float32).reshape(6)
    target_pose = np.asarray(target_pose, dtype=np.float32).reshape(6)

    err = current_pose - target_pose
    err[3:6] = _wrap_pi(err[3:6])
    return err.astype(np.float32)


def _tracking_error(current_pose: np.ndarray, target_pose: np.ndarray) -> tuple[float, float, np.ndarray]:
    err = _pose_error(current_pose, target_pose)
    pos_err = float(np.linalg.norm(err[:3]))
    rot_err = float(np.linalg.norm(err[3:6]))
    return pos_err, rot_err, err


def _action_to_delta(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).reshape(ACTION_DIM)
    action = np.clip(action, -1.0, 1.0)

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

    return delta


def _apply_delta_to_target(
    target_pose: np.ndarray,
    action: np.ndarray,
) -> np.ndarray:
    target_pose = np.asarray(target_pose, dtype=np.float32).reshape(6)

    next_target = target_pose + _action_to_delta(action)
    next_target[3:6] = _wrap_pi(next_target[3:6])

    return np.clip(next_target, POSE_LOW, POSE_HIGH).astype(np.float32)


def _obs_dim_for_action_mode(action_mode: str) -> int:
    if action_mode == "joints":
        return OBS_DIM_JOINTS
    if action_mode == "cartesian":
        return OBS_DIM_BASE
    raise ValueError(f"action_mode non valida: {action_mode!r}")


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
    if not path.exists() or not path.is_file():
        return False

    with open(path, "rb") as f:
        return f.read(len(GIT_LFS_POINTER_PREFIX)) == GIT_LFS_POINTER_PREFIX


def _assert_real_artifact(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} non trovato: {path}")

    if _is_lfs_pointer(path):
        raise RuntimeError(
            f"{description} è un pointer Git LFS, non il file reale: {path}\n"
            "Installa Git LFS e scarica gli artefatti, per esempio:\n"
            "  sudo apt install git-lfs\n"
            "  git lfs install\n"
            "  git lfs pull\n"
            "Poi verifica che `head -n 1 <file>` non inizi con "
            "`version https://git-lfs.github.com/spec/v1`."
        )


def _resolve_model_load_path(model_path: str) -> Path:
    zip_path = _model_zip_path(model_path)
    path = zip_path if zip_path.exists() else Path(model_path)
    _assert_real_artifact(path, "Modello SB3")
    return path


def _load_model(model_path: str):
    """
    Carica SB3/Torch. Questa funzione deve essere chiamata PRIMA di creare RosManager,
    perché RosManager avvia un thread ROS che usa callback con SciPy.
    """
    from stable_baselines3 import DDPG, SAC

    load_target = str(_resolve_model_load_path(model_path))

    try:
        return DDPG.load(load_target)
    except Exception:
        return SAC.load(load_target)


def _load_normalizer(
    model_path: str,
    *,
    allow_raw_obs: bool,
    obs_dim: int,
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    run_dir = _model_run_dir(model_path)

    candidates = [
        run_dir / "vecnormalize.pkl",
        run_dir.parent / "vecnormalize.pkl",
    ]

    vec_norm_path = next((p for p in candidates if p.exists()), None)

    if vec_norm_path is None:
        if allow_raw_obs:
            return lambda obs: np.asarray(obs, dtype=np.float32).reshape(obs_dim), "raw_obs"

        raise RuntimeError(
            "vecnormalize.pkl mancante. Usa la run folder del modello, per esempio "
            "models_mujoco/cartesian5/best_model con vecnormalize.pkl nella stessa cartella."
        )

    _assert_real_artifact(vec_norm_path, "VecNormalize")

    import cloudpickle

    with open(vec_norm_path, "rb") as f:
        vec_norm = cloudpickle.load(f)

    obs_mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
    obs_var = np.asarray(vec_norm.obs_rms.var, dtype=np.float32)
    clip_obs = float(getattr(vec_norm, "clip_obs", 10.0))

    if obs_mean.shape[0] != obs_dim:
        raise RuntimeError(
            f"VecNormalize incompatibile: obs_dim={obs_mean.shape[0]}, atteso {obs_dim}."
        )

    def normalize(obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(obs_dim)
        obs_norm = (obs - obs_mean) / np.sqrt(obs_var + 1e-8)
        return np.clip(obs_norm, -clip_obs, clip_obs).astype(np.float32)

    return normalize, str(vec_norm_path)


def _check_model(model, *, obs_dim: int, action_mode: str) -> None:
    obs_shape = tuple(model.observation_space.shape)
    act_shape = tuple(model.action_space.shape)

    if obs_shape != (obs_dim,):
        raise RuntimeError(
            f"Modello non {action_mode}: observation_space={obs_shape}, atteso {(obs_dim,)}."
        )

    if act_shape != (ACTION_DIM,):
        raise RuntimeError(
            f"Action space incompatibile: action_space={act_shape}, atteso {(ACTION_DIM,)}."
        )


def _prepare_policy_before_ros(
    *,
    use_policy: bool,
    model_path: str,
    allow_raw_obs: bool,
    action_mode: str,
):
    """
    Tutta la roba che può importare torch viene fatta qui,
    prima di creare RosManager e prima che parta il thread ROS.
    """
    obs_dim = _obs_dim_for_action_mode(action_mode)

    if not use_policy:
        normalize = lambda obs: np.asarray(obs, dtype=np.float32).reshape(obs_dim)
        return None, normalize, "policy_disabled"

    model = _load_model(model_path)
    _check_model(model, obs_dim=obs_dim, action_mode=action_mode)

    normalize, norm_source = _load_normalizer(
        model_path,
        allow_raw_obs=allow_raw_obs,
        obs_dim=obs_dim,
    )

    return model, normalize, norm_source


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
    track_pos_tol: float,
    track_rot_tol: float,
    freeze_after_hit: bool,
    action_mode: str,
):
    log = ros.get_logger()
    obs_dim = _obs_dim_for_action_mode(action_mode)
    joints_mode = action_mode == "joints"

    log.info("Attendo SimulationManager...")
    ros.wait_for_simulation_manager(timeout=30.0)
    log.info("SimulationManager pronto.")

    if use_policy:
        log.info(f"Project root: {PROJECT_ROOT}")
        log.info(f"Action mode: {action_mode}")
        log.info(f"Modello richiesto: {model_path}")
        log.info(f"Modello SB3 reale: {_resolve_model_load_path(model_path)}")
        log.info(f"Normalizer: {normalizer_source}")
        if joints_mode:
            log.warning("MODALITÀ POLICY JOINTS: delta applicati direttamente ai target joint.")
        else:
            log.warning("MODALITÀ POLICY CARTESIAN: delta applicati alla posa corrente + IK.")
    else:
        log.warning(f"MODALITÀ HOLD TEST {action_mode}: action=zeros, send_command attivo.")

    log.info(
        f"episodes={n_episodes} | control_dt={control_dt:.3f}s | max_steps={max_steps} | "
        f"track_pos_tol={track_pos_tol:.3f} | track_rot_tol={track_rot_tol:.3f} | "
        f"freeze_after_hit={freeze_after_hit}"
    )

    if use_policy:
        log.info(
            "Contratto osservazione/action MuJoCo rispettato: delta originali, "
            "nessun filtro sulle action, orientamento sempre abilitato. "
            "Gazebo resta in real-time, senza stepping lockstep."
        )

    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    diag_path = log_dir / "diag_obs_actions.log"

    rewards: list[float] = []

    with open(diag_path, "w", buffering=1) as diag:
        diag.write(
            f"# main.py: action_mode={action_mode}, obs_dim={obs_dim}.\n"
            "# Gazebo real-time: nessun multi_step/lockstep comandato dalla policy; "
            "start_episode sblocca il lancio dopo il primo comando.\n"
            "# cartesian: delta su posa corrente + IK; joints: delta su target joint corrente.\n"
            "# tracking_ok e' diagnostico: non blocca l'aggiornamento del target.\n"
            "# [ep step] | hit freeze target_updated tracking_ok "
            "| sim_time dt_step t_ep track_pos_err track_rot_err "
            "| ball vel current_pose pose_err obs_joints "
            "| action_raw action_cmd target_cmd "
            "| sent_j act_j err_after_sent reward done\n\n"
        )

        for ep in range(n_episodes):
            ros.reset_episode()

            raw_state = ros.get_full_state(include_joints=joints_mode)
            if raw_state.shape[0] != obs_dim:
                raise RuntimeError(
                    f"get_full_state() ha dimensione {raw_state.shape[0]}, attesa {obs_dim}."
                )
            ep_start_sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")
            prev_sim_time = ep_start_sim_time

            obs = normalize(raw_state)

            target_pose_cmd = raw_state[6:12].astype(np.float32).copy()
            target_pose_cmd[3:6] = _wrap_pi(target_pose_cmd[3:6])
            target_pose_cmd = np.clip(target_pose_cmd, POSE_LOW, POSE_HIGH).astype(np.float32)
            target_joints_cmd = ros.get_last_sent_joints()

            # Svuota eventuale StepInfo terminale rimasto dal reset precedente.
            _, _ = ros.get_reward_and_done()

            ep_reward = 0.0
            reason = ""

            if joints_mode:
                log.info(f"[EP {ep + 1}] target joint iniziale = {np.round(target_joints_cmd, 4).tolist()}")
            else:
                log.info(f"[EP {ep + 1}] target posa iniziale = {np.round(target_pose_cmd, 4).tolist()}")

            for step in range(max_steps):
                current_pose = raw_state[6:12].astype(np.float32).copy()
                current_pose[3:6] = _wrap_pi(current_pose[3:6])
                if joints_mode:
                    target_pose_cmd = current_pose.copy()

                track_pos_err, track_rot_err, pose_err = _tracking_error(
                    current_pose,
                    target_pose_cmd,
                )

                tracking_ok = (
                    track_pos_err <= track_pos_tol
                    and track_rot_err <= track_rot_tol
                )

                racket_hit = bool(ros.get_racket_hit()) if hasattr(ros, "get_racket_hit") else False
                freeze_now = freeze_after_hit and racket_hit

                if freeze_now:
                    action_raw = np.zeros(ACTION_DIM, dtype=np.float32)
                    action_cmd = np.zeros(ACTION_DIM, dtype=np.float32)
                    target_updated = False
                else:
                    if use_policy:
                        action_raw, _ = model.predict(obs, deterministic=True)
                        action_raw = np.asarray(action_raw, dtype=np.float32).reshape(ACTION_DIM)
                        action_raw = np.clip(action_raw, -1.0, 1.0)
                    else:
                        action_raw = np.zeros(ACTION_DIM, dtype=np.float32)

                    action_cmd = action_raw
                    if joints_mode:
                        target_joints_cmd = ros.apply_joint_delta(
                            action_cmd,
                            delta_bound=JOINTS_DELTA_BOUND,
                        )
                    else:
                        target_pose_cmd = _apply_delta_to_target(
                            current_pose,
                            action_cmd,
                        )
                    target_updated = True

                if freeze_now:
                    if joints_mode:
                        target_joints_cmd = ros.apply_joint_delta(
                            action_cmd,
                            delta_bound=JOINTS_DELTA_BOUND,
                        )
                    else:
                        ros.send_command(target_pose_cmd)
                elif not joints_mode:
                    ros.send_command(target_pose_cmd)
                sent_joints = ros.get_last_sent_joints()
                if joints_mode:
                    target_joints_cmd = sent_joints.copy()

                ros.step_simulation(control_dt)

                raw_state = ros.get_full_state(include_joints=joints_mode)
                sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")
                if np.isfinite(sim_time) and np.isfinite(ep_start_sim_time):
                    ep_sim_time = sim_time - ep_start_sim_time
                else:
                    ep_sim_time = float("nan")
                if np.isfinite(sim_time) and np.isfinite(prev_sim_time):
                    dt_step = sim_time - prev_sim_time
                else:
                    dt_step = float("nan")
                prev_sim_time = sim_time
                obs = normalize(raw_state)

                reward, done = ros.get_reward_and_done()
                ep_reward += float(reward)

                actual_joints, joints_ok = ros.get_actual_joints()
                if not joints_ok:
                    actual_joints = np.full(6, np.nan, dtype=np.float32)
                obs_joints = raw_state[18:24] if joints_mode else np.full(6, np.nan, dtype=np.float32)

                if np.all(np.isfinite(actual_joints)) and np.all(np.isfinite(sent_joints)):
                    err_after_sent = _wrap_pi(actual_joints - sent_joints).astype(np.float32)
                else:
                    err_after_sent = np.full(6, np.nan, dtype=np.float32)

                diag.write(
                    f"[ep={ep + 1:03d} step={step + 1:03d}]"
                    f" | hit={int(racket_hit)} freeze={int(freeze_now)}"
                    f" target_updated={int(target_updated)} tracking_ok={int(tracking_ok)}"
                    f" | sim_time={sim_time:.5f} dt_step={dt_step:.5f} t_ep={ep_sim_time:.5f}"
                    f" | track_pos_err={track_pos_err:.5f} track_rot_err={track_rot_err:.5f}"
                    f" | ball={_fmt(raw_state[0:3])} vel={_fmt(raw_state[3:6])}"
                    f" | current_pose={_fmt(current_pose)}"
                    f" | pose_err={_fmt(pose_err)}"
                    f" | obs_joints={_fmt(obs_joints)}"
                    f" | action_raw={_fmt(action_raw)}"
                    f" | action_cmd={_fmt(action_cmd)}"
                    f" | target_cmd={_fmt(target_joints_cmd if joints_mode else target_pose_cmd)}"
                    f" | sent_j={_fmt(sent_joints)}"
                    f" | act_j={_fmt(actual_joints)}"
                    f" | err_after_sent={_fmt(err_after_sent)}"
                    f" | reward={float(reward):+.4f} done={int(done)}\n"
                )

                if step < 5:
                    log.info(
                        f"[ep={ep + 1} step={step + 1}] "
                        f"upd={int(target_updated)} "
                        f"pos_err={track_pos_err:.4f} rot_err={track_rot_err:.4f} "
                        f"action_raw={np.round(action_raw, 3).tolist()} "
                        f"action_cmd={np.round(action_cmd, 3).tolist()} "
                        f"target={'joints' if joints_mode else 'pose'}="
                        f"{np.round(target_joints_cmd if joints_mode else target_pose_cmd, 3).tolist()}"
                    )

                if done:
                    reason = getattr(ros, "_last_termination_reason", "")
                    break

            rewards.append(ep_reward)

            log.info(
                f"[EP {ep + 1:3d}/{n_episodes}] "
                f"reward={ep_reward:+8.2f} | steps={step + 1:3d} | "
                f"{'✗ ' + (reason[:48] if reason else 'TIMEOUT')}"
            )

    log.info("=" * 72)

    if rewards:
        log.info(f"Reward media:   {np.mean(rewards):+.2f} ± {np.std(rewards):.2f}")
        log.info(f"Reward min/max: {np.min(rewards):+.2f} / {np.max(rewards):+.2f}")

    log.info(f"Log diagnostico salvato in: {diag_path}")


def main():
    parser = argparse.ArgumentParser(description="ROS/Gazebo real-time policy runner")

    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models_mujoco" / "sac_joints2" / "latest_model"),
        help="Percorso del modello, con o senza .zip.",
    )

    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=80)

    parser.add_argument("--use-policy", action="store_true")
    parser.add_argument(
        "--action-mode",
        choices=["cartesian", "joints"],
        default="joints",
        help="Contratto della policy MuJoCo da replicare in Gazebo.",
    )

    parser.add_argument("--track-pos-tol", type=float, default=0.030)
    parser.add_argument("--track-rot-tol", type=float, default=0.080)

    parser.add_argument("--allow-raw-obs", action="store_true")
    parser.add_argument("--no-freeze-after-hit", action="store_true")

    args = parser.parse_args()

    # IMPORTANTISSIMO:
    # carichiamo modello e VecNormalize PRIMA di creare RosManager.
    model, normalize, normalizer_source = _prepare_policy_before_ros(
        use_policy=args.use_policy,
        model_path=args.model,
        allow_raw_obs=args.allow_raw_obs,
        action_mode=args.action_mode,
    )

    # Import e creazione RosManager DOPO il caricamento policy.
    # RosManager avvia un thread rclpy executor; così evitiamo race con torch import.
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
            track_pos_tol=args.track_pos_tol,
            track_rot_tol=args.track_rot_tol,
            freeze_after_hit=not args.no_freeze_after_hit,
            action_mode=args.action_mode,
        )
    except KeyboardInterrupt:
        ros.get_logger().info("Interrotto.")
    except Exception as exc:
        ros.get_logger().error(f"Errore: {exc}")
        raise
    finally:
        ros_manager.close()


if __name__ == "__main__":
    main()
