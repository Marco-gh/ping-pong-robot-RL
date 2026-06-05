"""
main.py - ROS/Gazebo real-time runner

Punto importante:
    RosManager avvia RosInterface e il suo executor in un thread separato.
    Per evitare race condition tra callback ROS/SciPy e import di torch,
    questo file carica Stable-Baselines3 / Torch PRIMA di creare RosManager.

Modalità:
    - default: hold test, action=zeros;
    - --use-policy: usa il modello RL applicando i delta alla posa corrente,
      come nel training MuJoCo.

Comandi consigliati:
    ./run_sim.sh --episodes 3

    ./run_sim.sh --episodes 3 --use-policy --action-scale 1.0 --action-alpha 1.0

Di default il runner rispetta il contratto MuJoCo della policy: tutte le 6 action
vengono applicate senza smoothing extra. Per test conservativi Gazebo-only:
    ./run_sim.sh --episodes 3 --use-policy --freeze-orientation-actions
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


OBS_DIM = 18
ACTION_DIM = 6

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


def _action_to_delta(action: np.ndarray, action_scale: float) -> np.ndarray:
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

    return float(action_scale) * delta


def _apply_delta_to_target(
    target_pose: np.ndarray,
    action: np.ndarray,
    action_scale: float,
    *,
    preserve_orientation: bool = False,
) -> np.ndarray:
    target_pose = np.asarray(target_pose, dtype=np.float32).reshape(6)

    next_target = target_pose + _action_to_delta(action, action_scale)
    next_target[3:6] = _wrap_pi(next_target[3:6])

    if preserve_orientation:
        next_target[:3] = np.clip(next_target[:3], POSE_LOW[:3], POSE_HIGH[:3])
        next_target[3:6] = target_pose[3:6]
        return next_target.astype(np.float32)

    return np.clip(next_target, POSE_LOW, POSE_HIGH).astype(np.float32)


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
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    run_dir = _model_run_dir(model_path)

    candidates = [
        run_dir / "vecnormalize.pkl",
        run_dir.parent / "vecnormalize.pkl",
    ]

    vec_norm_path = next((p for p in candidates if p.exists()), None)

    if vec_norm_path is None:
        if allow_raw_obs:
            return lambda obs: np.asarray(obs, dtype=np.float32).reshape(OBS_DIM), "raw_obs"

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

    if obs_mean.shape[0] != OBS_DIM:
        raise RuntimeError(
            f"VecNormalize incompatibile: obs_dim={obs_mean.shape[0]}, atteso {OBS_DIM}."
        )

    def normalize(obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
        obs_norm = (obs - obs_mean) / np.sqrt(obs_var + 1e-8)
        return np.clip(obs_norm, -clip_obs, clip_obs).astype(np.float32)

    return normalize, str(vec_norm_path)


def _check_model(model) -> None:
    obs_shape = tuple(model.observation_space.shape)
    act_shape = tuple(model.action_space.shape)

    if obs_shape != (OBS_DIM,):
        raise RuntimeError(
            f"Modello non cartesian: observation_space={obs_shape}, atteso {(OBS_DIM,)}."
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
):
    """
    Tutta la roba che può importare torch viene fatta qui,
    prima di creare RosManager e prima che parta il thread ROS.
    """
    if not use_policy:
        normalize = lambda obs: np.asarray(obs, dtype=np.float32).reshape(OBS_DIM)
        return None, normalize, "policy_disabled"

    model = _load_model(model_path)
    _check_model(model)

    normalize, norm_source = _load_normalizer(
        model_path,
        allow_raw_obs=allow_raw_obs,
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
    action_scale: float,
    action_alpha: float,
    track_pos_tol: float,
    track_rot_tol: float,
    freeze_orientation_actions: bool,
    freeze_after_hit: bool,
):
    log = ros.get_logger()

    log.info("Attendo SimulationManager...")
    ros.wait_for_simulation_manager(timeout=30.0)
    log.info("SimulationManager pronto.")

    if use_policy:
        log.info(f"Project root: {PROJECT_ROOT}")
        log.info(f"Modello cartesian richiesto: {model_path}")
        log.info(f"Modello SB3 reale: {_resolve_model_load_path(model_path)}")
        log.info(f"Normalizer: {normalizer_source}")
        log.warning("MODALITÀ POLICY: delta applicati alla posa corrente + send_command attivo.")
    else:
        log.warning("MODALITÀ HOLD TEST: action=zeros, send_command attivo.")

    log.info(
        f"episodes={n_episodes} | control_dt={control_dt:.3f}s | max_steps={max_steps} | "
        f"action_scale={action_scale:.3f} | action_alpha={action_alpha:.3f} | "
        f"track_pos_tol={track_pos_tol:.3f} | track_rot_tol={track_rot_tol:.3f} | "
        f"freeze_orientation_actions={freeze_orientation_actions} | "
        f"freeze_after_hit={freeze_after_hit}"
    )

    if use_policy:
        contract_warnings = []
        if abs(float(action_scale) - 1.0) > 1e-6:
            contract_warnings.append(f"action_scale={action_scale:.3f} invece di 1.000")
        if abs(float(action_alpha) - 1.0) > 1e-6:
            contract_warnings.append(f"action_alpha={action_alpha:.3f} invece di 1.000")
        if freeze_orientation_actions:
            contract_warnings.append("orientamento policy bloccato")

        if contract_warnings:
            log.warning(
                "La modalità corrente altera il contratto MuJoCo della policy: "
                + "; ".join(contract_warnings)
            )
        else:
            log.info(
                "Contratto MuJoCo policy rispettato: action_scale=1, "
                "action_alpha=1, orientamento abilitato."
            )

    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    diag_path = log_dir / "diag_obs_actions.log"

    rewards: list[float] = []

    with open(diag_path, "w", buffering=1) as diag:
        diag.write(
            "# main.py: delta applicato alla posa corrente, come nel training MuJoCo.\n"
            "# tracking_ok e' diagnostico: non blocca l'aggiornamento del target.\n"
            "# [ep step] | hit freeze target_updated tracking_ok "
            "| sim_time t_ep track_pos_err track_rot_err "
            "| ball vel current_pose pose_err "
            "| action_raw action_cmd target_cmd "
            "| sent_j act_j err_after_sent reward done\n\n"
        )

        for ep in range(n_episodes):
            ros.reset_episode()
            ros.step_simulation(control_dt)

            raw_state = ros.get_full_state()
            if raw_state.shape[0] != OBS_DIM:
                raise RuntimeError(
                    f"get_full_state() ha dimensione {raw_state.shape[0]}, attesa {OBS_DIM}."
                )
            ep_start_sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")

            obs = normalize(raw_state)

            target_pose_cmd = raw_state[6:12].astype(np.float32).copy()
            target_pose_cmd[3:6] = _wrap_pi(target_pose_cmd[3:6])
            if freeze_orientation_actions:
                target_pose_cmd[:3] = np.clip(
                    target_pose_cmd[:3],
                    POSE_LOW[:3],
                    POSE_HIGH[:3],
                )
            else:
                target_pose_cmd = np.clip(target_pose_cmd, POSE_LOW, POSE_HIGH)
            target_pose_cmd = target_pose_cmd.astype(np.float32)

            filtered_action = np.zeros(ACTION_DIM, dtype=np.float32)

            # Svuota eventuale StepInfo terminale rimasto dal reset precedente.
            _, _ = ros.get_reward_and_done()

            ep_reward = 0.0
            reason = ""

            log.info(f"[EP {ep + 1}] target iniziale = {np.round(target_pose_cmd, 4).tolist()}")

            for step in range(max_steps):
                current_pose = raw_state[6:12].astype(np.float32).copy()
                current_pose[3:6] = _wrap_pi(current_pose[3:6])

                track_pos_err, track_rot_err, pose_err = _tracking_error(
                    current_pose,
                    target_pose_cmd,
                )

                if freeze_orientation_actions:
                    tracking_ok = track_pos_err <= track_pos_tol
                else:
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

                    alpha = float(np.clip(action_alpha, 0.0, 1.0))
                    filtered_action = (
                        (1.0 - alpha) * filtered_action
                        + alpha * action_raw
                    ).astype(np.float32)

                    candidate_action = filtered_action.copy()

                    if freeze_orientation_actions:
                        candidate_action[3:] = 0.0

                    action_cmd = candidate_action
                    target_pose_cmd = _apply_delta_to_target(
                        current_pose,
                        action_cmd,
                        action_scale,
                        preserve_orientation=freeze_orientation_actions,
                    )
                    target_updated = True

                ros.send_command(target_pose_cmd)
                sent_joints = ros.get_last_sent_joints()

                ros.step_simulation(control_dt)

                raw_state = ros.get_full_state()
                sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")
                if np.isfinite(sim_time) and np.isfinite(ep_start_sim_time):
                    ep_sim_time = sim_time - ep_start_sim_time
                else:
                    ep_sim_time = float("nan")
                obs = normalize(raw_state)

                reward, done = ros.get_reward_and_done()
                ep_reward += float(reward)

                actual_joints, joints_ok = ros.get_actual_joints()
                if not joints_ok:
                    actual_joints = np.full(6, np.nan, dtype=np.float32)

                if np.all(np.isfinite(actual_joints)) and np.all(np.isfinite(sent_joints)):
                    err_after_sent = _wrap_pi(actual_joints - sent_joints).astype(np.float32)
                else:
                    err_after_sent = np.full(6, np.nan, dtype=np.float32)

                diag.write(
                    f"[ep={ep + 1:03d} step={step + 1:03d}]"
                    f" | hit={int(racket_hit)} freeze={int(freeze_now)}"
                    f" target_updated={int(target_updated)} tracking_ok={int(tracking_ok)}"
                    f" | sim_time={sim_time:.5f} t_ep={ep_sim_time:.5f}"
                    f" | track_pos_err={track_pos_err:.5f} track_rot_err={track_rot_err:.5f}"
                    f" | ball={_fmt(raw_state[0:3])} vel={_fmt(raw_state[3:6])}"
                    f" | current_pose={_fmt(current_pose)}"
                    f" | pose_err={_fmt(pose_err)}"
                    f" | action_raw={_fmt(action_raw)}"
                    f" | action_cmd={_fmt(action_cmd)}"
                    f" | target_cmd={_fmt(target_pose_cmd)}"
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
                        f"action_cmd={np.round(action_cmd, 3).tolist()}"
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
        default=str(PROJECT_ROOT / "models_mujoco" / "sac_cartesian5" / "best_model"),
        help="Percorso del modello cartesian, con o senza .zip.",
    )

    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument("--max-steps", type=int, default=80)

    parser.add_argument("--use-policy", action="store_true")
    parser.add_argument("--action-scale", type=float, default=1.0)
    parser.add_argument("--action-alpha", type=float, default=1.0)

    parser.add_argument("--track-pos-tol", type=float, default=0.030)
    parser.add_argument("--track-rot-tol", type=float, default=0.080)

    parser.add_argument(
        "--freeze-orientation-actions",
        action="store_true",
        help="Blocca roll/pitch/yaw della policy. Utile solo per test diagnostici Gazebo.",
    )
    parser.add_argument(
        "--allow-orientation-actions",
        action="store_true",
        help="Compatibilità: ora l'orientamento è già abilitato di default.",
    )

    parser.add_argument("--allow-raw-obs", action="store_true")
    parser.add_argument("--no-freeze-after-hit", action="store_true")

    args = parser.parse_args()

    # IMPORTANTISSIMO:
    # carichiamo modello e VecNormalize PRIMA di creare RosManager.
    model, normalize, normalizer_source = _prepare_policy_before_ros(
        use_policy=args.use_policy,
        model_path=args.model,
        allow_raw_obs=args.allow_raw_obs,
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
            action_scale=args.action_scale,
            action_alpha=args.action_alpha,
            track_pos_tol=args.track_pos_tol,
            track_rot_tol=args.track_rot_tol,
            freeze_orientation_actions=args.freeze_orientation_actions,
            freeze_after_hit=not args.no_freeze_after_hit,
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
