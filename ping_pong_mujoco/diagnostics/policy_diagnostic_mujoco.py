"""
policy_diagnostic_mujoco.py

Diagnostica nativa MuJoCo per capire se la policy cartesian satura
anche nel suo ambiente di training.

Cosa stampa/logga:
  - obs_raw: osservazione MuJoCo non normalizzata
  - obs_norm: osservazione dopo VecNormalize
  - action_raw: output model.predict(obs_norm)
  - qpos/ctrl joint
  - reward/done/info principali
  - saturazione: quante componenti action sono vicine a ±1

Uso consigliato dalla root del progetto:

    python3 policy_diagnostic_mujoco.py \
        --model models_mujoco/cartesian5/best_model \
        --episodes 3 \
        --steps 80

Con render:

    python3 policy_diagnostic_mujoco.py \
        --model models_mujoco/cartesian5/best_model \
        --episodes 1 \
        --steps 200 \
        --render

Log:
    doc/generated/diagnostics/policy_diag_cartesian5.log

Interpretazione rapida:
  - se action_raw sta quasi sempre a ±1 anche qui, il modello è saturo/collassato già in MuJoCo;
  - se qui action_raw è variabile ma in Gazebo satura, il problema è nel mapping osservazioni Gazebo -> policy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
GIT_LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OBS_NAMES = [
    "ball_x", "ball_y", "ball_z",
    "ball_vx", "ball_vy", "ball_vz",
    "racket_x", "racket_y", "racket_z",
    "racket_roll", "racket_pitch", "racket_yaw",
    "racket_vx", "racket_vy", "racket_vz",
    "racket_wx", "racket_wy", "racket_wz",
]

ACTION_NAMES = [
    "dx", "dy", "dz", "droll", "dpitch", "dyaw",
]


def generated_diagnostics_dir() -> Path:
    out_dir = PROJECT_ROOT / "doc" / "generated" / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def generated_diagnostics_path(path: str | Path) -> Path:
    out_path = Path(path)
    if out_path.is_absolute():
        return out_path
    return generated_diagnostics_dir() / out_path


def fmt(arr, precision=4) -> str:
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{x:+.{precision}f}" for x in arr) + "]"


def is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or not path.is_file():
        return False

    with open(path, "rb") as f:
        return f.read(len(GIT_LFS_POINTER_PREFIX)) == GIT_LFS_POINTER_PREFIX


def assert_real_artifact(path: Path, description: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{description} non trovato: {path}")

    if is_lfs_pointer(path):
        raise RuntimeError(
            f"{description} è un pointer Git LFS, non il file reale: {path}. "
            "Esegui `git lfs pull` dopo aver installato Git LFS."
        )


def model_zip_path(model_path: str) -> Path:
    p = Path(model_path)
    return p if p.suffix == ".zip" else p.with_suffix(".zip")


def model_run_dir(model_path: str) -> Path:
    p = Path(model_path)
    if p.suffix == ".zip":
        return p.parent
    if p.name in ("best_model", "latest_model"):
        return p.parent
    if p.is_dir():
        return p
    return p.parent


def load_model(model_path: str):
    from stable_baselines3 import DDPG, SAC

    zip_path = model_zip_path(model_path)
    load_path = zip_path if zip_path.exists() else Path(model_path)
    assert_real_artifact(load_path, "Modello SB3")
    load_target = str(load_path)

    try:
        model = DDPG.load(load_target)
        algo = "DDPG"
    except Exception:
        model = SAC.load(load_target)
        algo = "SAC"

    return model, algo


def load_vecnormalize_stats(model_path: str):
    run_dir = model_run_dir(model_path)
    candidates = [
        run_dir / "vecnormalize.pkl",
        run_dir.parent / "vecnormalize.pkl",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError(
            f"vecnormalize.pkl non trovato vicino a {model_path}. "
            f"Cercati: {', '.join(str(p) for p in candidates)}"
        )

    assert_real_artifact(path, "VecNormalize")

    import cloudpickle

    with open(path, "rb") as f:
        vec_norm = cloudpickle.load(f)

    mean = np.asarray(vec_norm.obs_rms.mean, dtype=np.float32)
    var = np.asarray(vec_norm.obs_rms.var, dtype=np.float32)
    clip_obs = float(getattr(vec_norm, "clip_obs", 10.0))

    def normalize(obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32).reshape(mean.shape)
        obs_norm = (obs - mean) / np.sqrt(var + 1e-8)
        return np.clip(obs_norm, -clip_obs, clip_obs).astype(np.float32)

    return normalize, path, mean, var, clip_obs


def assert_model_artifacts(model_path: str) -> None:
    run_dir = model_run_dir(model_path)
    model_path_resolved = model_zip_path(model_path)
    if not model_path_resolved.exists():
        model_path_resolved = Path(model_path)

    assert_real_artifact(model_path_resolved, "Modello SB3")
    assert_real_artifact(run_dir / "vecnormalize.pkl", "VecNormalize")


def action_saturation(action: np.ndarray, threshold: float = 0.95):
    action = np.asarray(action, dtype=np.float32).reshape(-1)
    saturated = np.abs(action) >= threshold
    return int(np.sum(saturated)), float(np.mean(saturated)), saturated


def obs_outlier_report(obs_norm: np.ndarray, threshold: float = 3.0) -> str:
    obs_norm = np.asarray(obs_norm, dtype=np.float32).reshape(-1)
    idx = np.where(np.abs(obs_norm) >= threshold)[0]
    if len(idx) == 0:
        return "none"

    parts = []
    for i in idx:
        name = OBS_NAMES[i] if i < len(OBS_NAMES) else f"obs{i}"
        parts.append(f"{name}={obs_norm[i]:+.2f}")
    return ", ".join(parts)


def discover_models(models_dir: Path) -> list[Path]:
    models = []
    for run_dir in sorted(models_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        best = run_dir / "best_model.zip"
        latest = run_dir / "latest_model.zip"
        if best.exists():
            models.append(best.with_suffix(""))
        elif latest.exists():
            models.append(latest.with_suffix(""))
    return models


def diagnostic_one(args, model_path: str, *, log_path: Path | None = None, quiet: bool = False) -> dict:
    assert_model_artifacts(model_path)

    if getattr(args, "dr", False):
        from ping_pong_mujoco.envs.domain_randomization_v2 import PingPongEnvDR as EnvClass
    else:
        from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv as EnvClass

    model, algo = load_model(model_path)
    normalize, norm_path, obs_mean, obs_var, clip_obs = load_vecnormalize_stats(model_path)

    obs_shape = tuple(model.observation_space.shape)
    act_shape = tuple(model.action_space.shape)
    if obs_shape != (18,):
        raise RuntimeError(f"Modello non cartesian? observation_space={obs_shape}, atteso (18,).")
    if act_shape != (6,):
        raise RuntimeError(f"Action space incompatibile: {act_shape}, atteso (6,).")

    run_dir = model_run_dir(model_path)
    if log_path is None:
        log_path = generated_diagnostics_path(f"policy_diag_{run_dir.name}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    env = EnvClass(
        render_mode="human" if args.render else None,
        seed=args.seed,
        realtime_factor=1.0 if args.render else 0.0,
        action_mode="cartesian",
        difficulty=args.difficulty,
        control_freq_hz=50,
        sim_freq_hz=1000,
        max_episode_steps=500,
    )

    total_steps = 0
    total_sat_components = 0
    total_components = 0
    actions_all = []
    returns = []
    successes = 0

    with open(log_path, "w", buffering=1) as log:
        header = (
            f"# MuJoCo policy diagnostic\n"
            f"# model={model_path}\n"
            f"# algo={algo}\n"
            f"# vecnormalize={norm_path}\n"
            f"# clip_obs={clip_obs}\n"
            f"# difficulty={args.difficulty}\n"
            f"# render={args.render}\n"
            f"# columns: ep step sat_count sat_frac obs_outliers action raw_obs norm_obs qpos_joints ctrl reward done info\n\n"
        )
        log.write(header)
        if not quiet:
            print(header.strip())

        for ep in range(args.episodes):
            obs_raw, info = env.reset(seed=args.seed + ep)
            ep_return = 0.0

            if not quiet:
                print(f"\n=== EP {ep + 1}/{args.episodes} ===")

            for step in range(args.steps):
                obs_norm = normalize(obs_raw)
                action, _ = model.predict(obs_norm, deterministic=True)
                action = np.asarray(action, dtype=np.float32).reshape(6)

                sat_count, sat_frac, saturated_mask = action_saturation(action)
                total_sat_components += sat_count
                total_components += action.size
                total_steps += 1
                actions_all.append(action.copy())

                qpos_joints = env.data.qpos[7:13].copy()
                ctrl = env.data.ctrl.copy()

                obs_outliers = obs_outlier_report(obs_norm, threshold=3.0)

                obs_next, reward, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                ep_return += float(reward)

                log.write(
                    f"[ep={ep + 1:03d} step={step + 1:03d}]"
                    f" | sat_count={sat_count} sat_frac={sat_frac:.3f}"
                    f" | obs_outliers={obs_outliers}"
                    f" | action={fmt(action, 5)}"
                    f" | raw_obs={fmt(obs_raw, 5)}"
                    f" | norm_obs={fmt(obs_norm, 5)}"
                    f" | qpos_joints={fmt(qpos_joints, 5)}"
                    f" | ctrl_before={fmt(ctrl, 5)}"
                    f" | reward={float(reward):+.5f}"
                    f" done={int(done)}"
                    f" info_keys={sorted(list(info.keys()))}\n"
                )

                if not quiet and step < 20:
                    print(
                        f"step={step + 1:03d} "
                        f"sat={sat_count}/6 "
                        f"action={np.round(action, 3).tolist()} "
                        f"outliers={obs_outliers}"
                    )

                obs_raw = obs_next

                if done:
                    if info.get("success", False):
                        successes += 1
                    if not quiet:
                        print(
                            f"done at step={step + 1}, return={ep_return:+.2f}, "
                            f"success={info.get('success', False)}, info={info}"
                        )
                    break

            returns.append(ep_return)

        actions_all = np.asarray(actions_all, dtype=np.float32)
        mean_abs_action = np.mean(np.abs(actions_all), axis=0) if actions_all.size else np.zeros(6)
        sat_rate = total_sat_components / max(total_components, 1)

        summary = (
            "\n=== SUMMARY ===\n"
            f"episodes={args.episodes}\n"
            f"steps={total_steps}\n"
            f"successes={successes}/{args.episodes}\n"
            f"return_mean={np.mean(returns):+.3f} return_std={np.std(returns):.3f}\n"
            f"global_action_component_saturation_rate(|a|>=0.95)={sat_rate:.3f}\n"
            f"mean_abs_action_by_dim={fmt(mean_abs_action, 4)}\n"
            f"log={log_path}\n"
        )

        log.write(summary)
        if not quiet:
            print(summary)

    env.close()

    return {
        "run": run_dir.name,
        "model": str(model_zip_path(model_path)),
        "algo": algo,
        "episodes": args.episodes,
        "steps": total_steps,
        "successes": successes,
        "return_mean": float(np.mean(returns)) if returns else 0.0,
        "return_std": float(np.std(returns)) if returns else 0.0,
        "sat_rate": float(sat_rate),
        "mean_abs_action": mean_abs_action,
        "log": str(log_path),
        "status": "ok",
        "error": "",
    }


def write_summary(results: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    header = (
        "| run | status | sat_rate | return_mean | successes | mean_abs_action_by_dim | log/error |\n"
        "| --- | --- | ---: | ---: | ---: | --- | --- |\n"
    )
    rows = []
    for item in results:
        if item["status"] == "ok":
            mean_abs = fmt(item["mean_abs_action"], 4)
            tail = item["log"]
            rows.append(
                f"| {item['run']} | ok | {item['sat_rate']:.3f} | "
                f"{item['return_mean']:+.3f} | {item['successes']}/{item['episodes']} | "
                f"`{mean_abs}` | `{tail}` |"
            )
        else:
            rows.append(
                f"| {item['run']} | error |  |  |  |  | {item['error']} |"
            )

    text = header + "\n".join(rows) + "\n"
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"Summary salvata in: {path}")


def main():
    parser = argparse.ArgumentParser(description="Diagnostica policy MuJoCo nativa")

    parser.add_argument(
        "--model",
        default=str(PROJECT_ROOT / "models_mujoco" / "cartesian5" / "best_model"),
        help="Percorso modello SB3, con o senza .zip.",
    )
    parser.add_argument(
        "--all-models",
        action="store_true",
        help="Testa tutte le run trovate in --models-dir.",
    )
    parser.add_argument(
        "--models-dir",
        default=str(PROJECT_ROOT / "models_mujoco"),
        help="Directory delle run per --all-models.",
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--difficulty", type=float, default=1.0)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dr",
        action="store_true",
        help="Usa PingPongEnvDR invece di PingPongEnv (modella osservazioni ritardate).",
    )
    parser.add_argument(
        "--log",
        default=None,
        help="Percorso log. Default: doc/generated/diagnostics/policy_diag_<run>.log",
    )
    parser.add_argument(
        "--summary",
        default=str(PROJECT_ROOT / "doc" / "generated" / "diagnostics" / "policy_diag_summary.md"),
        help="Tabella summary per --all-models.",
    )

    args = parser.parse_args()

    if not args.all_models:
        diagnostic_one(
            args,
            args.model,
            log_path=generated_diagnostics_path(args.log) if args.log else None,
            quiet=False,
        )
        return

    if args.log:
        raise RuntimeError("--log non è supportato insieme a --all-models: ogni run produce il suo log.")

    results = []
    for model_path in discover_models(Path(args.models_dir)):
        run = model_run_dir(str(model_path)).name
        print(f"\n=== Diagnostica {run} ===")
        try:
            result = diagnostic_one(args, str(model_path), quiet=True)
            results.append(result)
            print(
                f"{run}: sat={result['sat_rate']:.3f}, "
                f"return={result['return_mean']:+.3f}, "
                f"successes={result['successes']}/{result['episodes']}"
            )
        except Exception as exc:
            results.append(
                {
                    "run": run,
                    "status": "error",
                    "error": str(exc).replace("|", "/"),
                }
            )
            print(f"{run}: errore: {exc}")

    write_summary(results, generated_diagnostics_path(args.summary))


if __name__ == "__main__":
    main()
