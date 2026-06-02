"""
Entry point di valutazione: avvia RosInterface e fa girare il modello addestrato in Gazebo.

Il training rimane interamente in ping_pong_mujoco/train.py.
Avviare tramite run_sim.sh (lancia anche Gazebo e SimulationManager).

Uso:
    python3 src/pp_proj/pp_proj/rl_agent/main.py
    python3 src/pp_proj/pp_proj/rl_agent/main.py --model models_mujoco/cartesian6/best_model --episodes 20
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, SAC

from pp_proj.rl_agent.ros_manager import RosManager
from pp_proj.launch.config import (
    MIN_RACKET_X, MAX_RACKET_X,
    MIN_RACKET_Y, MAX_RACKET_Y,
    MIN_RACKET_Z, MAX_RACKET_Z,
    MIN_RACKET_ROLL, MAX_RACKET_ROLL,
    MIN_RACKET_PITCH, MAX_RACKET_PITCH,
    MIN_RACKET_YAW, MAX_RACKET_YAW,
)

PROJECT_ROOT = Path(__file__).parents[4]

# ── Stessi valori di ping_pong_mujoco/ping_pong_env.py ──────────────────────
_L2            = 0.70
CART_DELTA_POS = 0.2 * _L2   # 0.14 m/step
CART_DELTA_ROT = 0.2          # 0.20 rad/step

_ACT_LOW  = np.array([-CART_DELTA_POS] * 3 + [-CART_DELTA_ROT] * 3, dtype=np.float32)
_ACT_HIGH = np.array([ CART_DELTA_POS] * 3 + [ CART_DELTA_ROT] * 3, dtype=np.float32)

_POSE_LOW  = np.array([MIN_RACKET_X, MIN_RACKET_Y, MIN_RACKET_Z,
                        MIN_RACKET_ROLL, MIN_RACKET_PITCH, MIN_RACKET_YAW], dtype=np.float32)
_POSE_HIGH = np.array([MAX_RACKET_X, MAX_RACKET_Y, MAX_RACKET_Z,
                        MAX_RACKET_ROLL, MAX_RACKET_PITCH, MAX_RACKET_YAW], dtype=np.float32)


def _apply_delta_action(action: np.ndarray, current_pose: np.ndarray) -> np.ndarray:
    """
    Identico a MuJoCo ping_pong_env._denormalize_action + apply + clip.
    action ∈ [-1, 1]^6  →  new_pose (clippato al workspace).
    """
    t = (action + 1.0) / 2.0
    delta = _ACT_LOW + t * (_ACT_HIGH - _ACT_LOW)
    return np.clip(current_pose + delta, _POSE_LOW, _POSE_HIGH)


def _load_normalizer(model_path: str):
    """
    Carica le statistiche di normalizzazione da vecnormalize.pkl se presente.
    Ritorna una funzione normalize(obs) -> obs_norm, oppure identity se mancante.
    """
    model_dir = Path(model_path)
    if model_dir.suffix == '.zip':
        model_dir = model_dir.parent
    # Cerca in cartella del modello e in quella parent
    candidates = [
        model_dir / 'vecnormalize.pkl',
        model_dir.parent / 'vecnormalize.pkl',
    ]
    vec_norm_path = next((p for p in candidates if p.exists()), None)

    if vec_norm_path is None:
        return None, None

    try:
        import cloudpickle
        with open(vec_norm_path, 'rb') as f:
            vec_norm = cloudpickle.load(f)
        obs_mean = np.array(vec_norm.obs_rms.mean, dtype=np.float32)
        obs_var  = np.array(vec_norm.obs_rms.var,  dtype=np.float32)
        clip_obs = float(getattr(vec_norm, 'clip_obs', 10.0))
        return vec_norm_path, (obs_mean, obs_var, clip_obs)
    except Exception as e:
        return vec_norm_path, None


def _load_model(model_path: str):
    """Carica DDPG o SAC in base alla struttura interna del .zip."""
    path = model_path if model_path.endswith('.zip') else model_path + '.zip'
    # Prova DDPG, poi SAC
    try:
        return DDPG.load(path if Path(path).exists() else model_path)
    except Exception:
        return SAC.load(path if Path(path).exists() else model_path)


def run_eval(ros, model_path: str, n_episodes: int, control_dt: float, max_steps: int):
    log = ros.get_logger()
    log.info('Attendo SimulationManager...')
    ros.wait_for_simulation_manager(timeout=30.0)
    log.info('SimulationManager pronto.')

    model = _load_model(model_path)
    log.info(f'Modello caricato: {model_path}')

    # ── Normalizzazione osservazioni ─────────────────────────────────────────
    norm_path, norm_stats = _load_normalizer(model_path)
    if norm_stats is not None:
        obs_mean, obs_var, clip_obs = norm_stats
        def normalize(obs: np.ndarray) -> np.ndarray:
            return np.clip(
                (obs - obs_mean) / np.sqrt(obs_var + 1e-8),
                -clip_obs, clip_obs,
            ).astype(np.float32)
        log.info(f'VecNormalize caricato da: {norm_path}')
    elif norm_path is not None:
        log.warning(f'vecnormalize.pkl trovato in {norm_path} ma non caricabile — normalizzazione disabilitata.')
        normalize = lambda obs: obs
    else:
        log.warning(
            'vecnormalize.pkl NON trovato. Il modello è stato addestrato con normalize=True: '
            'le prestazioni saranno degradate senza normalizzazione. '
            'Rigenera il file con: python train.py --preset cartesian_fast --resume --timesteps 50000'
        )
        normalize = lambda obs: obs

    log.info(f'Episodi: {n_episodes} | control_dt: {control_dt}s | max_steps: {max_steps}')
    log.info('=' * 50)

    # ── Log diagnostico per episodio ─────────────────────────────────────────
    log_dir = PROJECT_ROOT / 'logs'
    log_dir.mkdir(exist_ok=True)
    _diag = open(log_dir / 'diag_obs_actions.log', 'w', buffering=1)
    _diag.write(
        '# Diagnostica per passo: obs raw, obs norm, action, target_pose, ik_joints\n'
        '# [ep=N step=M] | ball=[x,y,z] vel=[vx,vy,vz]'
        ' | rack_pos=[x,y,z] rack_rpy=[r,p,y] rack_vel=[vx,vy,vz] rack_wvel=[wx,wy,wz]'
        ' | action=[a0..a5]'
        ' | target=[x,y,z,r,p,y]'
        ' | joints=[q0..q5] ik_t=Xs\n\n'
    )

    def _fv(arr):
        return '[' + ', '.join(f'{x:+.4f}' for x in arr) + ']'

    rewards = []
    successes = 0

    for ep in range(n_episodes):
        ros.reset_episode()
        # Warm-up: aspetta il primo tick del timer (pallina in vista,
        # velocity EMA inizializzata) prima di far predire il modello.
        ros.step_simulation(control_dt)
        raw_state = ros.get_full_state()
        obs = normalize(raw_state)

        ep_reward = 0.0
        terminated = False
        reason = ''
        _, _ = ros.get_reward_and_done()   # scarta il reward del warm-up

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)

            # current_pose in unità raw (m, rad) — uguale a come fa MuJoCo in _apply_action
            current_pose = raw_state[6:12].copy()
            target_pose  = _apply_delta_action(action, current_pose)

            # ── IK diagnostics ────────────────────────────────────────────
            try:
                from pp_proj.ros_nodes.kinematic import inverse_kinematics_pingpong
                ik_joints, ik_t = inverse_kinematics_pingpong(target_pose[:3], target_pose[3:])
            except Exception:
                ik_joints, ik_t = [0]*6, 0.0

            _diag.write(
                f'[ep={ep+1:3d} step={step+1:3d}]'
                f' | ball={_fv(raw_state[0:3])} vel={_fv(raw_state[3:6])}'
                f' | rack_pos={_fv(raw_state[6:9])} rack_rpy={_fv(raw_state[9:12])}'
                f' rack_vel={_fv(raw_state[12:15])} rack_wvel={_fv(raw_state[15:18])}'
                f' | action={_fv(action)}'
                f' | target={_fv(target_pose)}'
                f' | joints={_fv(ik_joints)} ik_t={ik_t*1000:.2f}ms\n'
            )

            ros.send_command(target_pose)
            ros.step_simulation(control_dt)
            raw_state = ros.get_full_state()
            obs = normalize(raw_state)
            reward, terminated = ros.get_reward_and_done()
            ep_reward += reward

            if terminated:
                reason = ros._last_termination_reason
                break

        rewards.append(ep_reward)
        success = terminated and 'valido' in reason.lower()
        if success:
            successes += 1

        log.info(
            f'[EP {ep + 1:3d}/{n_episodes}] '
            f'reward={ep_reward:+8.2f} | '
            f'steps={step + 1:3d} | '
            f'{"✓ PUNTO" if success else "✗ " + (reason[:40] if reason else "TIMEOUT")}'
        )

    _diag.close()
    log.info('=' * 50)
    log.info(f'Punti validi: {successes}/{n_episodes} ({100 * successes / n_episodes:.1f}%)')
    if rewards:
        log.info(f'Reward media:  {np.mean(rewards):+.2f} ± {np.std(rewards):.2f}')
        log.info(f'Reward min/max: {np.min(rewards):+.2f} / {np.max(rewards):+.2f}')
    log.info(f'Log diagnostico salvato in: {log_dir / "diag_obs_actions.log"}')


def main():
    parser = argparse.ArgumentParser(description='Valutazione modello MuJoCo in Gazebo')
    parser.add_argument(
        '--model',
        default=str(PROJECT_ROOT / 'models_mujoco' / 'cartesian5' / 'best_model'),
        help='Percorso del modello addestrato (senza .zip)',
    )
    parser.add_argument('--episodes',   type=int,   default=20)
    parser.add_argument('--control-dt', type=float, default=0.05)
    parser.add_argument('--max-steps',  type=int,   default=200)
    args = parser.parse_args()

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        run_eval(
            ros,
            model_path=args.model,
            n_episodes=args.episodes,
            control_dt=args.control_dt,
            max_steps=args.max_steps,
        )
    except KeyboardInterrupt:
        ros.get_logger().info('Interrotto.')
    except Exception as exc:
        ros.get_logger().error(f'Errore: {exc}')
        raise
    finally:
        ros_manager.close()


if __name__ == '__main__':
    main()
