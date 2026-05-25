"""
Entrypoint di validazione ROS2+Gazebo.

Carica il modello addestrato in MuJoCo e lo fa giocare in Gazebo.
Il training rimane interamente in ping_pong_mujoco/train.py.

Uso:
    python3 src/pp_proj/pp_proj/rl_agent/main.py
    python3 src/pp_proj/pp_proj/rl_agent/main.py --model logs_mujoco/best_model --episodes 20
"""

import argparse
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG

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


def _denorm_action(action: np.ndarray) -> np.ndarray:
    """Mappa azione normalizzata [-1,1]^6 → posa reale [x,y,z,roll,pitch,yaw]."""
    return np.array([
        np.interp(action[0], [-1, 1], [MIN_RACKET_X,    MAX_RACKET_X]),
        np.interp(action[1], [-1, 1], [MIN_RACKET_Y,    MAX_RACKET_Y]),
        np.interp(action[2], [-1, 1], [MIN_RACKET_Z,    MAX_RACKET_Z]),
        np.interp(action[3], [-1, 1], [MIN_RACKET_ROLL,  MAX_RACKET_ROLL]),
        np.interp(action[4], [-1, 1], [MIN_RACKET_PITCH, MAX_RACKET_PITCH]),
        np.interp(action[5], [-1, 1], [MIN_RACKET_YAW,   MAX_RACKET_YAW]),
    ], dtype=np.float32)


def run_eval(ros, model_path: str, n_episodes: int, control_dt: float, max_steps: int):
    """
    Loop di valutazione: per ogni episodio
      reset → osserva → predici → comanda → avanza → ripeti fino a done.

    Le osservazioni di ros_interface.get_state() sono già in formato grezzo
    (metri / radianti), identico a quello su cui il modello MuJoCo è stato
    addestrato, senza bisogno di normalizzazione.
    """
    log = ros.get_logger()

    log.info('Attendo SimulationManager...')
    ros.wait_for_simulation_manager(timeout=30.0)
    log.info('SimulationManager pronto.')

    model = DDPG.load(model_path)
    log.info(f'Modello caricato: {model_path}')
    log.info(f'Episodi: {n_episodes} | control_dt: {control_dt}s | max_steps: {max_steps}')
    log.info('=' * 50)

    rewards = []
    successes = 0

    for ep in range(n_episodes):
        ros.reset_episode()
        obs = ros.get_state()

        ep_reward = 0.0
        terminated = False
        reason = ''

        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            ros.send_command(_denorm_action(action))
            ros.step_simulation(control_dt)
            obs = ros.get_state()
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

    log.info('=' * 50)
    log.info(f'Punti validi: {successes}/{n_episodes} ({100 * successes / n_episodes:.1f}%)')
    if rewards:
        log.info(f'Reward media:  {np.mean(rewards):+.2f} ± {np.std(rewards):.2f}')
        log.info(f'Reward min/max: {np.min(rewards):+.2f} / {np.max(rewards):+.2f}')


def main():
    parser = argparse.ArgumentParser(description='Valutazione modello MuJoCo in Gazebo')
    parser.add_argument(
        '--model',
        default=str(PROJECT_ROOT / 'logs_mujoco' / 'best_model'),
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
