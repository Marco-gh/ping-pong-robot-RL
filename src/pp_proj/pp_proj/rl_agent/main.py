"""Entrypoint per test brevi e piccoli addestramenti in simulazione."""

import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DDPG, PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise

from pp_proj.rl_agent.environment import PingPongEnv
from pp_proj.rl_agent.ros_manager import RosManager
from pp_proj.rl_agent.training_callback import TrainingProgressCallback

def run_test_launches(
    ros,
    n_launches: int = 10,
    episode_timeout: float = 5.0,
    inter_episode_delay: float = 0.3,
):
    """
    Loop di episodi di prova: reset → start → attesa terminazione → reward.

    Parameters
    ----------
    ros : RosInterface
        Il nodo restituito da RosManager.get_node().
    n_launches : int
        Numero di lanci da eseguire.
    episode_timeout : float
        Tempo massimo (s) di attesa per la terminazione di un singolo episodio.
    inter_episode_delay : float
        Pausa fra un episodio e quello successivo, per dare tempo a Gazebo
        di stabilizzarsi prima del prossimo set_ball_state.
    """
    ros.get_logger().info('Attendo che il SimulationManager sia online...')
    ros.wait_for_simulation_manager(timeout=30.0)
    ros.get_logger().info('SimulationManager pronto.')

    rewards = []
    successes = 0

    for i in range(n_launches):
        ros.get_logger().info(f'=== Lancio {i + 1}/{n_launches} ===')

        try:
            ros.reset_episode()
            ros.start_episode()
        except RuntimeError as exc:
            ros.get_logger().error(f'Errore avvio episodio: {exc}')
            # We step simulation slightly if there was an error to allow state updates
            ros.step_simulation(inter_episode_delay)
            continue

        # Attendi che il SimulationManager segnali done (o timeout).
        # We replace wall-time deadline with simulation steps limit
        max_steps = int(episode_timeout / 0.05)
        steps = 0
        reward = 0.0
        terminated = False

        while steps < max_steps:
            ros.step_simulation(0.05)
            reward, terminated = ros.get_reward_and_done()
            steps += 1
            if terminated:
                break
        rewards.append(reward)

        if terminated:
            successes += 1
            status = 'terminato dal SimulationManager'
        else:
            status = f'TIMEOUT dopo {episode_timeout}s'

        state = ros.get_state()
        ball_pos = state[:3]

        ros.get_logger().info(
            f'Lancio {i + 1}: reward={reward:+.2f} | {status} | '
            f'ball_pos finale={np.round(ball_pos, 2).tolist()}'
        )

        ros.step_simulation(inter_episode_delay)

    # =====================================================================
    # Riassunto
    # =====================================================================
    ros.get_logger().info('========================================')
    ros.get_logger().info('Riassunto lanci di prova')
    ros.get_logger().info('========================================')
    ros.get_logger().info(f'Lanci totali:        {len(rewards)}')
    ros.get_logger().info(f'Terminati da SM:     {successes}')
    if rewards:
        ros.get_logger().info(f'Reward media:        {np.mean(rewards):+.2f}')
        ros.get_logger().info(f'Reward min / max:    {np.min(rewards):+.2f} / {np.max(rewards):+.2f}')


def train_small_agent(
    ros,
    algo: str = 'ddpg',
    timesteps: int = 50000,
    control_dt: float = 0.05,
    max_episode_steps: int = 100,
    model_path: str = './models/ddpg_pingpong_small',
    tensorboard_log: str = './pingpong_tensorboard/',
):
    callback = TrainingProgressCallback(total_timesteps=timesteps)

    """Avvia un training breve con PPO o DDPG sull'ambiente Gymnasium."""
    ros.get_logger().info('Attendo che il SimulationManager sia online...')
    ros.wait_for_simulation_manager(timeout=30.0)
    ros.get_logger().info('SimulationManager pronto.')

    env = Monitor(PingPongEnv(
        simulator=ros,
        control_dt=control_dt,
        max_episode_steps=max_episode_steps,
    ))

    algo = algo.lower().strip()
    if algo == 'ppo':
        model = PPO(
            'MlpPolicy',
            env,
            verbose=1,
            n_steps=64,
            batch_size=64,
            learning_rate=3e-4,
            tensorboard_log=tensorboard_log,
        )
    elif algo == 'ddpg':
        n_actions = env.action_space.shape[-1]
        action_noise = NormalActionNoise(
            mean=np.zeros(n_actions),
            sigma=0.1 * np.ones(n_actions),
        )

        model = DDPG(
            'MlpPolicy',
            env,
            action_noise=action_noise,
            verbose=1,
            buffer_size=200000,
            batch_size=100,
            learning_rate=1e-3,
            tensorboard_log=tensorboard_log,
            device='cuda'
        )
    else:
        raise ValueError(f'Algoritmo non supportato: {algo}')

    ros.get_logger().info(
        f'Avvio training breve: timesteps={timesteps}, '
        f'control_dt={control_dt}, max_episode_steps={max_episode_steps}'
    )
    model.learn(total_timesteps=timesteps, log_interval=999999, callback=callback)

    save_path = Path(model_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(save_path))

    ros.get_logger().info(f'Modello salvato in {save_path}.zip')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--mode',
        choices=('train', 'test'),
        default='train',
        help='Scegli se avviare un piccolo training o i lanci di test.',
    )
    parser.add_argument(
        '--algo',
        choices=('ddpg', 'ppo'),
        default='ddpg',
        help='Algoritmo da usare in modalita train.',
    )
    parser.add_argument(
        '--timesteps',
        type=int,
        default=50000,
        help='Numero di step totali per il training breve.',
    )
    parser.add_argument(
        '--control-dt',
        type=float,
        default=0.05,
        help='Tempo di controllo tra due azioni successive.',
    )
    parser.add_argument(
        '--max-episode-steps',
        type=int,
        default=100,
        help='Numero massimo di step per episodio durante il training.',
    )
    parser.add_argument(
        '--model-path',
        default='./models/ddpg_pingpong_small',
        help='Percorso base dove salvare il modello addestrato.',
    )
    parser.add_argument(
        '--n-launches',
        type=int,
        default=10,
        help='Numero di lanci da eseguire in modalita test.',
    )
    parser.add_argument(
        '--episode-timeout',
        type=float,
        default=5.0,
        help='Timeout per singolo episodio in modalita test.',
    )
    parser.add_argument(
        '--inter-episode-delay',
        type=float,
        default=0.3,
        help='Pausa fra due episodi in modalita test.',
    )
    args = parser.parse_args()

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        if args.mode == 'train':
            train_small_agent(
                ros,
                algo=args.algo,
                timesteps=args.timesteps,
                control_dt=args.control_dt,
                max_episode_steps=args.max_episode_steps,
                model_path=args.model_path,
            )
        else:
            run_test_launches(
                ros,
                n_launches=args.n_launches,
                episode_timeout=args.episode_timeout,
                inter_episode_delay=args.inter_episode_delay,
            )
    except KeyboardInterrupt:
        ros.get_logger().info('Interruzione da tastiera.')
    except Exception as exc:
        ros.get_logger().error(f'Errore non gestito: {exc}')
        raise
    finally:
        ros_manager.close()


if __name__ == '__main__':
    main()