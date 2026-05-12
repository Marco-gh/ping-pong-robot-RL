"""
main_test_launches.py

Esegue N lanci di prova senza alcun controllo del braccio: si guarda
solo che il SimulationManager posizioni correttamente la pallina, la
lanci, e termini l'episodio (palla a terra, colpo sul corpo, ecc.).

Il SimulationManager viene avviato dal launch file (sim.launch.py).
Questo script crea soltanto il RosManager (che istanzia + spinna
RosInterface in un thread separato) e usa la sua API per resettare
e avviare gli episodi.
"""

import time
import numpy as np

from pp_proj.rl_agent.ros_manager import RosManager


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
            time.sleep(inter_episode_delay)
            continue

        # Attendi che il SimulationManager segnali done (o timeout).
        deadline = time.time() + episode_timeout
        terminated = False

        while time.time() < deadline:
            terminated, _ = ros.check_episode_done()
            if terminated:
                break
            time.sleep(0.05)

        reward = ros.get_reward()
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

        time.sleep(inter_episode_delay)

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


def main():
    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        run_test_launches(
            ros,
            n_launches=10,
            episode_timeout=5.0,
            inter_episode_delay=0.3,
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