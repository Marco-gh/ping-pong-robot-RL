import sys
import rclpy

# Importa i tuoi moduli
from ros_nodes.ros_interface_new import GazeboPingPongInterface
from rl_agent.environment_new import PingPongEnv
from rl_agent.main import run_training

def launch():
    # 1. Inizializza l'infrastruttura middleware (ROS 2)
    rclpy.init()

    try:
        # 2. Crea il driver specifico per Gazebo
        sim_driver = GazeboPingPongInterface()

        # 3. Inietta il driver nell'ambiente matematico
        env = PingPongEnv(simulator=sim_driver)

        # 4. Passa l'ambiente pronto all'algoritmo di RL puro
        run_training(env)

    except KeyboardInterrupt:
        print("\nInterruzione richiesta dall'utente...")
    finally:
        # 5. Spegni l'infrastruttura in modo pulito
        if rclpy.ok():
            sim_driver.destroy_node()
            rclpy.shutdown()

if __name__ == "__main__":
    launch()