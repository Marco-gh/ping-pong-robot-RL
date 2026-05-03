from stable_baselines3 import PPO
import pp_proj.ros_nodes.ros_interface as ros_interface

def run_training(env):
    """
    Funzione di addestramento agnostica rispetto al simulatore.
    """
    print("Inizializzazione Modello RL...")
    model = PPO("MlpPolicy", env, verbose=1)
    
    # print("Inizio Addestramento...")
    # model.learn(total_timesteps=1000000)
    # model.save("ppo_pingpong")
    # print("Addestramento completato e salvato.")

def main(self):
    # Inizializza l'interfaccia ROS
    ros_interface_node = ros_interface.RosInterface()


if __name__ == "__main__":
    # Inizializza l'ambiente di addestramento (da definire)
    env = None  # Sostituisci con l'ambiente specifico

    main()