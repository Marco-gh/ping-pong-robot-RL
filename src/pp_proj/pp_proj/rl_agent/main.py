import time

from stable_baselines3 import PPO
from pp_proj.rl_agent.environment_new import PingPongEnv
from pp_proj.rl_agent.ros_manager import RosManager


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

def main():

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    env = PingPongEnv(ros)
    

    for _ in range(10):
        ros.reset_episode()
        time.sleep(1.0)

        ros.start_episode()
        time.sleep(3.0)

    ros.reset_episode()

    ros_manager.close()


if __name__ == "__main__":

    main()
