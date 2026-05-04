from stable_baselines3 import PPO
from build.pp_proj.pp_proj.rl_agent.environment_new import PingPongEnv
from pp_proj.ros_nodes.ros_interface import RosInterface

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
    ros_interfacee = RosInterface()
    env = PingPongEnv()


if __name__ == "__main__":

    main()