from stable_baselines3 import PPO

def run_training(env):
    """
    Funzione di addestramento agnostica rispetto al simulatore.
    """
    print("Inizializzazione Modello RL...")
    model = PPO("MlpPolicy", env, verbose=1)
    
    print("Inizio Addestramento...")
    model.learn(total_timesteps=1000000)
    
    model.save("ppo_pingpong")
    print("Addestramento completato e salvato.")