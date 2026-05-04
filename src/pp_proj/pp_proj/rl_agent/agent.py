import numpy as np
from stable_baselines3 import DDPG
from stable_baselines3.common.noise import OrnsteinUhlenbeckActionNoise, NormalActionNoise

def run_training(env):
    # 1. Capiamo quante azioni deve produrre l'agente (es. 7 angoli dei giunti)
    n_actions = env.action_space.shape[-1]
    


    print("Inizializzazione Modello DDPG...")
    
    # 3. Creiamo l'algoritmo
    model = DDPG(
        "MlpPolicy",              # Rete Neurale standard
        env, 
        action_noise=action_noise, # Inseriamo il nostro rumore
        buffer_size=200000,        # Dimensione dell'Experience Replay (fondamentale per DDPG)
        batch_size=100,            # Quanti campioni pesca dalla memoria ad ogni step
        learning_rate=1e-3,        # Tasso di apprendimento
        verbose=1,
        tensorboard_log="./pingpong_tensorboard/"
    )
    
    print("Inizio Addestramento...")
    # log_interval=10 significa che stamperà a schermo le statistiche ogni 10 episodi
    model.learn(total_timesteps=1000000, log_interval=10)
    
    model.save("ddpg_pingpong_robot")
    print("Addestramento completato e salvato.")