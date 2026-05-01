from stable_baselines3 import PPO
import os

class PingPongAgent:
    def __init__(self, env, model_path="models/ppo_pingpong"):
        self.env = env
        self.model_path = model_path
        
        # Inizializziamo PPO con una rete Multilayer Perceptron (MlpPolicy)
        # verbose=1 stampa i log dell'addestramento nel terminale
        self.model = PPO(
            "MlpPolicy", 
            self.env, 
            verbose=1,
            tensorboard_log="./pingpong_tensorboard/"
        )

    def train(self, total_timesteps=1000000):
        print(f"Inizio addestramento per {total_timesteps} step...")
        self.model.learn(total_timesteps=total_timesteps)
        self.save()

    def save(self):
        self.model.save(self.model_path)
        print(f"Modello salvato in {self.model_path}")

    def load(self):
        if os.path.exists(self.model_path + ".zip"):
            self.model = PPO.load(self.model_path, env=self.env)
            print("Modello caricato con successo.")
        else:
            print("Nessun modello trovato, si parte da zero.")