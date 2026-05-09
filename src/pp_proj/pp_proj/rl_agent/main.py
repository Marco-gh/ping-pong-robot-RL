from stable_baselines3 import DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise

import numpy as np
import torch

from pp_proj.rl_agent.environment_new import PingPongEnv
from pp_proj.rl_agent.ros_manager import RosManager


def run_training(env):
    """
    Training DDPG per ambiente continuo.
    """
    print("Inizializzazione modello DDPG...")

    n_actions = env.action_space.shape[-1]

    action_noise = NormalActionNoise(
        mean=np.zeros(n_actions),
        sigma=0.1 * np.ones(n_actions),
    )

    model = DDPG(
        policy="MlpPolicy",
        env=env,
        verbose=1,
        learning_rate=1e-4,
        buffer_size=50_000,
        learning_starts=500,
        batch_size=64,
        tau=0.005,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=1,
        action_noise=action_noise,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    print("Inizio addestramento...")

    model.learn(
        total_timesteps=10_000,
        progress_bar=True,
    )

    model.save("ddpg_pingpong_test")

    print("Addestramento completato e salvato in ddpg_pingpong_test.zip")


def main():
    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        env = PingPongEnv(
            simulator=ros,
            control_dt=0.05,
            max_episode_steps=200,
        )

        env = Monitor(env)

        # Per training vero, NON usare check_env e random_test.
        # check_env(env, warn=True)
        # run_random_test(env, n_episodes=3)

        run_training(env)

    finally:
        ros_manager.close()


if __name__ == "__main__":
    main()