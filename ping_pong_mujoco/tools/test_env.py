"""
test_env.py — Sanity checks for PingPongEnv.
Run before training to verify the env is Gym-compliant and steps cleanly.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from gymnasium.utils.env_checker import check_env
from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv


def test_api_compliance():
    print("── check_env (gymnasium compliance) ──")
    env = PingPongEnv(max_episode_steps=50)
    check_env(env, warn=True, skip_render_check=True)
    env.close()
    print("  PASS\n")


def test_random_rollout(n_episodes: int = 3, max_steps: int = 200):
    print(f"── Random rollout ({n_episodes} episodes) ──")
    env = PingPongEnv(max_episode_steps=max_steps)

    for ep in range(n_episodes):
        obs, info = env.reset(seed=ep)
        assert obs.shape == (18,), f"Bad obs shape: {obs.shape}"  # 18-D cartesian mode

        ep_return = 0.0
        steps = 0
        for _ in range(max_steps):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert obs.shape == (18,)
            assert np.isfinite(reward), f"Non-finite reward: {reward}"
            ep_return += reward
            steps += 1
            if terminated or truncated:
                break

        print(f"  Episode {ep+1}: steps={steps:4d}  return={ep_return:8.3f}"
              f"  success={info.get('success', False)}")

    env.close()
    print("  PASS\n")


def test_obs_ranges(n_resets: int = 100):
    print(f"── Observation range check ({n_resets} resets) ──")
    env = PingPongEnv(max_episode_steps=50)
    all_obs = []
    for i in range(n_resets):
        obs, _ = env.reset(seed=i)
        all_obs.append(obs)
        for _ in range(5):
            obs, *_ = env.step(env.action_space.sample())
            all_obs.append(obs)
    env.close()

    obs_arr = np.array(all_obs)
    print(f"  obs min : {obs_arr.min(axis=0).round(3)}")
    print(f"  obs max : {obs_arr.max(axis=0).round(3)}")
    print(f"  obs mean: {obs_arr.mean(axis=0).round(3)}")
    assert np.all(np.isfinite(obs_arr)), "Non-finite observation detected!"
    print("  PASS\n")


def test_ik_sanity():
    print("── IK sanity (home pose reaches ~correct position) ──")
    env = PingPongEnv()
    obs, _ = env.reset()
    import mujoco
    mujoco.mj_forward(env.model, env.data)
    racket_pos = obs[6:9]   # obs layout: [ball_pos(3), ball_vel(3), racket_pos(3), ...]
    print(f"  Racket pos at home: {racket_pos.round(3)}")
    # Racket should be on robot side (x > 0) and above table
    assert racket_pos[0] > 0.0, "Racket should be on robot side (x > 0)"
    assert racket_pos[2] > 0.5, "Racket should be above floor"
    env.close()
    print("  PASS\n")


if __name__ == "__main__":
    test_api_compliance()
    test_random_rollout()
    test_obs_ranges()
    test_ik_sanity()
    print("All tests passed ✓")
