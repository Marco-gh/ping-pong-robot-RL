from typing import Optional

import time
import gymnasium as gym
import numpy as np
from tqdm import tqdm
from pp_proj.ros_nodes.ros_interface import RosInterface
from pp_proj.launch.config import *

class PingPongEnv(gym.Env):
    def __init__(self,
                 simulator: RosInterface,
                 control_dt: float,
                 max_episode_steps: int):
        super().__init__()
        self.sim = simulator

        self.control_dt = control_dt
        self.max_episode_steps = max_episode_steps
        self.step_count = 0
        
        # Action space    
        # Racket desired state (position + orientation, 6 DoF)
        # Valutare se passare ai quaternioni
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )
        self.desired_racket_state = np.zeros(6, dtype=np.float32)

        # Observation space
        # Ball State (position, 3 DoF) + Racket actual state (position + orientation, 6 DoF)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32
        )

        self._state = np.zeros(9, dtype=np.float32) # [ball_x, ball_y, ball_z, racket_x, racket_y, racket_z, racket_roll, racket_pitch, racket_yaw]
        self._episode_reward = 0.0
        self._episode_count = 0
        self._ep_start_time = time.time()

    def step(self, action: np.ndarray):
        self.step_count += 1

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        target_pose = self._map_action_to_sim(action)
        self.sim.send_command(target_pose)

        self.sim.step_simulation(self.control_dt)

        self._state = self.sim.get_state()
        self.sim.log_obs_comparison(
            self._episode_count, self.step_count,
            self._state[0:3], self._state[3:6], self._state[6:9],
        )

        reward, terminated = self.sim.get_reward_and_done()

        self._episode_reward += float(reward)
        truncated = self.step_count >= self.max_episode_steps

        obs = self._get_obs()

        info = {
            "raw_state": self._state.copy(),
            "target_pose": target_pose.copy(),
            "step_count": self.step_count,
        }

        if terminated or truncated:
            elapsed = time.time() - self._ep_start_time
            if terminated:
                reason = self.sim._last_termination_reason or 'sconosciuto'
                outcome = f'TERM — {reason}'
            else:
                outcome = 'TRUNC (max steps)'
            tqdm.write(
                f'[EP {self._episode_count:4d} | {self.step_count:3d} steps | '
                f'{elapsed:5.1f}s | reward {self._episode_reward:+8.2f} | {outcome}]'
            )

        return obs, float(reward), bool(terminated), bool(truncated), info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self._episode_reward = 0.0
        self._episode_count += 1
        self._ep_start_time = time.time()

        for attempt in range(5):
            self.sim.reset_episode()
            self.sim.step_simulation(self.control_dt)
            self._state = self.sim.get_state()
            _, episode_done = self.sim.get_reward_and_done()
            if not episode_done:
                break
            if attempt < 4:
                print(f'[Reset] Episodio già terminato prima del primo step (tentativo {attempt+1}/5), riprovo.')

        return self._get_obs(), {}
    
    def _map_action_to_sim(self, action):
        # Mappa l'azione normalizzata [-1, 1] alla posizione reale del racket
        x_target = np.interp(action[0], [-1, 1], [MIN_RACKET_X, MAX_RACKET_X])
        y_target = np.interp(action[1], [-1, 1], [MIN_RACKET_Y, MAX_RACKET_Y])
        z_target = np.interp(action[2], [-1, 1], [MIN_RACKET_Z, MAX_RACKET_Z])
        roll_target = np.interp(action[3], [-1, 1], [MIN_RACKET_ROLL, MAX_RACKET_ROLL])
        pitch_target = np.interp(action[4], [-1, 1], [MIN_RACKET_PITCH, MAX_RACKET_PITCH])
        yaw_target = np.interp(action[5], [-1, 1], [MIN_RACKET_YAW, MAX_RACKET_YAW])
        return np.array([x_target, y_target, z_target, roll_target, pitch_target, yaw_target], dtype=np.float32)
    
    def _map_sim_to_state(self, ball_position, racket_position):
        ball_x = np.interp(ball_position[0], [MIN_BALL_X, MAX_BALL_X], [-1, 1])
        ball_y = np.interp(ball_position[1], [MIN_BALL_Y, MAX_BALL_Y], [-1, 1])
        ball_z = np.interp(ball_position[2], [MIN_BALL_Z, MAX_BALL_Z], [-1, 1])
        racket_x = np.interp(racket_position[0], [MIN_RACKET_X, MAX_RACKET_X], [-1, 1])
        racket_y = np.interp(racket_position[1], [MIN_RACKET_Y, MAX_RACKET_Y], [-1, 1])
        racket_z = np.interp(racket_position[2], [MIN_RACKET_Z, MAX_RACKET_Z], [-1, 1])
        racket_roll = np.interp(racket_position[3], [MIN_RACKET_ROLL, MAX_RACKET_ROLL], [-1, 1])
        racket_pitch = np.interp(racket_position[4], [MIN_RACKET_PITCH, MAX_RACKET_PITCH], [-1, 1])
        racket_yaw = np.interp(racket_position[5], [MIN_RACKET_YAW, MAX_RACKET_YAW], [-1, 1])
        return np.array([ball_x, ball_y, ball_z, racket_x, racket_y, racket_z,
                         racket_roll, racket_pitch, racket_yaw], dtype=np.float32)

    def _get_obs(self):
        state = np.asarray(self._state, dtype=np.float32).reshape(9)
        ball_position = state[0:3]
        racket_state = state[3:9]
        return self._map_sim_to_state(ball_position, racket_state)