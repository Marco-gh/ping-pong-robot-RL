from typing import Optional

import gymnasium as gym
import numpy as np
from build.pp_proj.pp_proj.ros_nodes.ros_interface import RosInterface
from pp_proj.launch.config import *

class PingPongEnv(gym.Env):
    def __init__(self, simulator: RosInterface):
        super().__init__()
        self.sim = simulator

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
        # Racket actual state (position + orientation, 6 DoF) + Ball State (position, 3 DoF)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(9,),
            dtype=np.float32
        )
        self.current_racket_pos = np.zeros(6, dtype=np.float32)
        self.current_ball_pos = np.zeros(3, dtype=np.float32)

    def step(self, action):

        self.desired_racket_state = self._map_action_to_sim(action)
        self.current_ball_pos, self.current_racket_pos = self.sim.get_state()

        # Action
        self.sim.send_command(self.desired_racket_state)

        # Observation
        self.current_ball_pos, self.current_racket_pos = self.sim.get_state()
        
        # Reward
        reward = self.sim.get_reward()
        truncated, terminated = self.sim.check_episode_done()

        obs = self._get_obs()
        info = {}
        
        return obs, reward, truncated, terminated, info


    def reset(self, seed: Optional[int] = None):
        super().reset(seed=seed)
        # Valutare se unire reset e start episode in un unico metodo, visto che vengono sempre chiamati insieme
        self.sim.reset_episode()
        self.sim.start_episode()
        self.current_ball_pos, self.current_racket_pos = self.sim.get_state()
        obs = self._get_obs()
        info = {}

        return obs, info

    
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
        return np.array([ball_x, ball_y, ball_z, racket_x, racket_y, racket_z, racket_roll, racket_pitch, racket_yaw], dtype=np.float32)

    def _get_obs(self):
        return np.concatenate(self._map_sim_to_state(self.current_ball_pos, self.current_racket_pos)).astype(np.float32)