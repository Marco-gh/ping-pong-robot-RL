import gymnasium as gym
import numpy as np
from sim_interface_base import BaseSimulatorInterface
from pp_proj.launch.config import *

class PingPongEnv(gym.Env):
    def __init__(self, simulator: BaseSimulatorInterface):
        super().__init__()
        self.sim = simulator

        # Racket position and orientation (6 DoF)
        self.action_space = gym.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32
        )

        # Racket position, orientation, velocity and angular velocity (12 DoF) + Ball position and velocity (6 DoF)
        self.observation_space = gym.spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(18,),
            dtype=np.float32
        )

    def step(self, action):
        # 1. Agisci
        self.sim.send_joint_positions(self._map_action_to_sim(action))
        self.sim.step_physics(dt=0.05)
        
        # 2. Osserva
        robot_state, ball_state = self.sim.get_state()
        state = self._normalize(robot_state, ball_state)
        
        # 3. Calcola
        reward = self._compute_reward(state)
        done = self._is_done(state)
        
        return state, reward, done, False, {}

    def reset(self, seed=None):
        self.sim.reset_world()
        robot_state, ball_state = self.sim.get_state()
        return self._normalize(robot_state, ball_state), {}
    
    def _map_action_to_sim(self, action):
        # Mappa l'azione normalizzata [-1, 1] alla posizione reale del racket
        x_target = np.interp(action[0], [-1, 1], [MIN_RACKET_X, MAX_RACKET_X])
        y_target = np.interp(action[1], [-1, 1], [MIN_RACKET_Y, MAX_RACKET_Y])
        z_target = np.interp(action[2], [-1, 1], [MIN_RACKET_Z, MAX_RACKET_Z])
        roll_target = np.interp(action[3], [-1, 1], [MIN_RACKET_ROLL, MAX_RACKET_ROLL])
        pitch_target = np.interp(action[4], [-1, 1], [MIN_RACKET_PITCH, MAX_RACKET_PITCH])
        yaw_target = np.interp(action[5], [-1, 1], [MIN_RACKET_YAW, MAX_RACKET_YAW])
        return np.array([x_target, y_target, z_target, roll_target, pitch_target, yaw_target], dtype=np.float32)