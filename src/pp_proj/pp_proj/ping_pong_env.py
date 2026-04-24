from random import randint
import time

from build.pp_proj.pp_proj.ros_interface import RosInterface
# Official ROS2 Python client library:
import rclpy
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from math import pi
import numpy as np

import gymnasium as gym
from gymnasium import spaces

class PingPongEnv(gym.Env):
    metadata = {'render.modes': []}
    
    def __init__(self, ros_interface, dt=0.05, max_episode_steps=200):
        super().__init__()

        self.ros = ros_interface
        self.dt = dt
        self.max_episode_steps = max_episode_steps
        self.step_count = 0
        self.delta_q_max = 0.01 # rad per step, to limit the action space
        self.n_joints = 4

        # State: joint positions (4) + joint velocities (4) + ball position (3) + ball velocity (3)
        # We can add noise here for Sim2Real
        self.q = np.zeros(self.n_joints, dtype=np.float32)
        self.dq = np.zeros(self.n_joints, dtype=np.float32)
        self.ball_pos = np.zeros(3, dtype=np.float32)
        self.ball_vel = np.zeros(3, dtype=np.float32)
        self.prev_ball_pos = np.zeros(3, dtype=np.float32)

        obs_dim = 4 + 4 + 3 + 3
        # https://gymnasium.farama.org/api/spaces/
        # Declaration of the observation space as a Box with the appropriate shape and data type
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        # Action: joint position variations (4)
        self.action_space = spaces.Box(
            low=-self.delta_q_max, high=self.delta_q_max, shape=(4,), dtype=np.float32)
        
        # We can define a home configuration for the robot for the reset at the beginning of each episode
        self.home_q = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    
    def _spin_ros(self):
        """
        Spin ROS node once to process incoming messages and update the internal state of the environment.
        This should be called at the beginning of each step
        """
        start_time = time.time()
        while time.time() - start_time < self.dt:
            rclpy.spin_once(self.ros, timeout_sec=0.001)

    def _get_obs(self):
        """
        Returns the current observation of the environment, which includes the joint positions, joint
        velocities, ball position, and ball velocity.
        """
        return np.concatenate([self.q, self.dq, self.ball_pos, self.ball_vel]).astype(np.float32)
    
    def _update_state_from_ros(self):
        """
        Updates the internal state of the environment by retrieving the latest joint states and ball
        pose from ROS
        """
        joint_state = self.ros.get_joint_state()
        if joint_state is not None:
            self.q = np.array(joint_state['position'], dtype=np.float32)
            self.dq = np.array(joint_state['velocity'], dtype=np.float32)

        ball_pose = self.ros.get_ball_pose()
        if ball_pose is not None:
            self.ball_pos = np.array(ball_pose, dtype=np.float32)
            # Compute the ball velocity as the finite difference of the position
            # We can add noise here for Sim2Real
            self.ball_vel = (self.ball_pos - self.prev_ball_pos) / self.dt
            self.prev_ball_pos = self.ball_pos.copy()

    def _compute_reward(self, action):
        """
        Computes the reward for the current state of the environment. The reward can be designed to
        encourage the agent to hit the ball and keep it in play.
        """
        # AGGIUNGERE REWARD IN FUNZIONE DELLA POSIZIONE DELLA PALLINA RISPETTO ALLA RACCHETTA,
        # ALLA VELOCITA' DELLA PALLINA, ECC.
        reward = 0.0 # Placeholder

        # Penalità piccola sulle azioni grandi
        reward -= 0.01 * float(np.sum(np.square(action)))

        # Penalità se la pallina cade
        if self.ball_pos[2] < 0.3:
            reward -= 5.0

        return reward
    
    def _is_terminated(self):
        """
        Checks if the episode should be terminated. This can happen if the ball goes out of bounds,
        if the maximum number of steps is reached, or if the agent achieves a certain goal.
        """
        done = False
        # AGGIUNGERE CONDIZIONI DI TERMINAZIONE, AD ESEMPIO SE LA PALLINA ESCE RIMBALZA 2
        # VOLTE SUL TAVOLO, SE LA PALLINA VA FUORI, ECC.
        if self.step_count >= self.max_episode_steps or self.ball_pos[2] < 0.2:
            done = True
        return done
    
    def _is_truncated(self):
        """
        Checks if the episode should be truncated. This can be used to indicate that the episode
        ended due to a time limit rather than a terminal state.
        """
        # AGGIUNGERE CONDIZIONI PER TRONCARE L'EPISODIO 
        return self.step_count >= self.max_episode_steps
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.step_count = 0
        self.prev_ball_pos = np.zeros(3, dtype=np.float32)

        # Reset Gazebo simulation and wait for the robot to be back in the home configuration
        self.ros.reset_sim()
        self.ros.send_joint_positions(self.home_q)

        # We wait a bit to let the simulation stabilize and then we update the state from ROS
        time.sleep(0.1)

        # Update the internal state of the environment by retrieving the latest joint states
        # and ball
        self._update_state_from_ros()
        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # We compute the new joint positions by adding the variation
        q_cmd = self.q + action

        # We clip the joint positions to the allowed limits
        q_cmd = self.ros.clip_joint_positions(q_cmd)

        # We send the command to ROS
        self.ros.send_joint_positions(q_cmd)

        # We wait dt time to let the simulation evolve and then we update the state from ROS
        time.sleep(self.dt)

        # Update the state from ROS
        self._update_state_from_ros()

        obs = self._get_obs()
        reward = self._compute_reward(action)

        done = self._is_terminated()
        truncated = self._is_truncated()
        info = {}

        self.step_count += 1
        
        return obs, reward, done, truncated, info

def close(self):
    self.ros.destroy_node()