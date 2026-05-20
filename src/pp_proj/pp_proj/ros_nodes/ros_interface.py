# ============================================================
# ros_interface.py
# ============================================================

import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState
from pp_proj_interfaces.srv import StepSim

from scipy.spatial.transform import Rotation

import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import *

RESET_EPISODE_WAIT_DEADLINE = 5
RESET_EPISODE_WAIT_POLLING_TIME = 0.001

STEP_SIMULATION_WAIT_DEADLINE = 1
STEP_SIMULATION_WAIT_POLLING_TIME = 0.001

class RosInterface(Node):

    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Lock per accesso sicuro da callback ROS + env Gym
        # ============================================================

        self._lock = threading.Lock()

        # ============================================================
        # QoS
        # ============================================================

        qos_best_effort = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        qos_reliable = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        # ============================================================
        # Publishers to Gazebo:
        #  - joint commands
        # ============================================================

        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                qos_reliable,
            )
            for name in JOINT_NAMES
        ]

        # ============================================================
        # Subscribers from Gazebo:
        #  - ball pose
        #  - racket pose
        #  - episode ready flag
        # ============================================================

        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_best_effort,
        )

        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_racket/pose',
            self._racket_cb,
            qos_best_effort,
        )

        self.create_subscription(
            Bool,
            '/simulation_manager/episode_ready',
            self._episode_ready_cb,
            qos_reliable,
        )

        # ============================================================
        # Service clients:
        #  - reset_episode
        #  - start_episode
        #  - step_sim
        # ============================================================

        self._reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode',
        )

        self._start_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/start_episode',
        )

        self._step_sim_client = self.create_client(
            StepSim,
            '/simulation_manager/step_sim',
        )

        # ============================================================
        # Internal variables:
        #  - ball pose
        #  - racket pose + rpy
        #  - monitor racket pose + rpy from FK
        # ============================================================

        self._ball_pos = np.zeros(3, dtype=np.float32)
        self._racket_pos = np.zeros(3, dtype=np.float32)
        self._racket_rpy = np.zeros(3, dtype=np.float32)

        # Racket position and orientation calculate from joint positions using FK and 
        # used to monitor the difference with the desired pose from the agent.
        self._racket_pos_monitor = np.zeros(3, dtype=np.float32)
        self._racket_rpy_monitor = np.zeros(3, dtype=np.float32)




        # Segnalato dal SimulationManager quando reset_episode è completato
        # (palla posizionata, sim in pausa pronta a partire).
        self._episode_ready = False

        # Cache dell'ultimo risultato di step_sim, letta da get_reward_and_done()
        self._last_reward: float = 0.0
        self._last_episode_done: bool = False

        # ====== END OF INIT ============================================================

    # ============================================================
    # Callbacks: 
    #  - ball pose callback
    #  - racket pose callback
    #  - episode ready flag callback
    # ============================================================

    def _ball_cb(self, msg: PoseStamped):
        """Updates ball position from the pose message."""

        ball_pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(f'Ball Pose invalid: {ball_pos}.')
            return

        with self._lock:
            self._ball_pos = ball_pos.astype(np.float32)

    def _racket_cb(self, msg: PoseStamped):
        """Updates racket position and orientation (as RPY) from the pose message."""

        racket_pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(racket_pos)):
            self.get_logger().warning(f'Racket Pose invalid: {racket_pos}.')
            return

        quat = np.array(
            [
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            self.get_logger().warning(f'Racket quaternion invalid: {quat}.')
            return
        
        racket_rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=False)

        with self._lock:
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)

    def _episode_ready_cb(self, msg: Bool):
        with self._lock:
            self._episode_ready = bool(msg.data)

    # ============================================================
    # API exposed to the RL scripts:
    #  - get_state
    #  - get_reward_and_done
    #  - send_command
    #  - reset_episode
    #  - start_episode
    #  - step_simulation
    #  - wait_for_simulation_manager
    # ============================================================

    def get_state(self) -> np.ndarray:
        """
            Returns ball position and racket pose (position + orientation) as a single array:

            [ball_x, ball_y, ball_z,
             racket_x, racket_y, racket_z,
             racket_roll, racket_pitch, racket_yaw]
        """
        with self._lock:
            state = np.concatenate(
                [
                    self._ball_pos.copy(),
                    self._racket_pos.copy(),
                    self._racket_rpy.copy(),
                ]
            ).astype(np.float32)

        return state


    def get_reward_and_done(self) -> tuple[float, bool]:
        """
            Returns reward and episode done flag.
        """
        with self._lock:
            return self._last_reward, self._last_episode_done


    def send_command(self, target_pose: np.ndarray):
        """
            Converts the desired racket pose (position + orientation) into joint commands via inverse kinematics 
            and sends them to Gazebo.
        """
        target_pose = np.asarray(target_pose, dtype=np.float64).reshape(6)

        if not np.all(np.isfinite(target_pose)):
            self.get_logger().warning(
                f'Target pose invalid: {target_pose}. Command ignored.'
            )
            return

        try:
            joint_action, _ = kin.inverse_kinematics_pingpong(
                target_pose[:3],
                target_pose[3:],
            )
        except Exception as exc:
            self.get_logger().warning(
                f'IK failed for target_pose={target_pose}: {exc}. Command ignored.'
            )
            return

        joint_action = np.asarray(joint_action, dtype=np.float64).reshape(len(JOINT_NAMES))

        q_cmd = self._clip_joints(joint_action)

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)


    def reset_episode(self):
        """
            Calls the reset_episode service of the SimulationManager and waits
            for the ball to be positioned and the simulation to be paused and ready to start.
        """
        with self._lock:
            self._episode_ready = False

        self._call_trigger_service(
            self._reset_episode_client,
            'reset_episode',
        )

        deadline = time.time() + RESET_EPISODE_WAIT_DEADLINE

        while True:
            with self._lock:
                episode_ready = self._episode_ready

            if episode_ready:
                return

            if time.time() > deadline:
                raise RuntimeError(
                    'Timeout: episode not ready after reset_episode'
                )

            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

    def start_episode(self):
        """
            Calls the start_episode service (unpauses the simulation)
            Must be called after reset_episode.
        """
        self._call_trigger_service(
            self._start_episode_client,
            'start_episode',
        )

    def step_simulation(self, dt: float):
        """
            Calls the step_sim service to advance the simulation by dt seconds.
            Waits for the service response and updates the cached reward and done flag.
        """
        steps = max(1, int(dt / SIMULATION_STEP_SIZE))
        req = StepSim.Request()
        req.n_steps = steps

        future = self._step_sim_client.call_async(req)

        deadline = time.time() + STEP_SIMULATION_WAIT_DEADLINE
        while rclpy.ok() and not future.done():
            if time.time() > deadline:
                raise RuntimeError(f'step_sim: timeout dopo {STEP_SIMULATION_WAIT_DEADLINE}s')
            time.sleep(STEP_SIMULATION_WAIT_POLLING_TIME)

        result = future.result()
        if result is None:
            raise RuntimeError('step_sim: nessuna risposta')

        with self._lock:
            self._last_reward = float(result.reward)
            self._last_episode_done = bool(result.episode_done)

    def wait_for_simulation_manager(self, timeout: float = 60.0):
        """
            Waits for the SimulationManager services to be available.
            Must be called before the first reset.
        """
        services = [
            (self._reset_episode_client, 'reset_episode'),
            (self._start_episode_client, 'start_episode'),
            (self._step_sim_client, 'step_sim'),
        ]

        for client, name in services:
            if not client.wait_for_service(timeout_sec=timeout):
                raise RuntimeError(
                    f'Service {name} not available after {timeout}s'
                )

        return True

    # ============================================================
    # Utility methods:
    #  - _call_trigger_service
    #  - _clip_joints
    # ============================================================

    def _call_trigger_service(self, client, name: str, timeout: float = 1.0):
        """
            Calls a Trigger service in a blocking manner.

            Works if RosInterface is spun in a separate thread
            from the RosManager.
        """
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(
                f'Service {name} not available after {timeout}s'
            )

        future = client.call_async(Trigger.Request())

        deadline = time.time() + timeout

        while not future.done():
            if time.time() > deadline:
                raise RuntimeError(
                    f'Service {name}: timeout dopo {timeout}s'
                )

            time.sleep(0.01)

        result = future.result()

        if result is None:
            raise RuntimeError(
                f'Service {name} fallito: nessuna risposta'
            )

        if not result.success:
            raise RuntimeError(
                f'Service {name} fallito: {result.message}'
            )
        
        return result

    def _clip_joints(self, q: np.ndarray) -> np.ndarray:
        """
        Clips the joint angles to their limits defined in JOINT_LIMITS.
        """

        q_min = np.array(
            [JOINT_LIMITS[name][0] for name in JOINT_NAMES],
            dtype=np.float64,
        )
        q_max = np.array(
            [JOINT_LIMITS[name][1] for name in JOINT_NAMES],
            dtype=np.float64,
        )

        q = np.clip(
            q,
            q_min,
            q_max,
        )

        return q.astype(np.float32)


def main(args=None):
    rclpy.init(args=args)

    node = RosInterface()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()