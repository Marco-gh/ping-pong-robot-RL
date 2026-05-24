import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from pp_proj_interfaces.srv import StepSim
from scipy.spatial.transform import Rotation
import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import *
from pp_proj.ros_nodes.sim_logger import SimLogger

RESET_EPISODE_WAIT_DEADLINE = 5
RESET_EPISODE_WAIT_POLLING_TIME = 0.001

STEP_SIMULATION_WAIT_DEADLINE = 1

class RosInterface(Node):

    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Lock per accesso sicuro da callback ROS + env Gym
        # ============================================================

        self._lock = threading.Lock()

        # ============================================================
        # Publishers:
        #  - joint commands (to Gazebo)
        # ============================================================

        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/ros_interface/cmd/{name}',
                qos_reliable,
            )
            for name in JOINT_NAMES
        ]

        # ============================================================
        # Subscribers:
        #  - ball pose (from Gazebo)
        #  - racket pose (from Gazebo)
        #  - episode ready flag (from SimulationManager)
        # ============================================================

        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_best_effort,
        )

        self.create_subscription(
            TFMessage,
            '/world/ping_pong_world/dynamic_pose/info',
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
        #  - reset_episode (to SimulationManager)
        #  - step_sim (to SimulationManager)
        # ============================================================

        self._reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode',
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
        self._last_termination_reason: str = ''

        # Snapshot di ball/racket catturati subito dopo che step_sim risponde.
        # Usati da log_obs_comparison per confrontare con ciò che get_state restituisce all'env.
        self._ball_pos_post_step: np.ndarray = None
        self._racket_pos_post_step: np.ndarray = None
        self._racket_rpy_post_step: np.ndarray = None

        self._sim_logger = SimLogger(self.get_logger())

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
            # Writer: ROS Executor Thread (Gazebo topic) | Reader: Gym Main Thread (get_state)
            self._ball_pos = ball_pos.astype(np.float32)

    def _racket_cb(self, msg: TFMessage):
        """Extracts racket_link pose from the world dynamic_pose/info TFMessage.
        racket_link is always the last transform (child_frame_id is empty in this topic).
        """
        if not msg.transforms:
            return
        tf = msg.transforms[-1]
        t = tf.transform.translation
        r = tf.transform.rotation
        racket_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)
        if not np.all(np.isfinite(racket_pos)):
            return
        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            return
        racket_rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=False)
        with self._lock:
            # Writer: ROS Executor Thread (Gazebo topic) | Reader: Gym Main Thread (get_state)
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)

    def _episode_ready_cb(self, msg: Bool):
        with self._lock:
            # Writer: ROS Executor Thread (SimulationManager topic) | Reader: Gym Main Thread (reset_episode wait loop)
            self._episode_ready = bool(msg.data)

    # ============================================================
    # API exposed to the RL scripts:
    #  - get_state
    #  - get_reward_and_done
    #  - send_command
    #  - reset_episode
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
            # Reader: Gym Main Thread (get_state) | Writer: ROS Executor Thread (Gazebo topics - _ball_cb, _dynamic_pose_cb)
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
            for the ball to be positioned.
        """
        with self._lock:
            # Writer: Gym Main Thread (here) | Reader: Gym Main Thread (wait loop below), Writer: ROS Executor Thread (SimulationManager topic - _episode_ready_cb)
            self._episode_ready = False

        self._call_trigger_service(
            self._reset_episode_client,
            'reset_episode',
            timeout=15.0,
        )

        deadline = time.time() + RESET_EPISODE_WAIT_DEADLINE

        while True:
            with self._lock:
                # Reader: Gym Main Thread (wait loop) | Writer: ROS Executor Thread (SimulationManager topic - _episode_ready_cb)
                episode_ready = self._episode_ready

            if episode_ready:
                return

            if time.time() > deadline:
                raise RuntimeError(
                    'Timeout: episode not ready after reset_episode'
                )

            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

    def step_simulation(self, dt: float):
        """
            Calls the step_sim service to advance the simulation by dt seconds.
            Waits for the service response and updates the cached reward and done flag.
        """
        steps = max(1, int(dt / SIMULATION_STEP_SIZE))
        req = StepSim.Request()
        req.n_steps = steps

        event = threading.Event()
        future = self._step_sim_client.call_async(req)
        # Aggiunge una funzione chiamata quando il future è completato (ovvero quando
        # arriva la risposta del servizio) per sbloccare l'attesa.
        future.add_done_callback(lambda _: event.set())

        # Il thread rimane bloccato qui finché non arriva la risposta del servizio o non scade il timeout.
        # Messo in pause dal kernel : zero cicli di attesa attiva, solo sleep quando il servizio non ha
        # ancora risposto.
        if not event.wait(timeout=STEP_SIMULATION_WAIT_DEADLINE):
            raise RuntimeError(f'step_sim: timeout dopo {STEP_SIMULATION_WAIT_DEADLINE}s')

        result = future.result()
        if result is None:
            raise RuntimeError('step_sim: nessuna risposta')

        self._last_reward = float(result.reward)
        self._last_episode_done = bool(result.episode_done)
        self._last_termination_reason = result.message if result.episode_done else ''

        with self._lock:
            if self._ball_pos is not None:
                self._ball_pos_post_step = self._ball_pos.copy()
            if self._racket_pos is not None:
                self._racket_pos_post_step = self._racket_pos.copy()
            if self._racket_rpy is not None:
                self._racket_rpy_post_step = self._racket_rpy.copy()

    def wait_for_simulation_manager(self, timeout: float = 60.0):
        """
            Waits for the SimulationManager services to be available.
            Must be called before the first reset.
        """
        services = [
            (self._reset_episode_client, 'reset_episode'),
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

    def log_obs_comparison(self, ep: int, step: int, ball_env: np.ndarray,
                           rack_pos_env: np.ndarray, rack_rpy_env: np.ndarray):
        if (self._ball_pos_post_step is not None
                and self._racket_pos_post_step is not None
                and self._racket_rpy_post_step is not None):
            self._sim_logger.log_obs(
                ep, step,
                ball_env, self._ball_pos_post_step,
                rack_pos_env, self._racket_pos_post_step,
                rack_rpy_env, self._racket_rpy_post_step,
            )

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