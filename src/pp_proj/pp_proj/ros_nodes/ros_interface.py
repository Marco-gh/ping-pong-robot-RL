import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from ros_gz_interfaces.srv import ControlWorld
from tf2_msgs.msg import TFMessage
from pp_proj_interfaces.msg import StepInfo
from scipy.spatial.transform import Rotation
import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import *

RESET_EPISODE_WAIT_DEADLINE = 5
RESET_EPISODE_WAIT_POLLING_TIME = 0.001

# Timeout di sicurezza per step_simulation(): se il SimulationManager non pubblica
# entro questo tempo qualcosa è andato storto (simulation bloccata, reset in corso, ecc.)
STEP_INFO_TIMEOUT = 1.0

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

        self.create_subscription(
            StepInfo,
            '/simulation_manager/step_info',
            self._step_info_cb,
            qos_reliable,
        )

        # ============================================================
        # Service clients:
        #  - reset_episode (to SimulationManager)
        #  - world control (Gazebo unpause watchdog)
        # ============================================================

        self._reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode',
        )
        self._control_world_client = self.create_client(
            ControlWorld,
            '/world/ping_pong_world/control',
        )

        # ============================================================
        # Internal variables
        # ============================================================

        # Pose state (aggiornato dai callback ROS)
        self._ball_pos = np.zeros(3, dtype=np.float32)
        self._racket_pos = np.zeros(3, dtype=np.float32)
        self._racket_rpy = np.zeros(3, dtype=np.float32)

        # Velocità stimate via differenze finite + EMA (α=0.8)
        self._ball_vel = np.zeros(3, dtype=np.float32)
        self._racket_vel = np.zeros(3, dtype=np.float32)
        self._racket_angvel = np.zeros(3, dtype=np.float32)

        # Stato precedente per le differenze finite
        self._ball_prev_pos: np.ndarray | None = None
        self._ball_prev_time: float = 0.0
        self._racket_prev_pos: np.ndarray | None = None
        self._racket_prev_rpy: np.ndarray | None = None
        self._racket_prev_time: float = 0.0

        # Segnalato dal SimulationManager quando reset_episode è completato
        self._episode_ready = False

        # Cache dell'ultimo StepInfo ricevuto da SimulationManager
        self._last_reward: float = 0.0
        self._last_episode_done: bool = False
        self._last_termination_reason: str = ''
        # Event sbloccato ogni volta che arriva un nuovo StepInfo (usato da step_simulation)
        self._step_info_event = threading.Event()

        # ====== END OF INIT ============================================================

    # ============================================================
    # Callbacks: 
    #  - ball pose callback
    #  - racket pose callback
    #  - episode ready flag callback
    # ============================================================

    def _ball_cb(self, msg: PoseStamped):
        """Updates ball position and estimates ball velocity via finite differences (EMA α=0.8)."""
        ball_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(f'Ball Pose invalid: {ball_pos}.')
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        with self._lock:
            if self._ball_prev_pos is not None:
                dt = now - self._ball_prev_time
                if 1e-4 < dt < 0.5:
                    vel = (ball_pos - self._ball_prev_pos) / dt
                    self._ball_vel = (0.8 * vel + 0.2 * self._ball_vel).astype(np.float32)
            self._ball_pos = ball_pos.astype(np.float32)
            self._ball_prev_pos = ball_pos.copy()
            self._ball_prev_time = now

    def _racket_cb(self, msg: TFMessage):
        """Extracts racket_link pose and estimates linear/angular velocity via finite differences (EMA α=0.8)."""
        if not msg.transforms:
            return
        tf = next(
            (candidate for candidate in msg.transforms
             if getattr(candidate, 'child_frame_id', '').endswith('racket_link')),
            msg.transforms[-1],
        )
        t = tf.transform.translation
        r = tf.transform.rotation
        racket_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)
        if not np.all(np.isfinite(racket_pos)):
            return
        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            return
        racket_rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=False)

        now = self.get_clock().now().nanoseconds * 1e-9
        with self._lock:
            if self._racket_prev_pos is not None:
                dt = now - self._racket_prev_time
                if 1e-4 < dt < 0.5:
                    vel = (racket_pos - self._racket_prev_pos) / dt
                    drpy = racket_rpy - self._racket_prev_rpy
                    drpy = (drpy + np.pi) % (2 * np.pi) - np.pi  # wrap to [-π, π]
                    angvel = drpy / dt
                    self._racket_vel    = (0.8 * vel    + 0.2 * self._racket_vel).astype(np.float32)
                    self._racket_angvel = (0.8 * angvel + 0.2 * self._racket_angvel).astype(np.float32)
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)
            self._racket_prev_pos  = racket_pos.copy()
            self._racket_prev_rpy  = racket_rpy.copy()
            self._racket_prev_time = now

    def _episode_ready_cb(self, msg: Bool):
        with self._lock:
            self._episode_ready = bool(msg.data)

    def _step_info_cb(self, msg: StepInfo):
        """Riceve reward + done pubblicati dal timer real-time di SimulationManager."""
        with self._lock:
            self._last_reward = float(msg.reward)
            self._last_episode_done = bool(msg.episode_done)
            self._last_termination_reason = msg.message if msg.episode_done else ''
        self._step_info_event.set()

    # ============================================================
    # API exposed to the inference loop (main.py)
    # ============================================================

    def get_full_state(self) -> np.ndarray:
        """
        Returns 18-D observation matching MuJoCo training format (raw units):
            [ball_pos(3), ball_vel(3), racket_pos(3), racket_rpy(3), racket_vel(3), racket_angvel(3)]
        Units: m, m/s, rad, rad/s.
        """
        with self._lock:
            return np.concatenate([
                self._ball_pos.copy(),
                self._ball_vel.copy(),
                self._racket_pos.copy(),
                self._racket_rpy.copy(),
                self._racket_vel.copy(),
                self._racket_angvel.copy(),
            ]).astype(np.float32)


    def get_reward_and_done(self) -> tuple[float, bool]:
        """Returns reward and episode done flag from the last StepInfo message."""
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
        Chiama il servizio reset_episode di SimulationManager e aspetta
        che la pallina venga posizionata (episode_ready).
        Cancella anche l'event step_info per evitare stale signals del
        vecchio episodio.
        """
        with self._lock:
            self._episode_ready = False
            self._last_reward = 0.0
            self._last_episode_done = False
            self._last_termination_reason = ''
            # Resetta lo stato per la stima delle velocità: evita che l'EMA
            # dell'episodio precedente contamini il primo passo del nuovo.
            self._ball_prev_pos = None
            self._ball_prev_time = 0.0
            self._ball_vel = np.zeros(3, dtype=np.float32)
            self._racket_prev_pos = None
            self._racket_prev_time = 0.0
            self._racket_vel    = np.zeros(3, dtype=np.float32)
            self._racket_angvel = np.zeros(3, dtype=np.float32)
        self._step_info_event.clear()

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
        Modalità real-time: si blocca finché SimulationManager non pubblica
        il prossimo StepInfo (reward + done) sul topic simulation_manager/step_info.
        dt è usato come timeout minimo di sicurezza (5× per margine).
        """
        self._unpause_world()
        self._step_info_event.clear()
        timeout = max(dt * 5, STEP_INFO_TIMEOUT)
        if not self._step_info_event.wait(timeout=timeout):
            self.get_logger().warning(
                f'step_simulation: nessun StepInfo ricevuto entro {timeout:.2f}s.'
            )
            self._unpause_world()
            self._step_info_event.wait(timeout=0.5)

    def wait_for_simulation_manager(self, timeout: float = 60.0):
        """Aspetta che il servizio reset_episode di SimulationManager sia disponibile."""
        if not self._reset_episode_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(
                f'Service reset_episode not available after {timeout}s'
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

    def _unpause_world(self):
        """Try to keep Gazebo running; harmless if it is already unpaused."""
        if not self._control_world_client.wait_for_service(timeout_sec=0.2):
            return

        req = ControlWorld.Request()
        req.world_control.pause = False
        future = self._control_world_client.call_async(req)
        deadline = time.time() + 0.5
        while not future.done() and time.time() < deadline:
            time.sleep(0.01)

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