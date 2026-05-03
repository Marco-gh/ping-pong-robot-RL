import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_msgs.msg import Float64
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger

class GazeboPingPongInterface(Node):
    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Robot joints
        # ============================================================

        self.joint_names = [
            'waist_joint',
            'shoulder_joint',
            'elbow_joint',
            'x_wrist_joint',
            'y_wrist_joint',
            'z_wrist_joint',
        ]

        self.n_joints = len(self.joint_names)

        self.q_min = np.array(
            [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6],
            dtype=np.float32
        )

        self.q_max = np.array(
            [3.14, 3.14, 3.14, 1.6, 1.6, 1.6],
            dtype=np.float32
        )

        # Publisher comandi giunti
        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                10
            )
            for name in self.joint_names
        ]

        # ============================================================
        # QoS per topic di stato
        # ============================================================

        qos_profile = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        # ============================================================
        # Subscribers stato ambiente
        # ============================================================

        self.ball_sub = self.create_subscription(
            PoseStamped,
            '/gazebo/ball_pose',
            self._ball_callback,
            qos_profile
        )

        self.racket_sub = self.create_subscription(
            PoseStamped,
            '/gazebo/racket_pose',
            self._racket_callback,
            qos_profile
        )

        # ============================================================
        # Clients verso SimulationManager
        # ============================================================

        self.reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode'
        )

        self.launch_ball_random_client = self.create_client(
            Trigger,
            '/simulation_manager/launch_random'
        )

        # ============================================================
        # Stato interno osservabile
        # ============================================================

        self.current_ball_pos = None
        self.current_ball_vel = None
        self.last_ball_time = None

        self.current_racket_pos = None
        self.current_racket_vel = None
        self.last_racket_time = None

        self.get_logger().info('GazeboPingPongInterface inizializzata.')

    # ============================================================
    # Callbacks
    # ============================================================

    def _ball_callback(self, msg: PoseStamped):
        pos = self._pose_to_array(msg)
        t = self._time_from_msg(msg)

        if self.current_ball_pos is not None and self.last_ball_time is not None:
            dt = t - self.last_ball_time

            if dt > 1e-6:
                vel = (pos - self.current_ball_pos) / dt
            else:
                vel = np.zeros(3, dtype=np.float32)
        else:
            vel = np.zeros(3, dtype=np.float32)

        self.current_ball_pos = pos
        self.current_ball_vel = vel.astype(np.float32)
        self.last_ball_time = t

    def _racket_callback(self, msg: PoseStamped):
        pos = self._pose_to_array(msg)
        t = self._time_from_msg(msg)

        if self.current_racket_pos is not None and self.last_racket_time is not None:
            dt = t - self.last_racket_time

            if dt > 1e-6:
                vel = (pos - self.current_racket_pos) / dt
            else:
                vel = np.zeros(3, dtype=np.float32)
        else:
            vel = np.zeros(3, dtype=np.float32)

        self.current_racket_pos = pos
        self.current_racket_vel = vel.astype(np.float32)
        self.last_racket_time = t

    # ============================================================
    # Metodi esposti all'environment RL
    # ============================================================

    def get_state(self):
        """
        Restituisce lo stato usato dall'agente RL:

            [racket_pos, racket_vel, ball_pos, ball_vel]

        Dimensione:
            3 + 3 + 3 + 3 = 12
        """
        rclpy.spin_once(self, timeout_sec=0.0)

        if (
            self.current_racket_pos is None
            or self.current_racket_vel is None
            or self.current_ball_pos is None
            or self.current_ball_vel is None
        ):
            return None

        state = np.concatenate(
            [
                self.current_racket_pos,
                self.current_racket_vel,
                self.current_ball_pos,
                self.current_ball_vel,
            ]
        ).astype(np.float32)

        return state

    def send_joint_positions(self, action):
        """
        Invia le posizioni desiderate ai 6 giunti del robot.

        action:
            array/list di dimensione 6
        """
        q_cmd = self._clip_joint_positions(action)

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def reset_episode(self):
        """
        Chiede al SimulationManager di resettare l'episodio.

        Il SimulationManager si occupa delreset simulazione:
            - reset pallina;
            - robot in home.
        """
        ok, msg = self._call_trigger_service(
            self.reset_episode_client,
            '/simulation_manager/reset_episode'
        )

        if not ok:
            self.get_logger().warn(f'Reset episodio fallito: {msg}')

        self._clear_cached_state()

        return ok, msg

    def launch_ball_random(self):
        """
        Chiede al SimulationManager di lanciare casualmente la pallina.
        """
        ok, msg = self._call_trigger_service(
            self.launch_ball_random_client,
            '/simulation_manager/launch_random'
        )

        if not ok:
            self.get_logger().warn(f'Lancio pallina fallito: {msg}')

        return ok, msg

    # ============================================================
    # Utility
    # ============================================================

    def _call_trigger_service(
        self,
        client,
        service_name,
        timeout_wait=2.0,
        timeout_call=5.0
    ):
        """
        Chiamata sincrona a un service Trigger.
        """
        if not client.wait_for_service(timeout_sec=timeout_wait):
            return False, f'servizio {service_name} non disponibile'

        request = Trigger.Request()
        future = client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=timeout_call
        )

        if not future.done():
            return False, f'timeout chiamata servizio {service_name}'

        result = future.result()

        if result is None:
            return False, f'nessuna risposta da {service_name}'

        return bool(result.success), str(result.message)

    def _clip_joint_positions(self, q):
        q = np.asarray(q, dtype=np.float32).reshape(self.n_joints)
        return np.clip(q, self.q_min, self.q_max)

    def _pose_to_array(self, msg: PoseStamped):
        return np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float32
        )

    def _time_from_msg(self, msg: PoseStamped):
        stamp = msg.header.stamp

        if stamp.sec == 0 and stamp.nanosec == 0:
            return self.get_clock().now().nanoseconds * 1e-9

        return float(stamp.sec) + float(stamp.nanosec) * 1e-9

    def _clear_cached_state(self):
        """
        Cancella lo stato salvato dopo un reset, così l'agente non usa
        osservazioni vecchie dell'episodio precedente.
        """
        self.current_ball_pos = None
        self.current_ball_vel = None
        self.last_ball_time = None

        self.current_racket_pos = None
        self.current_racket_vel = None
        self.last_racket_time = None

def main(args=None):
    rclpy.init(args=args)

    node = GazeboPingPongInterface()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()