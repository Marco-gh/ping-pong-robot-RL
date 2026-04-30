import random
import numpy as np

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import Pose
from std_srvs.srv import Trigger

from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose


class BallManager(Node):
    def __init__(self):
        super().__init__('ball_manager')

        # Client verso Gazebo / ros_gz per impostare la posa della pallina
        self.pose_client = self.create_client(
            SetEntityPose,
            '/world/ping_pong_world/set_pose'
        )

        self.entity = Entity()
        self.entity.name = 'ping_pong_ball'
        self.entity.type = Entity.MODEL

        # Service esposti verso RosInterface
        self.reset_srv = self.create_service(
            Trigger,
            '/ball_manager/reset',
            self.handle_reset
        )

        self.launch_random_srv = self.create_service(
            Trigger,
            '/ball_manager/launch_random',
            self.handle_launch_random
        )

        # Subscriber opzionale alla posa reale della pallina
        self.ball_pose_sub = self.create_subscription(
            Pose,
            '/model/ping_pong_ball/pose',
            self.on_ball_pose,
            10
        )

        self.last_ball_pos = np.zeros(3, dtype=np.float32)
        self.ball_pose_received = False

        # Parametri simulazione pallina
        self.dt = 0.01
        self.gravity = 9.81
        self.ball_radius = 0.02

        # Geometria tavolo
        self.table_top_z = 0.76
        self.table_x_min = -1.37
        self.table_x_max = 1.37
        self.table_y_min = -0.7625
        self.table_y_max = 0.7625

        # Stato interno pallina
        self.position = [0.0, 0.0, 1.0]
        self.velocity = [0.0, 0.0, 0.0]

        self.active = False
        self.table_touch_count = 0
        self.shot_count = 0

        # Timer di aggiornamento traiettoria
        self.timer = self.create_timer(self.dt, self.update_ball)

        # Reset iniziale
        self.reset_ball(reason='startup')

        self.get_logger().info('BallManager pronto.')

    # ============================================================
    # Callback topic
    # ============================================================

    def on_ball_pose(self, msg: Pose):
        self.last_ball_pos = np.array(
            [msg.position.x, msg.position.y, msg.position.z],
            dtype=np.float32
        )
        self.ball_pose_received = True

    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset(self, request, response):
        self.reset_ball(reason='service_reset')
        response.success = True
        response.message = 'Pallina resettata.'
        return response

    def handle_launch_random(self, request, response):
        self.launch_random_ball(reason='service_launch_random')
        response.success = True
        response.message = 'Pallina lanciata randomicamente.'
        return response

    # ============================================================
    # Logica pallina
    # ============================================================

    def reset_ball(self, reason: str = 'reset'):
        """
        Resetta la pallina in una posizione ferma.
        Utile a inizio episodio.
        """
        self.position = [0.0, 0.0, 1.10]
        self.velocity = [0.0, 0.0, 0.0]

        self.active = False
        self.table_touch_count = 0

        self.send_pose_request()

        self.get_logger().info(
            f'Reset ball ({reason}): '
            f'pos=({self.position[0]:.2f}, {self.position[1]:.2f}, {self.position[2]:.2f})'
        )

    def launch_random_ball(self, reason: str = 'launch_random'):
        """
        Genera un lancio randomico della pallina verso la zona del robot.
        """
        x0 = random.uniform(-1.25, -0.75)
        y0 = random.uniform(-0.55, 0.55)
        z0 = random.uniform(1.05, 1.25)

        target_x = random.uniform(0.55, 1.20)
        target_y = random.uniform(-0.55, 0.55)
        target_z = random.uniform(0.85, 1.05)

        flight_time = random.uniform(0.45, 0.75)

        vx = (target_x - x0) / flight_time
        vy = (target_y - y0) / flight_time
        vz = (target_z - z0 + 0.5 * self.gravity * flight_time**2) / flight_time

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]

        self.active = True
        self.table_touch_count = 0
        self.shot_count += 1

        self.send_pose_request()

        self.get_logger().info(
            f'Shot {self.shot_count}: launch ({reason}), '
            f'pos=({x0:.2f}, {y0:.2f}, {z0:.2f}), '
            f'vel=({vx:.2f}, {vy:.2f}, {vz:.2f}), '
            f'target=({target_x:.2f}, {target_y:.2f}, {target_z:.2f})'
        )

    def update_ball(self):
        """
        Aggiorna cinematicamente la pallina solo quando active=True.
        """
        if not self.active:
            return

        # Integrazione semplice della dinamica verticale
        self.velocity[2] -= self.gravity * self.dt

        self.position[0] += self.velocity[0] * self.dt
        self.position[1] += self.velocity[1] * self.dt
        self.position[2] += self.velocity[2] * self.dt

        # Rimbalzo sul tavolo
        if self._is_hitting_table():
            self.table_touch_count += 1

            self.position[2] = self.table_top_z + self.ball_radius

            restitution = random.uniform(0.82, 0.90)
            self.velocity[2] = -self.velocity[2] * restitution

            if self.table_touch_count >= 2:
                self.reset_ball(reason='second_table_touch')
                return

        # Caduta a terra
        if self.position[2] <= self.ball_radius:
            self.reset_ball(reason='floor_touch')
            return

        self.send_pose_request()

    def _is_hitting_table(self) -> bool:
        in_table_area = (
            self.table_x_min <= self.position[0] <= self.table_x_max
            and self.table_y_min <= self.position[1] <= self.table_y_max
        )

        reached_table_height = self.position[2] <= self.table_top_z + self.ball_radius
        moving_down = self.velocity[2] < 0.0

        return in_table_area and reached_table_height and moving_down

    # ============================================================
    # Comunicazione con Gazebo
    # ============================================================

    def send_pose_request(self):
        if not self.pose_client.service_is_ready():
            self.get_logger().warn(
                'Gazebo SetEntityPose service non pronto.',
                throttle_duration_sec=2.0
            )
            return

        request = SetEntityPose.Request()
        request.entity = self.entity

        request.pose.position.x = float(self.position[0])
        request.pose.position.y = float(self.position[1])
        request.pose.position.z = float(max(self.position[2], self.ball_radius))

        request.pose.orientation.x = 0.0
        request.pose.orientation.y = 0.0
        request.pose.orientation.z = 0.0
        request.pose.orientation.w = 1.0

        self.pose_client.call_async(request)


def main(args=None):
    rclpy.init(args=args)

    node = BallManager()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()