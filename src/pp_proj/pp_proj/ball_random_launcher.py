import random

import rclpy
from rclpy.node import Node
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose


class BallLauncher(Node):
    def __init__(self):
        super().__init__('ball_launcher')

        self.pose_client = self.create_client(
            SetEntityPose,
            '/world/ping_pong_world/set_pose',
        )

        self.entity = Entity()
        self.entity.name = 'ping_pong_ball'
        self.entity.type = Entity.MODEL

        # Simulation and table geometry constants.
        self.dt = 0.01
        self.gravity = 9.81
        self.ball_radius = 0.02
        self.table_top_z = 0.76
        self.table_x_min = -1.37
        self.table_x_max = 1.37
        self.table_y_min = -0.7625
        self.table_y_max = 0.7625

        self.position = [0.0, 0.0, 0.0]
        self.velocity = [0.0, 0.0, 0.0]
        self.table_touch_count = 0
        self.shot_count = 0

        self.reset_ball(reason='startup')
        self.timer = self.create_timer(self.dt, self.update_ball)

    def reset_ball(self, reason: str) -> None:
        x0 = random.uniform(-1.25, -0.75)
        y0 = random.uniform(-0.55, 0.55)
        z0 = random.uniform(1.05, 1.25)

        target_x = random.uniform(0.55, 1.20)
        target_y = random.uniform(-0.55, 0.55)
        target_z = random.uniform(0.85, 1.05)
        flight_time = random.uniform(0.45, 0.75)

        vx = (target_x - x0) / flight_time
        vy = (target_y - y0) / flight_time
        vz = (target_z - z0 + 0.5 * self.gravity * (flight_time ** 2)) / flight_time

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]
        self.table_touch_count = 0
        self.shot_count += 1

        self.send_pose_request()
        self.get_logger().info(
            f'Shot {self.shot_count}: reset ({reason}), '
            f'pos=({x0:.2f}, {y0:.2f}, {z0:.2f}), '
            f'vel=({vx:.2f}, {vy:.2f}, {vz:.2f})'
        )

    def update_ball(self) -> None:
        self.velocity[2] -= self.gravity * self.dt

        self.position[0] += self.velocity[0] * self.dt
        self.position[1] += self.velocity[1] * self.dt
        self.position[2] += self.velocity[2] * self.dt

        if self._is_hitting_table():
            self.table_touch_count += 1
            self.position[2] = self.table_top_z + self.ball_radius
            restitution = random.uniform(0.82, 0.90)
            self.velocity[2] = -self.velocity[2] * restitution

            if self.table_touch_count >= 2:
                self.reset_ball(reason='second_table_touch')
                return

        if self.position[2] <= self.ball_radius:
            self.reset_ball(reason='floor_touch')
            return

        self.send_pose_request()

    def _is_hitting_table(self) -> bool:
        in_table_area = (
            self.table_x_min <= self.position[0] <= self.table_x_max
            and self.table_y_min <= self.position[1] <= self.table_y_max
        )
        reached_table_height = self.position[2] <= (self.table_top_z + self.ball_radius)
        moving_down = self.velocity[2] < 0.0
        return in_table_area and reached_table_height and moving_down

    def send_pose_request(self) -> None:
        if not self.pose_client.service_is_ready():
            self.get_logger().warn('SetEntityPose service not ready yet', throttle_duration_sec=2.0)
            return

        request = SetEntityPose.Request()
        request.entity = self.entity
        request.pose.position.x = self.position[0]
        request.pose.position.y = self.position[1]
        request.pose.position.z = max(self.position[2], self.ball_radius)
        request.pose.orientation.w = 1.0
        self.pose_client.call_async(request)


def main():
    rclpy.init()
    node = BallLauncher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
