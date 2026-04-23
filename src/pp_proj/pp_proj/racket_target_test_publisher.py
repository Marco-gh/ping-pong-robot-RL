import math

import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node


class RacketTargetTestPublisher(Node):
    def __init__(self):
        super().__init__('racket_target_test_publisher')

        self.declare_parameter('publish_rate', 50.0)
        self.declare_parameter('center_x', 1.05)
        self.declare_parameter('center_y', 0.0)
        self.declare_parameter('center_z', 1.05)
        self.declare_parameter('radius_y', 0.12)
        self.declare_parameter('radius_z', 0.10)
        self.declare_parameter('frequency_hz', 0.25)

        self.publish_rate = float(self.get_parameter('publish_rate').value)
        self.center_x = float(self.get_parameter('center_x').value)
        self.center_y = float(self.get_parameter('center_y').value)
        self.center_z = float(self.get_parameter('center_z').value)
        self.radius_y = float(self.get_parameter('radius_y').value)
        self.radius_z = float(self.get_parameter('radius_z').value)
        self.freq = float(self.get_parameter('frequency_hz').value)

        self.pose_pub = self.create_publisher(PoseStamped, '/racket/target_pose', 10)
        self.twist_pub = self.create_publisher(TwistStamped, '/racket/target_twist', 10)

        self.start_time = self.get_clock().now()
        self.timer = self.create_timer(1.0 / self.publish_rate, self.publish_targets)

        self.get_logger().info(
            'Racket target test publisher started: circular trajectory on Y-Z plane'
        )

    def publish_targets(self) -> None:
        now = self.get_clock().now()
        t = (now - self.start_time).nanoseconds * 1e-9

        omega = 2.0 * math.pi * self.freq

        y = self.center_y + self.radius_y * math.cos(omega * t)
        z = self.center_z + self.radius_z * math.sin(omega * t)
        x = self.center_x

        vy = -self.radius_y * omega * math.sin(omega * t)
        vz = self.radius_z * omega * math.cos(omega * t)
        vx = 0.0

        pose = PoseStamped()
        pose.header.stamp = now.to_msg()
        pose.header.frame_id = 'world'
        pose.pose.position.x = x
        pose.pose.position.y = y
        pose.pose.position.z = z
        pose.pose.orientation.w = 1.0

        twist = TwistStamped()
        twist.header.stamp = now.to_msg()
        twist.header.frame_id = 'world'
        twist.twist.linear.x = vx
        twist.twist.linear.y = vy
        twist.twist.linear.z = vz

        self.pose_pub.publish(pose)
        self.twist_pub.publish(twist)


def main() -> None:
    rclpy.init()
    node = RacketTargetTestPublisher()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
