import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose

class BallPoseSub(Node):
    def __init__(self):
        super().__init__('ball_pose_sub')
        self.get_logger().info('LASEDE SUBSCRIBER')
        self.create_subscription(
            Pose,
            '/model/ping_pong_ball/pose',
            self.cb,
            10
        )

    def cb(self, msg):
        p = msg.position
        self.get_logger().info(
            f'Posizione pallina: x={p.x:.3f}, y={p.y:.3f}, z={p.z:.3f}'
        )

def main():
    rclpy.init()
    node = BallPoseSub()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()