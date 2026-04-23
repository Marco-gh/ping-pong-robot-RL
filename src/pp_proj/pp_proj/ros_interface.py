import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose

class RosInterface(Node):
    def __init__(self):
        super().__init__('ros_interface')
        
        self.pub0 = self.create_publisher(Float64, '/arm/joint0/cmd_pos', 10)
        self.pub1 = self.create_publisher(Float64, '/arm/joint1/cmd_pos', 10)
        self.pub2 = self.create_publisher(Float64, '/arm/joint2/cmd_pos', 10)
        self.pub3 = self.create_publisher(Float64, '/arm/joint3/cmd_pos', 10)

        self.joint_state_sub = self.create_subscription(
            JointState, '/arm/joint_state', self.joint_state_cb, 10)

        self.create_subscription(
            Pose, '/model/ping_pong_ball/pose', self.cb, 10 )

    def send_joint_positions(self, q_cmd):
        self.pub0.publish(q_cmd[0])
        self.pub1.publish(q_cmd[1])
        self.pub2.publish(q_cmd[2])
        self.pub3.publish(q_cmd[3])

    def get_joint_state(self):
        return self.joint_state_sub

    def get_ball_pose(self):
        return self.ball_pose_sub

    def reset_sim(self):
        # TODO: magari su un topic/servizio di reset
        pass

    def clip_joint_positions(self, q):
        # TODO: Implement joint position clipping
        pass