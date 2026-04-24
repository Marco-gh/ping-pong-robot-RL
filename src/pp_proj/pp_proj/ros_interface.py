import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose


class RosInterface(Node):
    def __init__(self):
        super().__init__('ros_interface')

        self.n_joints = 4

        self.pub0 = self.create_publisher(Float64, '/arm/joint0/cmd_pos', 10)
        self.pub1 = self.create_publisher(Float64, '/arm/joint1/cmd_pos', 10)
        self.pub2 = self.create_publisher(Float64, '/arm/joint2/cmd_pos', 10)
        self.pub3 = self.create_publisher(Float64, '/arm/joint3/cmd_pos', 10)

        self.joint_state_sub = self.create_subscription(
            JointState, '/arm/joint_state', self.joint_state_cb, 10
        )

        self.ball_pose_sub = self.create_subscription(
            Pose, '/model/ping_pong_ball/pose', self.ball_pose_cb, 10
        )

        self.last_joint_pos = np.zeros(self.n_joints, dtype=np.float32)
        self.last_joint_vel = np.zeros(self.n_joints, dtype=np.float32)
        self.last_ball_pos = np.zeros(3, dtype=np.float32)

        self.joint_state_received = False
        self.ball_pose_received = False

        # Metti qui i limiti reali dei tuoi joint
        self.q_min = np.array([-3.14, -3.14, -3.14, -1.6], dtype=np.float32)
        self.q_max = np.array([ 3.14,  3.14,  3.14,  1.6], dtype=np.float32)

    def joint_state_cb(self, msg: JointState):
        n = min(self.n_joints, len(msg.position))
        if n > 0:
            self.last_joint_pos[:n] = np.array(msg.position[:n], dtype=np.float32)

        if len(msg.velocity) >= self.n_joints:
            self.last_joint_vel = np.array(msg.velocity[:self.n_joints], dtype=np.float32)
        else:
            self.last_joint_vel = np.zeros(self.n_joints, dtype=np.float32)

        self.joint_state_received = True

    def ball_pose_cb(self, msg: Pose):
        self.last_ball_pos = np.array(
            [msg.position.x, msg.position.y, msg.position.z],
            dtype=np.float32
        )
        self.ball_pose_received = True

    def send_joint_positions(self, q_cmd):
        q_cmd = np.asarray(q_cmd, dtype=np.float32)

        msgs = [Float64() for _ in range(4)]
        for i in range(4):
            msgs[i].data = float(q_cmd[i])

        self.pub0.publish(msgs[0])
        self.pub1.publish(msgs[1])
        self.pub2.publish(msgs[2])
        self.pub3.publish(msgs[3])

    def get_joint_state(self):
        if not self.joint_state_received:
            return None
        return {
            'position': self.last_joint_pos.copy(),
            'velocity': self.last_joint_vel.copy(),
        }

    def get_ball_pose(self):
        if not self.ball_pose_received:
            return None
        return self.last_ball_pos.copy()

    def reset_sim(self):
        # TODO
        pass

    def clip_joint_positions(self, q):
        q = np.asarray(q, dtype=np.float32)
        return np.clip(q, self.q_min, self.q_max)
