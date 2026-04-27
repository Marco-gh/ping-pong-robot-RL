from random import randint

from pp_proj import kinematic_manip as dk
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from math import pi
import numpy as np

class ArmCommander(Node):
    def __init__(self):
        super().__init__('arm_commander')

        self.pub0 = self.create_publisher(Float64, '/arm/waist_joint/cmd_pos', 10)
        self.pub1 = self.create_publisher(Float64, '/arm/shoulder_joint/cmd_pos', 10)
        self.pub2 = self.create_publisher(Float64, '/arm/elbow_joint/cmd_pos', 10)
        self.pub3 = self.create_publisher(Float64, '/arm/x_wrist_joint/cmd_pos', 10)
        self.pub4 = self.create_publisher(Float64, '/arm/y_wrist_joint/cmd_pos', 10)
        self.pub5 = self.create_publisher(Float64, '/arm/z_wrist_joint/cmd_pos', 10)


        self.sub = self.create_subscription(
            JointState, '/arm/joint_state', self.joint_state_cb, 10
        )

        # self.m0 = Float64(data=0.0)
        # self.m1 = Float64(data=0.0)
        # self.m2 = Float64(data=0.0)
        # self.m3 = Float64(data=0.0)
        # self.m4 = Float64(data=0.0)
        # self.m5 = Float64(data=0.0)

        self.timer = self.create_timer(5, self.send_cmds)

    def send_cmds(self):
        # Example with random cmds
        # self.m0.data = randint(0, 100) / 100 * pi - pi / 2
        # self.m1.data = randint(0, 100) / 100 * pi - pi / 2
        # self.m2.data = randint(0, 100) / 100 * pi - pi / 2
        # self.m3.data = randint(0, 100) / 100 * 2 * pi - pi
        # self.m4.data = randint(0, 100) / 100 * 2 * pi - pi
        # self.m5.data = randint(0, 100) / 100 * 2 * pi - pi

        R_des = np.eye(3)

        target_pos = np.array([1.0, 0.0, 2.0], dtype=float)

        q_sol, ok, info = dk.inverse_kinematics_pingpong(
            target_pos=target_pos
        )

        self.get_logger().info(f'IK sol: {q_sol}, success={ok}, info={info}')

        msg0 = Float64(data=q_sol[0])
        msg1 = Float64(data=q_sol[1])
        msg2 = Float64(data=q_sol[2])
        msg3 = Float64(data=q_sol[3])
        msg4 = Float64(data=q_sol[4])
        msg5 = Float64(data=q_sol[5])

        self.pub0.publish(msg0)
        self.pub1.publish(msg1)
        self.pub2.publish(msg2)
        self.pub3.publish(msg3)
        self.pub4.publish(msg4)
        self.pub5.publish(msg5)

    def joint_state_cb(self, msg: JointState):
        pass
        # self.get_logger().info(f'names={msg.name}, pos={msg.position}')

def main():
    rclpy.init()
    node = ArmCommander()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()