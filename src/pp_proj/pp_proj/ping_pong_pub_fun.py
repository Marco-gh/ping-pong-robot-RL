import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
import numpy as np
from pp_proj import kinematic_manip as dk
from math import cos, pi, sin

class ArmCommander(Node):
    def __init__(self):
        super().__init__('arm_commander')
        
        self.joint_names = [
            'waist_joint', 
            'shoulder_joint', 
            'elbow_joint', 
            'x_wrist_joint', 
            'y_wrist_joint', 
            'z_wrist_joint'
        ]

        self.pubs = [
            self.create_publisher(Float64, f'/arm/{name}/cmd_pos', 10) 
            for name in self.joint_names
        ]

        self.sub = self.create_subscription(
            JointState, 
            '/arm/joint_state', 
            self.joint_state_cb, 
            10
        )

        self.last_q_commanded = np.zeros(6)
        self.current_q_real = np.zeros(6)
        self.i = 0
        
        self.arr = [0, pi/6, pi/4, pi/3, pi/2, 2*pi/3, 3*pi/4, 5*pi/6, pi] 
        
        # self.timer = self.create_timer(1.5, self.send_cmds_kin_dir)
        self.timer = self.create_timer(1.5, self.send_cmds_kin_inv)

    def joint_state_cb(self, msg: JointState):
        """
        Callback per leggere la posizione reale dei giunti dal simulatore.
        """
        joint_data = dict(zip(msg.name, msg.position))
        try:
            self.current_q_real = np.array([
                joint_data.get(name, 0.0) for name in self.joint_names
            ])
        except Exception:
            pass

    def send_cmds_kin_dir(self):
        self.pubs[0].publish(Float64(data=0.0))
        self.pubs[1].publish(Float64(data=0.0))
        self.pubs[2].publish(Float64(data=0.0))
        self.pubs[3].publish(Float64(data=0.0))
        self.pubs[4].publish(Float64(data=0.0))
        self.pubs[5].publish(Float64(data=0.0))

    def send_cmds_kin_inv(self):
        """
        Calcola l'IK per il nuovo target e pubblica i comandi ai giunti.
        """
        moving_target = self.arr[self.i]
        target_pos = np.array([1.5, 0.0, 1.6])
        
        R_des = np.array([[1.0, 0.0, 0.0],
                          [0.0, cos(moving_target), -sin(moving_target)],
                          [0.0, sin(moving_target), cos(moving_target)]])

        q_sol = dk.inverse_kinematics_pingpong(target_pos, R_des)
        self.last_q_commanded = np.array(q_sol)

        for pub, val in zip(self.pubs, q_sol):
            pub.publish(Float64(data=float(val)))

        diff = self.last_q_commanded - self.current_q_real
        error_q = (diff + np.pi) % (2 * np.pi) - np.pi
        
        err_shoulder_deg = np.degrees(error_q[1])
        
        self.get_logger().info(
            f'Moving target: {moving_target:.2f}m | q: {q_sol} | Err Spalla: {err_shoulder_deg:.2f}°',
            throttle_duration_sec=1.0
        )

        self.i = (self.i + 1) % len(self.arr)

def main(args=None):
    rclpy.init(args=args)
    node = ArmCommander()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()