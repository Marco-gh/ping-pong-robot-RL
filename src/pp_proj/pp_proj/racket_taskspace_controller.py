import math
from typing import Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, TwistStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray


class RacketTaskspaceController(Node):
    def __init__(self):
        super().__init__('racket_taskspace_controller')

        # Shoulder frame in world coordinates and yaw of the arm base.
        self.declare_parameter('shoulder_x', 1.60)
        self.declare_parameter('shoulder_y', 0.0)
        self.declare_parameter('shoulder_z', 1.60)
        self.declare_parameter('base_yaw', 0.0)

        # Kinematic lengths from the SDF model.
        self.declare_parameter('l1', 0.70)
        self.declare_parameter('l2', 0.70)
        self.declare_parameter('l3', 0.18)

        self.declare_parameter('elbow_up', True)
        self.declare_parameter('damping', 0.05)
        self.declare_parameter('control_dt', 0.02)
        self.declare_parameter('max_joint_speed', 2.5)

        self.shoulder_x = float(self.get_parameter('shoulder_x').value)
        self.shoulder_y = float(self.get_parameter('shoulder_y').value)
        self.shoulder_z = float(self.get_parameter('shoulder_z').value)
        self.base_yaw = float(self.get_parameter('base_yaw').value)

        self.l1 = float(self.get_parameter('l1').value)
        self.l2 = float(self.get_parameter('l2').value)
        self.l3 = float(self.get_parameter('l3').value)

        self.elbow_up = bool(self.get_parameter('elbow_up').value)
        self.damping = float(self.get_parameter('damping').value)
        self.control_dt = float(self.get_parameter('control_dt').value)
        self.max_joint_speed = float(self.get_parameter('max_joint_speed').value)

        self.pub0 = self.create_publisher(Float64, '/arm/joint0/cmd_pos', 10)
        self.pub1 = self.create_publisher(Float64, '/arm/joint1/cmd_pos', 10)
        self.pub2 = self.create_publisher(Float64, '/arm/joint2/cmd_pos', 10)
        self.pub3 = self.create_publisher(Float64, '/arm/joint3/cmd_pos', 10)

        self.debug_qdot_pub = self.create_publisher(Float64MultiArray, '/arm/joint_cmd_vel_est', 10)

        self.create_subscription(JointState, '/arm/joint_state', self.joint_state_cb, 10)
        self.create_subscription(PoseStamped, '/racket/target_pose', self.target_pose_cb, 10)
        self.create_subscription(TwistStamped, '/racket/target_twist', self.target_twist_cb, 10)

        self.timer = self.create_timer(self.control_dt, self.control_step)

        self.q = np.zeros(4, dtype=float)
        self.q_initialized = False

        self.target_pos_arm: Optional[np.ndarray] = None
        self.target_roll: float = 0.0
        self.target_v_arm = np.zeros(3, dtype=float)

    def joint_state_cb(self, msg: JointState) -> None:
        if len(msg.position) < 4:
            return
        self.q[0] = float(msg.position[0])
        self.q[1] = float(msg.position[1])
        self.q[2] = float(msg.position[2])
        self.q[3] = float(msg.position[3])
        self.q_initialized = True

    def target_pose_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.target_pos_arm = self.world_to_shoulder_frame(p.x, p.y, p.z)
        self.target_roll = self.quat_to_roll(
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )

    def target_twist_cb(self, msg: TwistStamped) -> None:
        vx, vy, vz = self.rotate_world_vector_to_shoulder(
            msg.twist.linear.x,
            msg.twist.linear.y,
            msg.twist.linear.z,
        )
        self.target_v_arm[:] = [vx, vy, vz]

    def control_step(self) -> None:
        if not self.q_initialized or self.target_pos_arm is None:
            return

        ik_solution = self.solve_position_ik(self.target_pos_arm)
        if ik_solution is None:
            self.get_logger().warn('Target outside workspace, skipping command', throttle_duration_sec=1.0)
            return

        q0_des, q1_math_des, q2_math_des = ik_solution
        # joint1 and joint2 rotate around -Y in SDF, so convert from math (+Y) angles.
        q1_des = -q1_math_des
        q2_des = -q2_math_des
        q3_des = float(np.clip(self.target_roll, -1.6, 1.6))

        qdot_math = self.solve_velocity_ik(
            self.q[0],
            -self.q[1],
            -self.q[2],
            self.target_v_arm,
        )
        qdot_012 = np.array([qdot_math[0], -qdot_math[1], -qdot_math[2]], dtype=float)
        qdot_012 = np.clip(qdot_012, -self.max_joint_speed, self.max_joint_speed)

        # Blend position IK with differential IK for smoother tracking.
        q_cmd = np.array([q0_des, q1_des, q2_des, q3_des], dtype=float)
        q_ff = np.array([
            self.q[0] + qdot_012[0] * self.control_dt,
            self.q[1] + qdot_012[1] * self.control_dt,
            self.q[2] + qdot_012[2] * self.control_dt,
            q3_des,
        ])
        q_out = 0.6 * q_cmd + 0.4 * q_ff

        self.pub0.publish(Float64(data=float(q_out[0])))
        self.pub1.publish(Float64(data=float(q_out[1])))
        self.pub2.publish(Float64(data=float(q_out[2])))
        self.pub3.publish(Float64(data=float(q_out[3])))

        self.debug_qdot_pub.publish(
            Float64MultiArray(data=[float(qdot_012[0]), float(qdot_012[1]), float(qdot_012[2]), 0.0])
        )

    def solve_position_ik(self, pos_arm: np.ndarray) -> Optional[Tuple[float, float, float]]:
        x, y, z = float(pos_arm[0]), float(pos_arm[1]), float(pos_arm[2])

        q0 = math.atan2(y, x)
        planar_r = math.hypot(x, y)

        # Wrist center approximation on the planar chain.
        rw = planar_r - self.l3
        zw = z

        d = (rw * rw + zw * zw - self.l1 * self.l1 - self.l2 * self.l2) / (2.0 * self.l1 * self.l2)
        d = max(-1.0, min(1.0, d))

        sin_term_sq = 1.0 - d * d
        if sin_term_sq < 0.0:
            return None

        sin_term = math.sqrt(sin_term_sq)
        if not self.elbow_up:
            sin_term = -sin_term

        q2 = math.atan2(sin_term, d)
        q1 = math.atan2(zw, rw) - math.atan2(self.l2 * sin_term, self.l1 + self.l2 * d)

        return q0, q1, q2

    def solve_velocity_ik(self, q0: float, q1: float, q2: float, v_target: np.ndarray) -> np.ndarray:
        j = self.compute_jacobian_3x3(q0, q1, q2)

        jj_t = j @ j.T
        reg = (self.damping ** 2) * np.eye(3)
        inv_term = np.linalg.inv(jj_t + reg)
        qdot = j.T @ (inv_term @ v_target.reshape((3, 1)))
        return qdot.flatten()

    def compute_jacobian_3x3(self, q0: float, q1: float, q2: float) -> np.ndarray:
        c0 = math.cos(q0)
        s0 = math.sin(q0)
        c1 = math.cos(q1)
        s1 = math.sin(q1)
        c12 = math.cos(q1 + q2)
        s12 = math.sin(q1 + q2)

        l23 = self.l2 + self.l3
        r = self.l1 * c1 + l23 * c12
        dr_dq1 = -self.l1 * s1 - l23 * s12
        dr_dq2 = -l23 * s12

        j = np.array([
            [-s0 * r, c0 * dr_dq1, c0 * dr_dq2],
            [c0 * r, s0 * dr_dq1, s0 * dr_dq2],
            [0.0, self.l1 * c1 + l23 * c12, l23 * c12],
        ], dtype=float)
        return j

    def world_to_shoulder_frame(self, xw: float, yw: float, zw: float) -> np.ndarray:
        dx = xw - self.shoulder_x
        dy = yw - self.shoulder_y
        dz = zw - self.shoulder_z

        xr, yr, zr = self.rotate_world_vector_to_shoulder(dx, dy, dz)
        return np.array([xr, yr, zr], dtype=float)

    def rotate_world_vector_to_shoulder(self, vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
        c = math.cos(self.base_yaw)
        s = math.sin(self.base_yaw)
        xr = c * vx + s * vy
        yr = -s * vx + c * vy
        return xr, yr, vz

    @staticmethod
    def quat_to_roll(x: float, y: float, z: float, w: float) -> float:
        sinr_cosp = 2.0 * (w * x + y * z)
        cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
        return math.atan2(sinr_cosp, cosr_cosp)


def main() -> None:
    rclpy.init()
    node = RacketTaskspaceController()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
