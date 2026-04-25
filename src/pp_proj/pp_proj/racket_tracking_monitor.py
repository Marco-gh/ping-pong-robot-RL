import math
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64


class RacketTrackingMonitor(Node):
    def __init__(self):
        super().__init__('racket_tracking_monitor')

        # Same kinematic parameters used by the task-space controller.
        self.declare_parameter('shoulder_x', 1.60)
        self.declare_parameter('shoulder_y', 0.0)
        self.declare_parameter('shoulder_z', 1.60)
        self.declare_parameter('base_yaw', 0.0)
        self.declare_parameter('l1', 0.70)
        self.declare_parameter('l2', 0.70)
        self.declare_parameter('l3', 0.18)

        self.declare_parameter('report_period', 1.0)
        self.declare_parameter('window_size', 250)
        self.declare_parameter('warmup_seconds', 3.0)

        self.shoulder_x = float(self.get_parameter('shoulder_x').value)
        self.shoulder_y = float(self.get_parameter('shoulder_y').value)
        self.shoulder_z = float(self.get_parameter('shoulder_z').value)
        self.base_yaw = float(self.get_parameter('base_yaw').value)
        self.l1 = float(self.get_parameter('l1').value)
        self.l2 = float(self.get_parameter('l2').value)
        self.l3 = float(self.get_parameter('l3').value)

        report_period = float(self.get_parameter('report_period').value)
        window_size = int(self.get_parameter('window_size').value)
        self.warmup_seconds = float(self.get_parameter('warmup_seconds').value)

        self.latest_q: Optional[np.ndarray] = None
        self.latest_target_world: Optional[np.ndarray] = None

        self.error_window: Deque[float] = deque(maxlen=max(10, window_size))
        self.target_window: Deque[np.ndarray] = deque(maxlen=max(10, window_size))
        self.racket_window: Deque[np.ndarray] = deque(maxlen=max(10, window_size))
        self.start_time = self.get_clock().now()

        self.error_pub = self.create_publisher(Float64, '/racket/tracking_error', 10)
        self.rmse_pub = self.create_publisher(Float64, '/racket/tracking_rmse', 10)

        self.create_subscription(JointState, '/arm/joint_state', self.joint_state_cb, 10)
        self.create_subscription(PoseStamped, '/racket/target_pose', self.target_pose_cb, 10)

        self.timer = self.create_timer(report_period, self.report_cb)

    def joint_state_cb(self, msg: JointState) -> None:
        if len(msg.position) < 4:
            return
        self.latest_q = np.array(msg.position[:4], dtype=float)
        self.compute_and_store_error()

    def target_pose_cb(self, msg: PoseStamped) -> None:
        p = msg.pose.position
        self.latest_target_world = np.array([p.x, p.y, p.z], dtype=float)
        self.compute_and_store_error()

    def compute_and_store_error(self) -> None:
        if self.latest_q is None or self.latest_target_world is None:
            return

        elapsed = (self.get_clock().now() - self.start_time).nanoseconds * 1e-9
        if elapsed < self.warmup_seconds:
            return

        target_shoulder = self.world_to_shoulder_frame(self.latest_target_world)
        racket_shoulder = self.forward_kinematics_racket_shoulder(self.latest_q)
        err = float(np.linalg.norm(target_shoulder - racket_shoulder))
        self.error_window.append(err)
        self.target_window.append(target_shoulder)
        self.racket_window.append(racket_shoulder)
        self.error_pub.publish(Float64(data=err))

    def report_cb(self) -> None:
        if not self.error_window:
            self.get_logger().info('Tracking monitor waiting for target and joint state...')
            return

        err_array = np.array(self.error_window, dtype=float)
        rmse = float(np.sqrt(np.mean(err_array * err_array)))
        mean_err = float(np.mean(err_array))
        max_err = float(np.max(err_array))

        relative_rmse = float('nan')
        bias_rmse = float('nan')
        bias_norm = float('nan')
        bias_vec = np.zeros(3, dtype=float)
        if self.target_window and self.racket_window and len(self.target_window) == len(self.racket_window):
            target_arr = np.array(self.target_window, dtype=float)
            racket_arr = np.array(self.racket_window, dtype=float)

            # Constant geometric/frame mismatch estimate.
            bias_vec = np.mean(target_arr - racket_arr, axis=0)
            bias_norm = float(np.linalg.norm(bias_vec))
            bias_corrected_err = np.linalg.norm((target_arr - racket_arr) - bias_vec, axis=1)
            bias_rmse = float(np.sqrt(np.mean(bias_corrected_err * bias_corrected_err)))

            target_centered = target_arr - np.mean(target_arr, axis=0)
            racket_centered = racket_arr - np.mean(racket_arr, axis=0)
            rel_err = np.linalg.norm(target_centered - racket_centered, axis=1)
            relative_rmse = float(np.sqrt(np.mean(rel_err * rel_err)))

        self.rmse_pub.publish(Float64(data=rmse))
        self.get_logger().info(
            f'Tracking error | mean={mean_err:.4f} m, rmse={rmse:.4f} m, rel_rmse={relative_rmse:.4f} m, '
            f'bias_rmse={bias_rmse:.4f} m, bias=({bias_vec[0]:.3f}, {bias_vec[1]:.3f}, {bias_vec[2]:.3f}) m, '
            f'|bias|={bias_norm:.4f} m, max={max_err:.4f} m '
            f'(n={len(self.error_window)})'
        )

    def forward_kinematics_racket_shoulder(self, q: np.ndarray) -> np.ndarray:
        q0 = float(q[0])
        # joint1 and joint2 rotate around -Y in SDF, convert to math (+Y) convention.
        q1 = -float(q[1])
        q2 = -float(q[2])

        # Position in shoulder frame.
        r = self.l1 * math.cos(q1) + (self.l2 + self.l3) * math.cos(q1 + q2)
        z = self.l1 * math.sin(q1) + (self.l2 + self.l3) * math.sin(q1 + q2)
        x_local = r * math.cos(q0)
        y_local = r * math.sin(q0)
        z_local = z

        return np.array([x_local, y_local, z_local], dtype=float)

    def world_to_shoulder_frame(self, world_pos: np.ndarray) -> np.ndarray:
        dx = float(world_pos[0]) - self.shoulder_x
        dy = float(world_pos[1]) - self.shoulder_y
        dz = float(world_pos[2]) - self.shoulder_z

        c = math.cos(self.base_yaw)
        s = math.sin(self.base_yaw)
        xs = c * dx + s * dy
        ys = -s * dx + c * dy
        return np.array([xs, ys, dz], dtype=float)

    def rotate_shoulder_to_world(self, x: float, y: float, z: float) -> Tuple[float, float, float]:
        c = math.cos(self.base_yaw)
        s = math.sin(self.base_yaw)
        xw = c * x - s * y
        yw = s * x + c * y
        return xw, yw, z


def main() -> None:
    rclpy.init()
    node = RacketTrackingMonitor()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
