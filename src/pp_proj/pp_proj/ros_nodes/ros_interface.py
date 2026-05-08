import numpy as np
import scipy.spatial.transform as st

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_msgs.msg import Float64
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState

import pp_proj.ros_nodes.kinematic as kin
import pp_proj.ros_nodes.kinematic_alt as kin_alt

class RosInterface(Node):
    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Robot joints
        # ============================================================

        self.joint_names = [
            'waist_joint',
            'shoulder_joint',
            'elbow_joint',
            'x_wrist_joint',
            'y_wrist_joint',
            'z_wrist_joint',
        ]

        self.n_joints = len(self.joint_names)

        self.q_min = np.array(
            [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6],
            dtype=np.float32
        )

        self.q_max = np.array(
            [3.14, 3.14, 3.14, 1.6, 1.6, 1.6],
            dtype=np.float32
        )

        # Publisher comandi giunti
        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                10
            )
            for name in self.joint_names
        ]

        # ============================================================
        # QoS per topic di stato
        # ============================================================

        qos_profile = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        # ============================================================
        # Topics from Gazebo subscribed
        # ============================================================

        self.ball_sub = self.create_subscription(
            PoseStamped,
            '/gazebo/ball_pose',
            self._ball_callback,
            qos_profile
        )

        self.racket_sub = self.create_subscription(
            PoseStamped,
            'model/manipulator_model/link/racket_link/pose',
            self._racket_pose_callback,
            qos_profile
        )

        self.joint_sub = self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_state_callback,
            qos_profile
        )

        # ============================================================
        # Service clients exposed by SimulationManager
        # ============================================================

        self.reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode'
        )

        self.start_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/start_episode',
        )

        # ============================================================
        # Stato interno osservabile
        # ============================================================

        self.current_ball_pos = None

        self.current_racket_pos = None
        self.current_racket_vel = None
        self.last_racket_time = None

        self.current_joint_state = None

        self.get_logger().info('RosInterface inizializzata.')

    # ============================================================
    # Callbacks
    # ============================================================
    # Methods called when new messages are received on the subscribed topics.

    
    def _ball_callback(self, msg: PoseStamped):
        """
            Updates the internal state of the ball when a new message is received.
            current_ball_pos: [x, y, z]
        """
        self.current_ball_pos = self._ball_pose_to_array(msg)


    def _racket_pose_callback(self, msg: PoseStamped):
        """
            Updates the internal state of the racket when a new message is received.
            Calculates velocity using finite differences based on the last known pose and time.
            current_racket_pos: [x, y, z, roll, pitch, yaw]
            current_racket_vel: [vx, vy, vz, v_roll, v_pitch, v_yaw]
        """
        pose_arr = self._racket_pose_to_array(msg)  # [x, y, z, qx, qy, qz, qw]
        pos = pose_arr[:3]
        quat = pose_arr[3:]
        
        # Convert quaternion to euler (roll, pitch, yaw)
        euler = st.Rotation.from_quat(quat).as_euler('xyz')
        current_kinematics = np.concatenate([pos, euler]).astype(np.float32)
        
        t = self._time_from_msg(msg)

        if self.current_racket_pos is not None and self.last_racket_time is not None:
            dt = t - self.last_racket_time

            if dt > 1e-6:
                vel_lin = (pos - self.current_racket_pos[:3]) / dt
                vel_ang = (euler - self.current_racket_pos[3:]) / dt
                vel = np.concatenate([vel_lin, vel_ang])
            else:
                vel = np.zeros(6, dtype=np.float32)
        else:
            vel = np.zeros(6, dtype=np.float32)

        self.current_racket_pos = current_kinematics
        self.current_racket_vel = vel.astype(np.float32)
        self.last_racket_time = t


    def _joint_state_callback(self, msg: JointState):
        """
            Updates the internal state of the robot's joints when a new message is received.
            current_joint_state: [q1, q2, q3, q4, q5, q6]
        """
        self.current_joint_state = [position for position in msg.position]

    # ============================================================
    # Methods exposed to the RL part
    # ============================================================

    def get_state(self):
        """
            Gives the current state of the environment as observed by the agent.

            [ball_x, ball_y, ball_z,
             racket_x, racket_y, racket_z, racket_roll, racket_pitch, racket_yaw]

            Size: 3 + 6 = 9
        """
        state = np.concatenate(
            [
                self.current_ball_pos,
                self.current_racket_pos
            ]
        ).astype(np.float32)

        return state


    def send_command(self, desired_racket_pose):
        """
            Sends the agent command converting the desired racket pose into joint positions 
            using inverse kinematics and publishing them to the appropriate topics.

            desired_racket_pose: [x, y, z, roll, pitch, yaw]
            q_cmd: [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
        """
        desired_position = desired_racket_pose[:3]
        desired_orientation = desired_racket_pose[3:]

        joint_action, computation_time = kin.inverse_kinematics_pingpong(
            desired_position, desired_orientation)
        
        # joint_action_alt, computation_time_alt = kin_alt.inverse_kinematics_pingpong(
        #    desired_position, desired_orientation, current_q=self.current_joint_state)

        q_cmd = self._clip_joint_positions(joint_action)

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)


    def reset_episode(self):
        """
            Sends a request to the SimulationManager to reset the episode.
        """

        request = Trigger.Request()
        self.reset_episode_client.call_async(request)


    def start_episode(self):
        """
            Sends a request to the SimulationManager to start the episode.
        """
        request = Trigger.Request()
        self.start_episode_client.call_async(request)

    def check_episode_done(self):
        """
            Placeholder for a method that checks if the episode is done.
            This could be implemented by subscribing to a topic or calling a service that provides this information.
        """
        terminated = False
        truncated = False
        return terminated, truncated

    def get_reward(self, state):
        """
            Placeholder for a method that computes the reward based on the current state.
            The actual implementation would depend on the specific reward function designed for the task.
        """
        reward = 0.0
        return reward


    # ============================================================
    # Utility
    # ============================================================

    def _clip_joint_positions(self, q):
        q = np.asarray(q, dtype=np.float32).reshape(self.n_joints)
        return np.clip(q, self.q_min, self.q_max)

    def _ball_pose_to_array(self, msg: PoseStamped):
        return np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float32
        )
    
    def _racket_pose_to_array(self, msg: PoseStamped):
        return np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ],
            dtype=np.float32
        )

    def _time_from_msg(self, msg: PoseStamped):
        stamp = msg.header.stamp

        if stamp.sec == 0 and stamp.nanosec == 0:
            return self.get_clock().now().nanoseconds * 1e-9

        return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def main(args=None):
    rclpy.init(args=args)

    node = RosInterface()

    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()