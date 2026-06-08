from __future__ import annotations

from enum import Enum, auto
import threading
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseStamped, Twist, TwistStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from pp_proj_interfaces.msg import StepInfo
from pp_proj_interfaces.srv import SetBallState
from scipy.spatial.transform import Rotation

import pp_proj.ros_nodes.ballistic_generator as bg
from pp_proj.launch.config import (
    JOINT_LIMITS,
    JOINT_NAMES,
    ROBOT_BASE_ROTATION,
    ROBOT_BASE_X,
    ROBOT_BASE_Y,
    ROBOT_BASE_Z,
    qos_best_effort,
    qos_reliable,
)
from pp_proj.ros_nodes.joints import wrap_pi
from pp_proj.ros_nodes.referee import PingPongReferee
from pp_proj.ros_nodes.sim_logger import SimLogger


class Phase(Enum):
    IDLE = auto()
    HOMING = auto()
    READY = auto()
    STARTING = auto()
    ACTIVE = auto()
    DONE = auto()


CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ

HOME_QPOS = np.array([0.0, -0.5, 1.8, 0.0, 0.0, -3.14], dtype=np.float64)
JOINT_LOW = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES], dtype=np.float64)
JOINT_HIGH = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES], dtype=np.float64)
HOME_TOL = np.array([0.08, 0.08, 0.08, 0.15, 0.15, 0.15], dtype=np.float64)

HOMING_SECONDS = 2.0
HOME_HOLD_SECONDS = 1.2
SAFE_BALL_POS = np.array([-0.685, 0.0, 1.80], dtype=np.float64)


class SimulationManager(Node):
    """Episode manager for real-time Gazebo evaluation.

    The robot is brought home through its normal joint controllers. The ball is
    paused at the sampled initial state until RosInterface sends the first policy
    command and calls /simulation_manager/start_episode.
    """

    def __init__(self):
        super().__init__('simulation_manager')

        self.phase = Phase.IDLE
        self._lock = threading.Lock()
        self._state_group = MutuallyExclusiveCallbackGroup()
        self._srv_group = ReentrantCallbackGroup()

        self._shot = 0
        self._step = 0
        self._racket_hit = False
        self._terminal_reward = 0.0
        self._terminal_published = False

        self._ball_pos: np.ndarray | None = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._ball_time: float | None = None
        self._reset_ball_time_threshold = 0.0

        self._racket_pos: np.ndarray | None = None
        self._racket_vel = np.zeros(3, dtype=np.float64)
        self._prev_racket_pos: np.ndarray | None = None
        self._prev_racket_time: float | None = None

        self._actual_joints = np.full(6, np.nan, dtype=np.float64)
        self._actual_joints_received = False

        self.expected_p0: np.ndarray | None = None
        self.expected_v0: np.ndarray | None = None
        self.expected_p_target: np.ndarray | None = None

        self.declare_parameter('enable_file_logs', False)
        enable_file_logs = bool(self.get_parameter('enable_file_logs').value)
        self._sim_logger = SimLogger(self.get_logger()) if enable_file_logs else None
        self._referee = PingPongReferee(self.get_logger(), self._sim_logger)

        self._episode_ready_pub = self.create_publisher(Bool, '/simulation_manager/episode_ready', qos_reliable)
        self._racket_hit_pub = self.create_publisher(Bool, '/simulation_manager/racket_hit', qos_reliable)
        self._step_info_pub = self.create_publisher(StepInfo, '/simulation_manager/step_info', qos_reliable)
        self._initial_ball_pose_pub = self.create_publisher(PoseStamped, '/simulation_manager/initial_ball_pose', qos_reliable)
        self._initial_ball_twist_pub = self.create_publisher(TwistStamped, '/simulation_manager/initial_ball_twist', qos_reliable)
        self._joint_cmd_pubs = [
            self.create_publisher(Float64, f'/ros_interface/cmd/{name}', qos_reliable)
            for name in JOINT_NAMES
        ]

        self.create_subscription(JointState, '/arm/joint_state', self._joint_state_cb, qos_best_effort, callback_group=self._state_group)
        self.create_subscription(PoseStamped, '/model/ping_pong_ball/pose', self._ball_cb, qos_best_effort, callback_group=self._state_group)
        self.create_subscription(TFMessage, '/world/ping_pong_world/dynamic_pose/info', self._racket_cb, qos_best_effort, callback_group=self._state_group)
        self.create_subscription(Contacts, '/ball/contacts', self._contacts_cb, qos_best_effort, callback_group=self._state_group)
        self.create_subscription(
            Contacts,
            '/world/ping_pong_world/model/ping_pong_ball/link/ball_link/sensor/ball_contact_sensor/contact',
            self._contacts_cb,
            qos_best_effort,
            callback_group=self._state_group,
        )

        self.set_ball_state_client = self.create_client(SetBallState, '/ball/set_state', callback_group=self._srv_group)
        self.control_world_client = self.create_client(ControlWorld, '/world/ping_pong_world/control', callback_group=self._srv_group)
        self.reset_robot_home_client = self.create_client(Trigger, '/manipulator/reset_home', callback_group=self._srv_group)

        self.create_service(Trigger, '/simulation_manager/reset_episode', self._reset_episode_handler, callback_group=self._srv_group)
        self.create_service(Trigger, '/simulation_manager/start_episode', self._start_episode_handler, callback_group=self._srv_group)
        self.create_timer(CONTROL_DT, self._control_tick, callback_group=self._state_group)

        self.get_logger().info('SimulationManager ready.')

    # ------------------------------------------------------------------
    # State callbacks
    # ------------------------------------------------------------------

    def _joint_state_cb(self, msg: JointState):
        if not msg.name or not msg.position:
            return

        index = {name: i for i, name in enumerate(JOINT_NAMES)}
        q = self._actual_joints.copy()
        seen = set()

        for name, position in zip(msg.name, msg.position):
            joint_name = name.split('::')[-1]
            if joint_name not in index:
                continue
            value = float(position)
            if not np.isfinite(value):
                raise ValueError(f'Invalid joint state for {joint_name}: {value}')
            q[index[joint_name]] = value
            seen.add(index[joint_name])

        if not seen:
            return

        with self._lock:
            self._actual_joints = np.clip(q, JOINT_LOW, JOINT_HIGH)
            if len(seen) == len(JOINT_NAMES):
                self._actual_joints_received = True

    def _ball_cb(self, msg: PoseStamped):
        now = self._stamp_to_sec(msg.header.stamp)
        if now <= self._reset_ball_time_threshold:
            return

        pos = self._vec3([msg.pose.position.x, msg.pose.position.y, msg.pose.position.z], 'ball pose')

        with self._lock:
            first_pose = self._ball_pos is None
            if self._ball_pos is not None and self._ball_time is not None:
                dt = now - self._ball_time
                if dt > 1e-6:
                    self._ball_vel = (pos - self._ball_pos) / dt
            self._ball_pos = pos
            self._ball_time = now

        if self.phase == Phase.STARTING:
            self.phase = Phase.ACTIVE

        if (
            first_pose
            and self.expected_p0 is not None
            and self.phase in (Phase.STARTING, Phase.ACTIVE)
            and self._sim_logger is not None
        ):
            self._sim_logger.log_start_pose(self._shot, self.expected_p0, pos)

    def _racket_cb(self, msg: TFMessage):
        if not msg.transforms:
            return

        tf = next(
            (item for item in msg.transforms if getattr(item, 'child_frame_id', '').endswith('racket_link')),
            msg.transforms[-1],
        )
        t = tf.transform.translation
        r = tf.transform.rotation

        pos_model = self._vec3([t.x, t.y, t.z], 'racket position')
        quat_model = np.asarray([r.x, r.y, r.z, r.w], dtype=np.float64)
        if not np.all(np.isfinite(quat_model)) or np.linalg.norm(quat_model) < 1e-8:
            raise ValueError(f'Invalid racket quaternion: {quat_model}')

        base_t = np.array([ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z], dtype=np.float64)
        rot_model_world = Rotation.from_matrix(np.asarray(ROBOT_BASE_ROTATION, dtype=np.float64))
        pos = base_t + rot_model_world.as_matrix() @ pos_model
        now = self._stamp_to_sec(tf.header.stamp) or self._ball_time

        with self._lock:
            if self._prev_racket_pos is not None and self._prev_racket_time is not None and now is not None:
                dt = now - self._prev_racket_time
                if dt > 1e-6:
                    self._racket_vel = (pos - self._prev_racket_pos) / dt
            self._racket_pos = pos
            self._prev_racket_pos = pos.copy()
            self._prev_racket_time = now

    def _contacts_cb(self, msg: Contacts):
        if self.phase != Phase.ACTIVE or not msg.contacts:
            return

        if not self._racket_hit and self._contains_racket_hit(msg.contacts):
            self._set_racket_hit(True)

        done, reason, reward = self._referee.process_contacts(msg.contacts, self._step)
        if done:
            # Publish the terminal StepInfo immediately. Waiting for the next
            # timer tick can lose a race with the RL loop: the contact callback
            # may set DONE just after a non-terminal reward tick, leaving the
            # runner waiting for a StepInfo that will not arrive in time.
            self._terminal_reward = float(reward)
            self._referee.termination_reason = reason
            self.phase = Phase.DONE
            if not self._terminal_published:
                self._publish_step_info(self._terminal_reward, True, reason)
                self._terminal_published = True

    # ------------------------------------------------------------------
    # Control tick
    # ------------------------------------------------------------------

    def _control_tick(self):
        self._publish_bool(self._racket_hit_pub, self._racket_hit)

        if self.phase == Phase.DONE:
            if not self._terminal_published:
                self._publish_step_info(self._terminal_reward, True, self._referee.termination_reason)
                self._terminal_published = True
            return

        if self.phase != Phase.ACTIVE:
            return

        self._referee.reset_step_contacts()
        self._step += 1

        with self._lock:
            ball_pos = None if self._ball_pos is None else self._ball_pos.copy()
            ball_vel = self._ball_vel.copy()
            racket_pos = None if self._racket_pos is None else self._racket_pos.copy()
            racket_vel = self._racket_vel.copy()

        done, reward = self._referee.get_reward(ball_pos, ball_vel, racket_pos, racket_vel)
        self._publish_step_info(reward, done, self._referee.termination_reason if done else '')
        if self._sim_logger is not None:
            self._sim_logger.log_reward(self._shot, self._step, self._referee.last_reward_breakdown)

        if done:
            self.phase = Phase.DONE
            self._terminal_published = True

    def _publish_step_info(self, reward: float, done: bool, message: str):
        msg = StepInfo()
        msg.reward = float(reward)
        msg.episode_done = bool(done)
        msg.message = message
        self._step_info_pub.publish(msg)

    # ------------------------------------------------------------------
    # Services
    # ------------------------------------------------------------------

    async def _reset_episode_handler(self, _request, response):
        if self.phase == Phase.HOMING:
            response.success = False
            response.message = 'reset already running'
            return response

        self.phase = Phase.HOMING
        self._publish_bool(self._episode_ready_pub, False)
        self._set_racket_hit(False)
        self._reset_episode_state()

        await self._set_ball_state(SAFE_BALL_POS, np.zeros(3, dtype=np.float64))
        await self._unpause_sim()
        await self._reset_robot_home_if_available()
        self._move_robot_home()

        p0, p_target, _, v0 = bg.sample_trajectory()
        self._prepare_shot(p0, p_target, v0)

        await self._pause_sim()
        await self._set_ball_state(p0, v0)
        self._seed_ball_state(p0, v0)

        self.phase = Phase.READY
        self._shot += 1
        self._step = 0
        self._terminal_reward = 0.0
        self._terminal_published = False

        self._publish_initial_ball_state(p0, v0)
        self._publish_bool(self._episode_ready_pub, True)

        response.success = True
        response.message = 'ready'
        return response

    async def _start_episode_handler(self, _request, response):
        if self.phase == Phase.READY:
            self.phase = Phase.ACTIVE
            await self._unpause_sim()
            response.success = True
            response.message = 'started'
            return response

        if self.phase in (Phase.STARTING, Phase.ACTIVE):
            response.success = True
            response.message = 'already started'
            return response

        response.success = False
        response.message = f'not ready: {self.phase.name}'
        return response

    # ------------------------------------------------------------------
    # Reset helpers
    # ------------------------------------------------------------------

    def _reset_episode_state(self):
        self._reset_ball_time_threshold = self._ball_time or 0.0
        self._referee.reset()
        self._racket_hit = False

        with self._lock:
            self._ball_pos = None
            self._ball_vel = np.zeros(3, dtype=np.float64)
            self._ball_time = None
            self._racket_pos = None
            self._racket_vel = np.zeros(3, dtype=np.float64)
            self._prev_racket_pos = None
            self._prev_racket_time = None

    def _move_robot_home(self):
        q0 = self._current_joints()
        q1 = HOME_QPOS.copy()

        steps = max(1, int(HOMING_SECONDS * CONTROL_HZ))
        for k in range(steps):
            s = (k + 1) / steps
            a = 3.0 * s * s - 2.0 * s * s * s
            self._publish_joint_targets((1.0 - a) * q0 + a * q1)
            time.sleep(CONTROL_DT)

        hold_steps = max(1, int(HOME_HOLD_SECONDS * CONTROL_HZ))
        for _ in range(hold_steps):
            self._publish_joint_targets(q1)
            time.sleep(CONTROL_DT)

        q = self._current_joints()
        err = wrap_pi(q - HOME_QPOS)
        if not np.all(np.abs(err) <= HOME_TOL):
            raise RuntimeError(
                'Homing failed: '
                f'q={np.round(q, 4).tolist()} err={np.round(err, 4).tolist()}'
            )

    def _current_joints(self) -> np.ndarray:
        with self._lock:
            q = self._actual_joints.copy()
            ok = self._actual_joints_received
        if not ok or not np.all(np.isfinite(q)):
            raise RuntimeError('No complete /arm/joint_state received')
        return q

    async def _reset_robot_home_if_available(self):
        if not self.reset_robot_home_client.wait_for_service(timeout_sec=1.0):
            return

        self._publish_joint_targets(HOME_QPOS)
        resp = await self.reset_robot_home_client.call_async(Trigger.Request())
        if resp is None or not resp.success:
            raise RuntimeError('Manipulator reset_home service failed')

        for _ in range(10):
            self._publish_joint_targets(HOME_QPOS)
            time.sleep(CONTROL_DT)

    def _prepare_shot(self, p0: np.ndarray, p_target: np.ndarray, v0: np.ndarray):
        self.expected_p0 = np.asarray(p0, dtype=np.float64).copy()
        self.expected_v0 = np.asarray(v0, dtype=np.float64).copy()
        self.expected_p_target = np.asarray(p_target, dtype=np.float64).copy()
        self._referee.expected_p_target = self.expected_p_target.copy()
        self._referee.shot_count = self._shot + 1

    def _publish_initial_ball_state(self, p0: np.ndarray, v0: np.ndarray):
        stamp = self.get_clock().now().to_msg()

        pose_msg = PoseStamped()
        pose_msg.header.stamp = stamp
        pose_msg.pose.position.x = float(p0[0])
        pose_msg.pose.position.y = float(p0[1])
        pose_msg.pose.position.z = float(p0[2])
        pose_msg.pose.orientation.w = 1.0
        self._initial_ball_pose_pub.publish(pose_msg)

        twist_msg = TwistStamped()
        twist_msg.header.stamp = stamp
        twist_msg.twist.linear.x = float(v0[0])
        twist_msg.twist.linear.y = float(v0[1])
        twist_msg.twist.linear.z = float(v0[2])
        self._initial_ball_twist_pub.publish(twist_msg)

    def _seed_ball_state(self, p0: np.ndarray, v0: np.ndarray):
        with self._lock:
            self._ball_pos = np.asarray(p0, dtype=np.float64).copy()
            self._ball_vel = np.asarray(v0, dtype=np.float64).copy()
            self._ball_time = None

    # ------------------------------------------------------------------
    # Gazebo helpers
    # ------------------------------------------------------------------

    async def _set_ball_state(self, pos: np.ndarray, vel: np.ndarray):
        req = SetBallState.Request()
        req.pose = Pose()
        req.pose.position.x = float(pos[0])
        req.pose.position.y = float(pos[1])
        req.pose.position.z = float(pos[2])
        req.pose.orientation.w = 1.0
        req.twist = Twist()
        req.twist.linear.x = float(vel[0])
        req.twist.linear.y = float(vel[1])
        req.twist.linear.z = float(vel[2])

        resp = await self.set_ball_state_client.call_async(req)
        if resp is None or not resp.success:
            msg = 'no response' if resp is None else resp.message
            raise RuntimeError(f'/ball/set_state failed: {msg}')

    async def _pause_sim(self):
        await self._set_pause(True)

    async def _unpause_sim(self):
        await self._set_pause(False)

    async def _set_pause(self, pause: bool):
        req = ControlWorld.Request()
        req.world_control.pause = bool(pause)
        resp = await self.control_world_client.call_async(req)
        if resp is None:
            raise RuntimeError('/world/ping_pong_world/control returned no response')

    def _publish_joint_targets(self, q_ref: np.ndarray):
        q_ref = np.clip(np.asarray(q_ref, dtype=np.float64).reshape(6), JOINT_LOW, JOINT_HIGH)
        for pub, value in zip(self._joint_cmd_pubs, q_ref):
            msg = Float64()
            msg.data = float(value)
            pub.publish(msg)

    def _set_racket_hit(self, value: bool):
        self._racket_hit = bool(value)
        self._publish_bool(self._racket_hit_pub, self._racket_hit)

    @staticmethod
    def _publish_bool(pub, value: bool):
        msg = Bool()
        msg.data = bool(value)
        pub.publish(msg)

    @staticmethod
    def _contains_racket_hit(contacts) -> bool:
        for contact in contacts:
            pair = f'{contact.collision1.name} {contact.collision2.name}'
            if 'ball' in pair and ('racket_collision' in pair or 'racket_geom' in pair):
                return True
        return False

    def _wait_for_services(self):
        services = [
            (self.set_ball_state_client, '/ball/set_state'),
            (self.control_world_client, '/world/ping_pong_world/control'),
        ]
        for client, name in services:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f'Waiting for {name}...')

    @staticmethod
    def _vec3(values, name: str) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64).reshape(3)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f'{name} contains non-finite values: {arr}')
        return arr

    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        return float(stamp.sec) + float(stamp.nanosec) * 1e-9


def main(args=None):
    rclpy.init(args=args)
    node = SimulationManager()
    node._wait_for_services()

    executor = MultiThreadedExecutor()
    executor.add_node(node)

    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        # Durante la chiusura del launch può arrivare SIGINT mentre rclpy sta
        # già invalidando il context. Non trasformarlo in errore del nodo.
        if rclpy.ok():
            raise
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
