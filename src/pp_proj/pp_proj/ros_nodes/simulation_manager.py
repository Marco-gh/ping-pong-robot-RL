from enum import Enum
import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from std_msgs.msg import Bool, Float64
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose, Twist, PoseStamped, TwistStamped
from tf2_msgs.msg import TFMessage
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.msg import StepInfo
from pp_proj_interfaces.srv import SetBallState
from std_srvs.srv import Trigger

from scipy.spatial.transform import Rotation

import pp_proj.ros_nodes.ballistic_generator as bg
from pp_proj.ros_nodes.kinematic import forward_kinematics
from pp_proj.ros_nodes.referee import PingPongReferee
from pp_proj.ros_nodes.sim_logger import SimLogger
from pp_proj.launch.config import *


class SimulationPhase(Enum):
    IDLE = 1
    HOMING = 2
    READY = 3
    STARTING = 4
    ACTIVE = 5
    DONE = 6


# Deve coincidere con il control_dt della policy: 50 Hz -> 0.02 s.
CONTROL_FREQ_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_FREQ_HZ

# Posa di riposo nominale del robot in coordinate Gazebo/SDF.
# Equivale alla HOME MuJoCo [0, 0.5, -1.8, 0, 0, 0] dopo la mappatura:
#   [waist, shoulder, elbow, xw, yw, zw]_gz =
#   [waist, -shoulder, -elbow, -xw, -yw, zw - pi]_mj
HOME_QPOS = np.array(
    [0.0, -0.5, 1.8, 0.0, 0.0, -3.14],
    dtype=np.float64,
)
JOINT_LOW = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES], dtype=np.float64)
JOINT_HIGH = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES], dtype=np.float64)

# Reset real-time:
# non imponiamo un reset "istantaneo tipo MuJoCo"; il robot rientra con traiettoria morbida.
HOMING_TRAJECTORY_SECONDS = 2.0
HOME_HOLD_SECONDS = 1.6

# Tolleranze HOME in coordinate Gazebo.
HOME_TOL = np.array(
    [0.08, 0.08, 0.08, 0.15, 0.15, 0.15],
    dtype=np.float64,
)

# Nota:
# non usiamo JointState.velocity come criterio di stabilità.
# Nel bridge Gazebo -> ROS questo campo risulta spesso non affidabile
# e produceva vel_err=4.0 anche quando la posa era già buona.

# Se True, il reset fallisce quando il robot non è stabile: meglio fermarsi
# che far partire la policy da una posa fuori distribuzione.
STRICT_HOMING = True


class SimulationManager(Node):
    """
    Nodo regista per test real-time Gazebo.

    Filosofia:
      - il robot NON viene teleportato a HOME;
      - a fine episodio il robot viene riportato naturalmente verso HOME;
      - la policy parte solo dopo episode_ready=True;
      - il reset accetta una posa stabile e ripetibile, non identica al MuJoCo;
      - /simulation_manager/racket_hit permette al main/RosInterface di congelare i comandi
        dopo il primo colpo, come nel training cartesian.
    """

    def __init__(self):
        super().__init__('simulation_manager')

        self.phase = SimulationPhase.IDLE
        self._shot_count = 0
        self._ep_step_count = 0
        self._first_contact_logged = False

        self._lock = threading.Lock()

        self._sim_logger = SimLogger(self.get_logger())
        self._referee = PingPongReferee(self.get_logger(), self._sim_logger)

        self.expected_p0 = None
        self.expected_v0 = None
        self.expected_p_target = None

        self._contact_terminal_reward = 0.0
        self._terminal_published = False
        self._racket_hit = False

        # Ball state
        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._ball_time = None
        self._reset_ball_time_threshold = 0.0

        # Racket state, used by reward
        self._racket_pos = None
        self._racket_rpy = None
        self._racket_vel = np.zeros(3, dtype=np.float64)
        self._prev_racket_pos = None
        self._prev_racket_time = None

        # Real joint state, used during homing.
        self._actual_joints = np.full(6, np.nan, dtype=np.float64)
        self._actual_joint_vel = np.full(6, np.nan, dtype=np.float64)
        self._actual_joints_received = False
        self._actual_joint_vel_received = False
        self._last_joint_state_time = 0.0

        self._cb_group_srv = ReentrantCallbackGroup()
        self._cb_group_state = MutuallyExclusiveCallbackGroup()

        # Publishers
        self._episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            qos_reliable,
        )
        self._racket_hit_pub = self.create_publisher(
            Bool,
            '/simulation_manager/racket_hit',
            qos_reliable,
        )
        self._step_info_pub = self.create_publisher(
            StepInfo,
            '/simulation_manager/step_info',
            qos_reliable,
        )
        self._initial_ball_twist_pub = self.create_publisher(
            TwistStamped,
            '/simulation_manager/initial_ball_twist',
            qos_reliable,
        )
        self._initial_ball_pose_pub = self.create_publisher(
            PoseStamped,
            '/simulation_manager/initial_ball_pose',
            qos_reliable,
        )
        self._joint_cmd_pubs = [
            self.create_publisher(Float64, f'/ros_interface/cmd/{name}', qos_reliable)
            for name in JOINT_NAMES
        ]

        # Subscribers
        self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_state_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )
        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )
        self.create_subscription(
            TFMessage,
            '/world/ping_pong_world/dynamic_pose/info',
            self._racket_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )
        self.create_subscription(
            Contacts,
            '/ball/contacts',
            self._contacts_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )
        self.create_subscription(
            Contacts,
            '/world/ping_pong_world/model/ping_pong_ball/link/ball_link/sensor/ball_contact_sensor/contact',
            self._contacts_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )

        # Gazebo service clients
        self.set_ball_state_client = self.create_client(
            SetBallState,
            '/ball/set_state',
            callback_group=self._cb_group_srv,
        )
        self.control_world_client = self.create_client(
            ControlWorld,
            '/world/ping_pong_world/control',
            callback_group=self._cb_group_srv,
        )
        self.reset_robot_home_client = self.create_client(
            Trigger,
            '/manipulator/reset_home',
            callback_group=self._cb_group_srv,
        )

        # Reset service
        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self._reset_episode_handler,
            callback_group=self._cb_group_srv,
        )
        self.start_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/start_episode',
            self._start_episode_handler,
            callback_group=self._cb_group_srv,
        )

        # Reward/done timer
        self._control_timer = self.create_timer(
            CONTROL_DT,
            self._control_tick,
            callback_group=self._cb_group_state,
        )

        self.get_logger().info('[SimulationManager] initialized: real-time homing mode.')

    # ================================================================
    # State callbacks
    # ================================================================

    def _joint_state_cb(self, msg: JointState):
        """Legge i joint reali nell'ordine JOINT_NAMES."""
        with self._lock:
            q = self._actual_joints.copy()
            qd = self._actual_joint_vel.copy()

            if msg.name:
                for i, joint_name in enumerate(JOINT_NAMES):
                    if joint_name not in msg.name:
                        continue

                    idx = msg.name.index(joint_name)

                    if idx < len(msg.position):
                        value = float(msg.position[idx])
                        if np.isfinite(value):
                            q[i] = value

                    if idx < len(msg.velocity):
                        value = float(msg.velocity[idx])
                        if np.isfinite(value):
                            qd[i] = value
            else:
                n = min(6, len(msg.position))
                if n > 0:
                    values = np.asarray(msg.position[:n], dtype=np.float64)
                    valid = np.isfinite(values)
                    q[:n][valid] = values[valid]

                n = min(6, len(msg.velocity))
                if n > 0:
                    values = np.asarray(msg.velocity[:n], dtype=np.float64)
                    valid = np.isfinite(values)
                    qd[:n][valid] = values[valid]

            self._actual_joints = q
            self._actual_joint_vel = qd
            self._actual_joints_received = bool(np.all(np.isfinite(q)))
            self._actual_joint_vel_received = bool(np.all(np.isfinite(qd)))
            self._last_joint_state_time = time.monotonic()

    def _ball_cb(self, msg: PoseStamped):
        now = self._stamp_to_sec(msg.header.stamp)
        if now <= self._reset_ball_time_threshold:
            return

        ball_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(ball_pos)):
            return

        with self._lock:
            if self._ball_pos is not None and self._ball_time is not None:
                dt = now - self._ball_time
                if dt > 1e-6:
                    vel = (ball_pos - self._ball_pos) / dt
                    if np.all(np.isfinite(vel)):
                        self._ball_vel = vel

            is_first_pose = self._ball_pos is None
            self._ball_pos = ball_pos
            self._ball_time = now

        if self.phase == SimulationPhase.STARTING:
            self.phase = SimulationPhase.ACTIVE
            self.get_logger().info(
                f'[shot {self._shot_count}] ACTIVE. ball={np.round(ball_pos, 3).tolist()}'
            )

        if is_first_pose and self.expected_p0 is not None and self.phase in (
            SimulationPhase.STARTING,
            SimulationPhase.ACTIVE,
        ):
            self._sim_logger.log_start_pose(self._shot_count, self.expected_p0, ball_pos)

    def _racket_cb(self, msg: TFMessage):
        """
        Aggiorna posa racchetta e stima velocità lineare.

        Il topic /world/.../dynamic_pose/info, per i link del modello incluso,
        sta arrivando nel frame locale del modello manipulator_model.
        Ball pose invece è in world frame.

        Quindi convertiamo:
            model frame -> world frame

        usando ROBOT_BASE_X/Y/Z e ROBOT_BASE_ROTATION da config.py.
        In questo modo reward e osservazioni usano lo stesso frame della pallina.
        """
        if not msg.transforms:
            return

        tf = next(
            (candidate for candidate in msg.transforms
             if getattr(candidate, 'child_frame_id', '').endswith('racket_link')),
            msg.transforms[-1],
        )

        t = tf.transform.translation
        r = tf.transform.rotation

        racket_pos_model = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat_model = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)

        if not np.all(np.isfinite(racket_pos_model)):
            return
        if not np.all(np.isfinite(quat_model)) or np.linalg.norm(quat_model) < 1e-8:
            return

        base_t = np.array([ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z], dtype=np.float64)
        R_model_world = Rotation.from_matrix(np.asarray(ROBOT_BASE_ROTATION, dtype=np.float64))
        R_racket_model = Rotation.from_quat(quat_model)

        racket_pos = base_t + R_model_world.as_matrix() @ racket_pos_model
        racket_rpy = (R_model_world * R_racket_model).as_euler('xyz', degrees=False)

        now = self._ball_time

        with self._lock:
            if (
                self._prev_racket_pos is not None
                and self._prev_racket_time is not None
                and now is not None
            ):
                dt = now - self._prev_racket_time
                if dt > 1e-6:
                    vel = (racket_pos - self._prev_racket_pos) / dt
                    if np.all(np.isfinite(vel)):
                        self._racket_vel = vel

            self._prev_racket_pos = racket_pos
            self._prev_racket_time = now
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)

    def _contacts_cb(self, msg: Contacts):
        if self.phase != SimulationPhase.ACTIVE or not msg.contacts:
            return

        if not self._first_contact_logged:
            self._first_contact_logged = True
            names = [(c.collision1.name, c.collision2.name) for c in msg.contacts[:2]]
            self.get_logger().info(
                f'[shot {self._shot_count} step {self._ep_step_count}] first contact: {names}'
            )

        if not self._racket_hit and self._contacts_contain_racket_hit(msg.contacts):
            self._set_racket_hit(True)
            self.get_logger().info(
                f'[shot {self._shot_count} step {self._ep_step_count}] racket_hit=True'
            )

        done, reason, terminal_reward = self._referee.process_contacts(
            msg.contacts,
            self._ep_step_count,
        )

        if done:
            self._contact_terminal_reward = float(terminal_reward)
            self.phase = SimulationPhase.DONE
            self.get_logger().info(
                f'[shot {self._shot_count}] DONE via contact: {reason} '
                f'reward={terminal_reward:+.2f}'
            )

    # ================================================================
    # 50 Hz tick
    # ================================================================

    def _control_tick(self):
        self._publish_racket_hit()

        if self.phase == SimulationPhase.DONE:
            if not self._terminal_published:
                self._publish_step_info(
                    reward=self._contact_terminal_reward,
                    done=True,
                    message=self._referee.termination_reason,
                )
                self._terminal_published = True
            return

        if self.phase != SimulationPhase.ACTIVE:
            return

        self._referee.reset_step_contacts()
        self._ep_step_count += 1

        with self._lock:
            ball_pos = None if self._ball_pos is None else self._ball_pos.copy()
            ball_vel = self._ball_vel.copy()
            racket_pos = None if self._racket_pos is None else self._racket_pos.copy()
            racket_vel = self._racket_vel.copy()

        done, reward = self._referee.get_reward(ball_pos, ball_vel, racket_pos, racket_vel)

        self._publish_step_info(
            reward=reward,
            done=done,
            message=self._referee.termination_reason if done else '',
        )

        self._sim_logger.log_reward(
            self._shot_count,
            self._ep_step_count,
            self._referee.last_reward_breakdown,
            steps_executed=1,
            n_steps=1,
        )

        if done:
            self.phase = SimulationPhase.DONE
            self._terminal_published = True
            self.get_logger().info(
                f'[shot {self._shot_count} step {self._ep_step_count}] '
                f'DONE via get_reward: {self._referee.termination_reason} '
                f'reward={reward:+.2f}'
            )

    def _publish_step_info(self, reward: float, done: bool, message: str):
        msg = StepInfo()
        msg.reward = float(reward)
        msg.episode_done = bool(done)
        msg.message = message
        self._step_info_pub.publish(msg)

    # ================================================================
    # Reset service
    # ================================================================

    async def _reset_episode_handler(self, _request, response):
        if self.phase == SimulationPhase.HOMING:
            response.success = False
            response.message = 'Reset già in corso.'
            return response

        self.phase = SimulationPhase.HOMING
        self._publish_episode_ready(False)
        self._set_racket_hit(False)

        self._reset_ball_time_threshold = self._ball_time if self._ball_time is not None else 0.0
        self._reset_internal_episode_state()

        # 1) Pallina fuori dal campo durante il rientro del robot.
        if not await self._set_ball_safe_pose():
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = 'reset_episode fallito: safe pose pallina non applicata.'
            return response

        # 2) Robot rientra naturalmente verso HOME.
        await self._unpause_sim()
        await self._reset_robot_home()
        homing_ok = self._move_arm_home_realtime()

        if not homing_ok and STRICT_HOMING:
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = 'reset_episode fallito: robot non stabile in HOME.'
            return response

        # 3) Nuova traiettoria palla. La prepariamo a simulazione pausata:
        # la policy potra' leggere l'osservazione iniziale e mandare il primo
        # comando prima che la pallina inizi davvero a muoversi.
        p0, p_target, _, v0 = bg.sample_trajectory()
        self._prepare_new_shot(p0, p_target, v0)

        await self._pause_sim()
        if not await self._set_ball_initial_state(p0, v0):
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = 'reset_episode fallito: stato iniziale pallina non applicato.'
            return response

        # 4) Stato iniziale pronto, ma Gazebo resta pausato fino al primo
        # comando della policy (/simulation_manager/start_episode).
        self.phase = SimulationPhase.READY
        self._shot_count += 1
        self._ep_step_count = 0
        self._first_contact_logged = False
        self._terminal_published = False
        self._contact_terminal_reward = 0.0

        self._publish_initial_ball_state(p0, v0)
        self._publish_episode_ready(True)

        response.success = True
        response.message = 'Episodio pronto.'
        return response

    async def _start_episode_handler(self, _request, response):
        if self.phase == SimulationPhase.READY:
            self.phase = SimulationPhase.STARTING
            await self._unpause_sim()
            response.success = True
            response.message = 'Episodio avviato.'
            return response

        if self.phase in (SimulationPhase.STARTING, SimulationPhase.ACTIVE):
            response.success = True
            response.message = 'Episodio gia avviato.'
            return response

        response.success = False
        response.message = f'Episodio non pronto: phase={self.phase.name}.'
        return response

    # ================================================================
    # Reset helpers
    # ================================================================

    def _reset_internal_episode_state(self):
        self._referee.reset()
        self._contact_terminal_reward = 0.0
        self._terminal_published = False

        with self._lock:
            self._ball_pos = None
            self._ball_vel = np.zeros(3, dtype=np.float64)
            self._ball_time = None
            self._racket_vel = np.zeros(3, dtype=np.float64)
            self._prev_racket_pos = None
            self._prev_racket_time = None

    async def _set_ball_safe_pose(self) -> bool:
        req = SetBallState.Request()
        req.pose = Pose()
        req.pose.position.x = -0.685
        req.pose.position.y = 0.0
        req.pose.position.z = 1.80
        req.pose.orientation.w = 1.0
        req.twist = Twist()

        resp = await self.set_ball_state_client.call_async(req)
        if resp is None or not resp.success:
            msg = resp.message if resp is not None else 'risposta nulla'
            self.get_logger().error(f'set_ball_state safe pose fallito: {msg}')
            return False
        return True

    def _move_arm_home_realtime(self) -> bool:
        """
        Rientro naturale:
          - parte dai joint reali attuali;
          - manda una traiettoria smooth verso HOME;
          - tiene HOME per un breve intervallo;
          - valuta stabilità con tolleranze realistiche.
        """
        q_start = self._get_current_joints_or_home()
        q_goal = HOME_QPOS.copy()
        home_pos, home_rpy = forward_kinematics(q_goal, world_frame=True)

        self.get_logger().info(
            'HOMING start: '
            f'q_start={np.round(q_start, 4).tolist()} '
            f'q_goal={np.round(q_goal, 4).tolist()} | '
            f'home_fk_pos={np.round(home_pos, 4).tolist()} '
            f'home_fk_rpy={np.round(home_rpy, 4).tolist()}'
        )

        # Traiettoria smoothstep: zero velocità all'inizio e alla fine.
        n_traj = max(1, int(HOMING_TRAJECTORY_SECONDS * CONTROL_FREQ_HZ))
        for k in range(n_traj):
            s = (k + 1) / n_traj
            alpha = 3.0 * s * s - 2.0 * s * s * s
            q_ref = (1.0 - alpha) * q_start + alpha * q_goal
            self._publish_joint_targets(q_ref)
            time.sleep(CONTROL_DT)

        # Hold finale: continua a pubblicare HOME e lascia smorzare il robot.
        n_hold = max(1, int(HOME_HOLD_SECONDS * CONTROL_FREQ_HZ))
        for _ in range(n_hold):
            self._publish_joint_targets(q_goal)
            time.sleep(CONTROL_DT)

        stable, details = self._is_robot_stable_near_home()

        if stable:
            self.get_logger().info(
                'HOMING ok: '
                f'q={np.round(details["q"], 4).tolist()} | '
                f'arm_err={details["arm_err"]:.4f} | '
                f'wrist_err={details["wrist_err"]:.4f}'
            )
        else:
            self.get_logger().warning(
                'HOMING non perfetto, procedo comunque: '
                f'q={np.round(details["q"], 4).tolist()} | '
                f'err={np.round(details["err"], 4).tolist()} | '
                f'arm_err={details["arm_err"]:.4f} '
                f'(tol={float(np.max(HOME_TOL[:3])):.3f}) | '
                f'wrist_err={details["wrist_err"]:.4f} '
                f'(tol_xyz={np.round(HOME_TOL[3:], 3).tolist()})'
            )

        return stable

    def _get_current_joints_or_home(self) -> np.ndarray:
        with self._lock:
            q = self._actual_joints.copy()
            received = self._actual_joints_received

        if received and np.all(np.isfinite(q)):
            return q

        self.get_logger().warning(
            'Nessun /arm/joint_state valido durante homing: parto da HOME_QPOS come riferimento.'
        )
        return HOME_QPOS.copy()

    def _is_robot_stable_near_home(self):
        """
        Stabilità HOMING basata solo sulla posizione dei joint.

        Non usiamo JointState.velocity:
        nel bridge Gazebo -> ROS il campo velocity risulta spesso non affidabile
        e produceva warning falsi del tipo vel_err=4.0 anche a braccio fermo.
        """
        with self._lock:
            q = self._actual_joints.copy()
            q_ok = self._actual_joints_received

        if not q_ok or not np.all(np.isfinite(q)):
            details = {
                'q': np.full(6, np.nan),
                'err': np.full(6, np.nan),
                'arm_err': np.inf,
                'wrist_err': np.inf,
            }
            return False, details

        err = (q - HOME_QPOS + np.pi) % (2.0 * np.pi) - np.pi
        arm_err = float(np.max(np.abs(err[:3])))
        wrist_err = float(np.max(np.abs(err[3:])))

        stable = bool(np.all(np.abs(err) <= HOME_TOL))

        details = {
            'q': q,
            'err': err,
            'arm_err': arm_err,
            'wrist_err': wrist_err,
        }
        return stable, details

    def _prepare_new_shot(self, p0: np.ndarray, p_target: np.ndarray, v0: np.ndarray):
        self.get_logger().info(
            f'[shot {self._shot_count + 1}] '
            f'p0={np.round(p0, 3).tolist()} '
            f'v0={np.round(v0, 3).tolist()} '
            f'target={np.round(p_target, 3).tolist()}'
        )

        self.expected_p0 = p0.copy()
        self.expected_v0 = v0.copy()
        self.expected_p_target = p_target.copy()

        self._referee.expected_p_target = p_target.copy()
        self._referee.shot_count = self._shot_count + 1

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

    async def _set_ball_initial_state(self, p0: np.ndarray, v0: np.ndarray) -> bool:
        req = SetBallState.Request()

        req.pose = Pose()
        req.pose.position.x = float(p0[0])
        req.pose.position.y = float(p0[1])
        req.pose.position.z = float(p0[2])
        req.pose.orientation.w = 1.0

        req.twist = Twist()
        req.twist.linear.x = float(v0[0])
        req.twist.linear.y = float(v0[1])
        req.twist.linear.z = float(v0[2])

        resp = await self.set_ball_state_client.call_async(req)
        if resp is None or not resp.success:
            msg = resp.message if resp is not None else 'risposta nulla'
            self.get_logger().error(f'set_ball_state iniziale fallito: {msg}')
            return False
        return True

    # ================================================================
    # Gazebo / publishers helpers
    # ================================================================

    async def _unpause_sim(self):
        req = ControlWorld.Request()
        req.world_control.pause = False
        resp = await self.control_world_client.call_async(req)
        if resp is None:
            self.get_logger().warning('_unpause_sim: nessuna risposta da ControlWorld.')

    async def _pause_sim(self):
        req = ControlWorld.Request()
        req.world_control.pause = True
        resp = await self.control_world_client.call_async(req)
        if resp is None:
            self.get_logger().warning('_pause_sim: nessuna risposta da ControlWorld.')

    async def _reset_robot_home(self):
        if not self.reset_robot_home_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning(
                '_reset_robot_home: servizio /manipulator/reset_home non disponibile; '
                'procedo con solo PID homing.'
            )
            return

        self._publish_joint_targets(HOME_QPOS)
        resp = await self.reset_robot_home_client.call_async(Trigger.Request())
        if resp is None or not resp.success:
            msg = resp.message if resp is not None else 'risposta nulla'
            self.get_logger().warning(f'_reset_robot_home fallito: {msg}')
            return

        # Lascia almeno qualche tick a Gazebo per applicare Joint::ResetPosition
        # e pubblicare un JointState coerente prima del settle.
        for _ in range(10):
            self._publish_joint_targets(HOME_QPOS)
            time.sleep(CONTROL_DT)

    def _publish_home_pose(self):
        self._publish_joint_targets(HOME_QPOS)

    def _publish_joint_targets(self, q_ref: np.ndarray):
        q_ref = np.asarray(q_ref, dtype=np.float64).reshape(6)
        q_ref = np.clip(q_ref, JOINT_LOW, JOINT_HIGH)

        for pub, target in zip(self._joint_cmd_pubs, q_ref):
            msg = Float64()
            msg.data = float(target)
            pub.publish(msg)

    def _publish_episode_ready(self, ready: bool):
        msg = Bool()
        msg.data = bool(ready)
        self._episode_ready_pub.publish(msg)

    def _set_racket_hit(self, value: bool):
        self._racket_hit = bool(value)
        self._publish_racket_hit()

    def _publish_racket_hit(self):
        msg = Bool()
        msg.data = bool(self._racket_hit)
        self._racket_hit_pub.publish(msg)

    @staticmethod
    def _contacts_contain_racket_hit(contacts) -> bool:
        for contact in contacts:
            pair = f'{contact.collision1.name} {contact.collision2.name}'
            has_ball = 'ball' in pair
            has_racket = ('racket_collision' in pair) or ('racket_geom' in pair)
            if has_ball and has_racket:
                return True
        return False

    def _wait_for_services(self):
        services = [
            (self.set_ball_state_client, '/ball/set_state'),
            (self.control_world_client, '/world/ping_pong_world/control'),
            (self.reset_robot_home_client, '/manipulator/reset_home'),
        ]
        for client, name in services:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f'In attesa di {name}...')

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
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
