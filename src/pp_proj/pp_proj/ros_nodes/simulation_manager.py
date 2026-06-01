from enum import Enum
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Bool, Float64
from geometry_msgs.msg import Pose, Twist, PoseStamped
from tf2_msgs.msg import TFMessage
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.msg import StepInfo
from pp_proj_interfaces.srv import SetBallState
from std_srvs.srv import Trigger
import pp_proj.ros_nodes.ballistic_generator as bg
from pp_proj.ros_nodes.referee import PingPongReferee
from pp_proj.ros_nodes.sim_logger import SimLogger

from scipy.spatial.transform import Rotation

from pp_proj.launch.config import *

class SimulationPhase(Enum):
    IDLE = 1
    RESETTING = 2
    STARTING = 3
    ACTIVE = 4
    DONE = 5

# Numero di step Gazebo usati per far applicare il comando del plugin.
POST_RESET_SETTLE_STEPS = 8

# Numero di step usati per riportare il braccio alla home pose prima del serve.
HOME_SETTLE_STEPS = 100

HOME_QPOS = np.array([0.0, -0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

# Frequenza del loop di controllo / pubblicazione reward (deve coincidere con
# control_dt usato in main.py: 1/50 = 0.02 s).
CONTROL_FREQ_HZ = 50.0


class SimulationManager(Node):

    def __init__(self):
        super().__init__('simulation_manager')

        self._shot_count = 0
        self._ep_step_count = 0
        self.phase = SimulationPhase.IDLE
        self._first_contact_logged = False

        self._sim_logger = SimLogger(self.get_logger())

        self._referee = PingPongReferee(self.get_logger(), self._sim_logger)
        self._contact_terminal_reward = 0.0
        self._terminal_published = False

        self.expected_p0 = None
        self.expected_v0 = None
        self.expected_p_target = None

        self._terminate_lock = threading.Lock()
        self._lock = threading.Lock()

        self._reset_ball_time_threshold = 0.0

        # ============================================================
        # Stato racchetta
        # ============================================================
        self._racket_pos = None
        self._racket_rpy = None
        self._racket_vel = np.zeros(3, dtype=np.float64)
        self._prev_racket_pos = None
        self._prev_racket_time = None

        # ============================================================
        # Stato pallina
        # ============================================================
        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)

        self._ball_time = None

        # ============================================================
        # Callback groups
        # ============================================================
        self._cb_group = ReentrantCallbackGroup()
        self._cb_group_state = MutuallyExclusiveCallbackGroup()

        # ============================================================
        # Publishers
        # ============================================================
        self._episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            qos_reliable,
        )

        self._joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/ros_interface/cmd/{name}',
                qos_reliable,
            )
            for name in JOINT_NAMES
        ]

        self._step_info_pub = self.create_publisher(
            StepInfo,
            '/simulation_manager/step_info',
            qos_reliable,
        )

        # ============================================================
        # Subscribers
        # ============================================================
        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self._contacts_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )
        # Fallback: gz-sim default topic path (in case <topic> SDF element is ignored)
        self.ball_contacts_sub_default = self.create_subscription(
            Contacts,
            '/world/ping_pong_world/model/ping_pong_ball/link/ball_link/sensor/ball_contact_sensor/contact',
            self._contacts_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )

        self.ball_pose_sub = self.create_subscription(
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
        )

        # ============================================================
        # Service clients to Gazebo
        # ============================================================
        self.set_ball_state_client = self.create_client(
            SetBallState,
            '/ball/set_state',
            callback_group=self._cb_group,
        )

        self.control_world_client = self.create_client(
            ControlWorld,
            '/world/ping_pong_world/control',
            callback_group=self._cb_group,
        )

        # ============================================================
        # Service server: reset_episode
        # ============================================================
        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self._reset_episode_handler,
            callback_group=self._cb_group,
        )

        # ============================================================
        # Timer real-time: pubblica reward + done a CONTROL_FREQ_HZ
        # ============================================================
        self._control_timer = self.create_timer(
            1.0 / CONTROL_FREQ_HZ,
            self._control_tick,
            callback_group=self._cb_group_state,
        )

        # ====== END OF INIT ============================================================

    # ================================================================
    # Callbacks
    # ================================================================

    def _ball_cb(self, msg: PoseStamped):
        """
        Aggiorna posizione e velocità della pallina.
        Al primo messaggio valido, se siamo in STARTING, passiamo ad ACTIVE.
        """
        now = self._stamp_to_sec(msg.header.stamp)

        if now <= self._reset_ball_time_threshold:
            return

        ball_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(f'Ball Pose invalid: {ball_pos}.')
            return

        prev_ball_pos = self._ball_pos
        prev_ball_time = self._ball_time

        if prev_ball_pos is not None and prev_ball_time is not None:
            dt = now - prev_ball_time
            if dt > 1e-6:
                vel = (ball_pos - prev_ball_pos) / dt
                if np.all(np.isfinite(vel)):
                    self._ball_vel = vel

        is_first_pose = self._ball_pos is None
        self._ball_pos = ball_pos
        self._ball_time = now

        with self._terminate_lock:
            if self.phase == SimulationPhase.STARTING:
                self.phase = SimulationPhase.ACTIVE
                self.get_logger().info(
                    f'[shot {self._shot_count}] ACTIVE. '
                    f'ball={np.round(ball_pos, 3).tolist()}'
                )

        if is_first_pose and self.expected_p0 is not None:
            self._sim_logger.log_start_pose(self._shot_count, self.expected_p0, ball_pos)

    def _racket_cb(self, msg: TFMessage):
        """
        Aggiorna posizione, orientazione (RPY) e velocità della racchetta.
         - La posizione viene estratta dall'ultimo TF (se presente).
         - La velocità viene calcolata come differenza tra la posizione attuale e quella precedente, divisa per il tempo trascorso.
         - Se siamo in STARTING e riceviamo una posa valida, passiamo ad ACTIVE.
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
        racket_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)
        if not np.all(np.isfinite(racket_pos)):
            return
        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            return
        racket_rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=False)

        now = self._ball_time
        if (self._prev_racket_pos is not None
                and self._prev_racket_time is not None
                and now is not None):
            dt = now - self._prev_racket_time
            if dt > 1e-6:
                vel = (racket_pos - self._prev_racket_pos) / dt
                if np.all(np.isfinite(vel)):
                    self._racket_vel = vel

        self._prev_racket_pos = racket_pos
        self._prev_racket_time = now

        with self._lock:
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)

    def _contacts_cb(self, msg: Contacts):
        if not msg.contacts:
            return

        if self.phase != SimulationPhase.ACTIVE:
            return

        # Log the first contact per shot to confirm the bridge delivers messages
        if not self._first_contact_logged:
            self._first_contact_logged = True
            names = [(c.collision1.name, c.collision2.name) for c in msg.contacts[:2]]
            self.get_logger().info(f'[shot {self._shot_count} step {self._ep_step_count}] first contact: {names}')

        done, reason, terminal_reward = self._referee.process_contacts(msg.contacts, self._ep_step_count)
        if done:
            self._contact_terminal_reward = float(terminal_reward)
            self.phase = SimulationPhase.DONE
            self.get_logger().info(f'[shot {self._shot_count}] DONE via contact: {reason} reward={terminal_reward:+.2f}')

    # ================================================================
    # Real-time control tick (50 Hz)
    # ================================================================

    def _control_tick(self):
        """
        Fires at CONTROL_FREQ_HZ.
        - ACTIVE: computes step reward via referee and publishes StepInfo.
        - DONE:   pubblica il reward terminale una sola volta (da _contacts_cb),
                  poi torna IDLE in attesa del prossimo reset.
        """
        if self.phase == SimulationPhase.DONE:
            if not self._terminal_published:
                msg = StepInfo()
                msg.reward = float(self._contact_terminal_reward)
                msg.episode_done = True
                msg.message = self._referee.termination_reason
                self._step_info_pub.publish(msg)
                self._terminal_published = True
                self._sim_logger.log_reward(
                    self._shot_count, self._ep_step_count,
                    {'terminal': self._contact_terminal_reward,
                     'total': self._contact_terminal_reward, 'done': True},
                    steps_executed=0, n_steps=0,
                )
            return

        if self.phase != SimulationPhase.ACTIVE:
            return

        self._ep_step_count += 1

        with self._lock:
            ball_pos  = self._ball_pos
            ball_vel  = self._ball_vel.copy()
            racket_pos = self._racket_pos
            racket_vel = self._racket_vel.copy()

        done, reward = self._referee.get_reward(ball_pos, ball_vel, racket_pos, racket_vel)

        if done:
            self.phase = SimulationPhase.DONE
            self.get_logger().info(
                f'[shot {self._shot_count} step {self._ep_step_count}] '
                f'DONE via get_reward: {self._referee.termination_reason} reward={reward:+.2f}'
            )

        msg = StepInfo()
        msg.reward = float(reward)
        msg.episode_done = done
        msg.message = self._referee.termination_reason if done else ''
        self._step_info_pub.publish(msg)

        self._sim_logger.log_reward(
            self._shot_count, self._ep_step_count,
            self._referee.last_reward_breakdown,
            steps_executed=1, n_steps=1,
        )

    # ================================================================
    # Service handler: reset_episode
    # ================================================================

    async def _reset_episode_handler(self, _request, response):
        """
        Reset:
          1. pausa Gazebo;
          2. azzera lo stato interno;
          3. genera p0 e v0;
          4. chiama il plugin SetBallState;
          5. fa pochi step per applicare il comando;
          6. dispausa Gazebo (modalità real-time);
          7. pubblica episode_ready.
        """
        if self.phase == SimulationPhase.RESETTING:
            response.success = False
            response.message = 'Reset già in corso.'
            return response

        self.phase = SimulationPhase.RESETTING

        self._reset_ball_time_threshold = (
            self._ball_time if self._ball_time is not None else 0.0
        )

        self._referee.reset()
        self._contact_terminal_reward = 0.0
        self._terminal_published = False

        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._ball_time = None

        self._racket_vel = np.zeros(3, dtype=np.float64)
        self._prev_racket_pos = None
        self._prev_racket_time = None

        # Riporta il braccio alla stessa home pose all'inizio di ogni episodio.
        self._publish_home_pose()
        await self._step_sim_async(HOME_SETTLE_STEPS)

        # Tieni la pallina in una posa sicura mentre il braccio rientra.
        safe_req = SetBallState.Request()
        safe_req.pose = Pose()
        safe_req.pose.position.x = -0.685
        safe_req.pose.position.y = 0.0
        safe_req.pose.position.z = 1.80
        safe_req.pose.orientation.w = 1.0
        safe_req.twist = Twist()
        safe_req.twist.linear.x = 0.0
        safe_req.twist.linear.y = 0.0
        safe_req.twist.linear.z = 0.0
        safe_req.twist.angular.x = 0.0
        safe_req.twist.angular.y = 0.0
        safe_req.twist.angular.z = 0.0
        safe_resp = await self.set_ball_state_client.call_async(safe_req)

        if safe_resp is None or not safe_resp.success:
            msg = safe_resp.message if safe_resp is not None else 'risposta nulla'
            self.get_logger().error(f'set_ball_state safe pose fallito: {msg}')
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = f'reset_episode fallito: {msg}'
            return response

        p0, p_target, _, v0 = bg.sample_trajectory()
        self.get_logger().info(
            f'[shot {self._shot_count + 1}] p0={np.round(p0, 3).tolist()} '
            f'v0={np.round(v0, 3).tolist()} target={np.round(p_target, 3).tolist()}'
        )

        self.expected_p0 = p0.copy()
        self.expected_v0 = v0.copy()
        self.expected_p_target = p_target.copy()
        self._referee.expected_p_target = p_target.copy()
        self._referee.shot_count = self._shot_count + 1

        req = SetBallState.Request()
        req.pose = Pose()
        req.pose.position.x = float(p0[0])
        req.pose.position.y = float(p0[1])
        req.pose.position.z = float(p0[2])
        req.pose.orientation.x = 0.0
        req.pose.orientation.y = 0.0
        req.pose.orientation.z = 0.0
        req.pose.orientation.w = 1.0

        req.twist = Twist()
        req.twist.linear.x = float(v0[0])
        req.twist.linear.y = float(v0[1])
        req.twist.linear.z = float(v0[2])
        req.twist.angular.x = 0.0
        req.twist.angular.y = 0.0
        req.twist.angular.z = 0.0

        resp = await self.set_ball_state_client.call_async(req)

        if resp is None or not resp.success:
            msg = resp.message if resp is not None else 'risposta nulla'
            self.get_logger().error(f'set_ball_state fallito: {msg}')
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = f'reset_episode fallito: {msg}'
            return response

        # Avanza Gazebo di pochi step (pausa) per applicare il comando del plugin.
        await self._step_sim_async(POST_RESET_SETTLE_STEPS)

        # Dispausa Gazebo: da qui gira in real-time.
        await self._unpause_sim()

        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._ball_time = None

        self.phase = SimulationPhase.STARTING
        self._shot_count += 1
        self._ep_step_count = 0
        self._first_contact_logged = False

        ready_msg = Bool()
        ready_msg.data = True
        self._episode_ready_pub.publish(ready_msg)

        response.success = True
        response.message = 'Episodio avviato.'
        return response

    # ================================================================
    # Internal helpers
    # ================================================================

    async def _step_sim_async(self, steps: int = 1):
        """Avanza Gazebo di N step in pausa (usato solo durante il reset)."""
        req = ControlWorld.Request()
        req.world_control.pause = True
        req.world_control.multi_step = int(steps)
        resp = await self.control_world_client.call_async(req)
        if resp is None:
            self.get_logger().warning('_step_sim_async: nessuna risposta da ControlWorld.')

    async def _unpause_sim(self):
        """Dispausa Gazebo: la simulazione gira in real-time finché non viene resettata."""
        req = ControlWorld.Request()
        req.world_control.pause = False
        resp = await self.control_world_client.call_async(req)
        if resp is None:
            self.get_logger().warning('_unpause_sim: nessuna risposta da ControlWorld.')

    def _publish_home_pose(self):
        for pub, target in zip(self._joint_cmd_pubs, HOME_QPOS):
            msg = Float64()
            msg.data = float(target)
            pub.publish(msg)

    def _wait_for_services(self):
        services = [
            (self.set_ball_state_client, '/ball/set_state'),
            (self.control_world_client, '/world/ping_pong_world/control'),
        ]
        for client, name in services:
            while not client.wait_for_service(timeout_sec=1.0):
                self.get_logger().info(f'In attesa di {name}...')

    @staticmethod
    def _stamp_to_sec(stamp) -> float:
        return stamp.sec + stamp.nanosec * 1e-9


def main(args=None):
    rclpy.init(args=args)

    node = SimulationManager()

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
