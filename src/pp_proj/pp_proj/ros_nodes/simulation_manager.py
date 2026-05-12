import threading

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import Pose, Twist, PoseStamped
from ros_gz_interfaces.msg import Contacts

from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.srv import SetBallState
from std_srvs.srv import Trigger

from pp_proj.launch.config import (
    TABLETOP_HEIGHT,
    BALL_RADIUS,
    NET_HEIGHT,
)

# ============================================================
# Limiti campo (coordinate Gazebo).
# Più larghi del tavolo: la pallina vola legittimamente oltre il
# bordo del tavolo prima di essere colpita o cadere.
# ============================================================
FIELD_X_MIN = -3.0   # ben oltre il bordo del campo avversario (-1.37)
FIELD_X_MAX =  3.0   # ben oltre la base del robot (1.60)
FIELD_Y_MIN = -1.5   # oltre la larghezza del tavolo (±0.76)
FIELD_Y_MAX =  1.5
FIELD_Z_MAX =  4.0   # palla volata via verticalmente


class SimulationManager(Node):

    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'
        self.shot_count = 0

        # ============================================================
        # Stato episodio
        # ============================================================
        self.phase = 'idle'  # idle | resetting | active | done

        self.episode_active = False
        self.episode_done = False

        self.has_bounced = False
        self.racket_hit = False
        self.first_valid_active_pose_seen = False

        self.bounce_bonus_pending = False
        self.hit_bonus_pending = False
        self.fault_penalty_pending = False
        self.success_bonus_pending = False

        # Lock per proteggere la transizione "still active → done"
        # da chiamate concorrenti di _terminate_episode dal MultiThreadedExecutor.
        self._terminate_lock = threading.Lock()

        # ============================================================
        # Stato racchetta
        # ============================================================
        self.current_racket_pos = None
        self.current_racket_vel = np.zeros(3, dtype=np.float64)

        self._prev_racket_pos = None
        self._prev_racket_time = None

        # ============================================================
        # Stato pallina
        # ============================================================
        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)

        self._prev_ball_pos = None
        self._prev_ball_time = None

        # ============================================================
        # Callback groups
        # ============================================================
        self._cb_group = ReentrantCallbackGroup()

        # ============================================================
        # Service clients Gazebo
        # ============================================================
        self.set_ball_state_client = self.create_client(
            SetBallState,
            '/simulation_manager/set_ball_state',
            callback_group=self._cb_group,
        )
        self.control_world_client = self.create_client(
            ControlWorld,
            '/world/ping_pong_world/control',
            callback_group=self._cb_group,
        )

        # ============================================================
        # Service server verso RosInterface
        # ============================================================
        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self.handle_reset_episode,
            callback_group=self._cb_group,
        )
        self.start_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/start_episode',
            self.handle_start_episode,
            callback_group=self._cb_group,
        )

        # ============================================================
        # Publishers verso RosInterface
        # ============================================================
        self.reward_pub = self.create_publisher(
            Float64,
            '/simulation_manager/reward',
            10,
        )
        self.episode_done_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_done',
            10,
        )
        self.episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            10,
        )

        self.reward_pub_timer = self.create_timer(
            0.02,
            self._reward_cb,
            callback_group=self._cb_group,
        )

        # ============================================================
        # Subscribers da Gazebo
        # ============================================================
        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self.handle_ball_contacts,
            10,
            callback_group=self._cb_group,
        )

        pose_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self.ball_pose_sub = self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._handle_ball_pose,
            pose_qos,
            callback_group=self._cb_group,
        )
        self.racket_pose_sub = self.create_subscription(
            PoseStamped,
            '/model/manipulator_model/link/racket_link/pose',
            self._racket_pose_callback,
            pose_qos,
            callback_group=self._cb_group,
        )

        self._wait_for_services()
        self.get_logger().info('SimulationManager inizializzato.')

    # ================================================================
    # Service handlers (async, verso RosInterface)
    # ================================================================

    async def handle_reset_episode(self, _request, response):
        """
        Posiziona la pallina e mette la sim in pausa pronta a partire.
        Segnala ready via /simulation_manager/episode_ready.
        """
        self.get_logger().info('handle_reset_episode: reset in corso.')
        self.phase = 'resetting'
        self._reset_episode_flags()

        ok = await self._reset_episode_async()
        if not ok:
            response.success = False
            response.message = 'reset_episode fallito (set_ball_state error).'
            self.phase = 'idle'
            return response

        self.phase = 'idle'
        ready_msg = Bool()
        ready_msg.data = True
        self.episode_ready_pub.publish(ready_msg)

        response.success = True
        response.message = 'Episodio pronto.'
        return response

    async def handle_start_episode(self, _request, response):
        """Riprende la sim e mette la fase in 'active'."""
        if self.phase != 'idle':
            response.success = False
            response.message = f'Impossibile avviare: fase = {self.phase}.'
            return response

        self.get_logger().info('handle_start_episode: avvio episodio.')

        # Anche se _reset_episode_flags() ha già azzerato current_ball_pos,
        # durante gli await di pause/set_ball_state possono arrivare pose
        # bufferizzate del precedente episodio (Gazebo accoda i messaggi
        # mentre la sim è in pausa). Azzeriamo nuovamente qui per essere
        # sicuri che il primo OOB check venga fatto solo su una pose
        # raccolta DOPO il play.
        self.current_ball_pos = None
        self._prev_ball_pos = None
        self._prev_ball_time = None

        self.episode_active = True
        self.episode_done = False
        self.first_valid_active_pose_seen = False
        self.phase = 'active'
        self.shot_count += 1

        await self._play_sim_async()

        response.success = True
        response.message = 'Episodio avviato.'
        return response

    # ================================================================
    # Pose callbacks (da Gazebo)
    # ================================================================

    def _handle_ball_pose(self, msg: PoseStamped):
        p = msg.pose.position
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)

        now = self._stamp_to_sec(msg.header.stamp)

        if self._prev_ball_pos is not None and self._prev_ball_time is not None:
            dt = now - self._prev_ball_time
            if dt > 1e-6:
                self.current_ball_vel = (pos - self._prev_ball_pos) / dt

        self.current_ball_pos = pos
        self._prev_ball_pos = pos
        self._prev_ball_time = now

        if self.phase == 'active' and not self.first_valid_active_pose_seen:
            self.first_valid_active_pose_seen = True

    def _racket_pose_callback(self, msg: PoseStamped):
        p = msg.pose.position
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)

        now = self._stamp_to_sec(msg.header.stamp)

        if self._prev_racket_pos is not None and self._prev_racket_time is not None:
            dt = now - self._prev_racket_time
            if dt > 1e-6:
                self.current_racket_vel = (pos - self._prev_racket_pos) / dt

        self.current_racket_pos = pos
        self._prev_racket_pos = pos
        self._prev_racket_time = now

    # ================================================================
    # Contact handler
    # ================================================================

    def handle_ball_contacts(self, msg: Contacts):
        if self.phase != 'active' or self.episode_done:
            return

        for contact in msg.contacts:
            c1 = contact.collision1.name
            c2 = contact.collision2.name
            pair = f'{c1} {c2}'

            self.get_logger().debug(f'Contatto: {pair}')

            if 'floor' in pair or 'ground' in pair:
                self._terminate_episode('Palla a terra.', penalty=True)
                return

            if 'table_top_own_collision' in pair and not self.has_bounced:
                self.has_bounced = True
                self.bounce_bonus_pending = True
                self.get_logger().info('Primo rimbalzo valido nel campo robot.')
                return

            is_racket = 'racket_collision' in pair or 'handle_collision' in pair
            if is_racket:
                if not self.has_bounced:
                    self._terminate_episode('Fallo: colpo prima del rimbalzo.', penalty=True)
                    return
                if not self.racket_hit:
                    self.racket_hit = True
                    self.hit_bonus_pending = True
                    self.get_logger().info('Colpo valido dopo rimbalzo.')
                    return

            if any(s in pair for s in ('lower_arm_collision', 'upper_arm_collision', 'elbow_collision')):
                self._terminate_episode('Fallo: palla sul corpo del robot.', penalty=True)
                return

            if 'table_top_opponent_collision' in pair and self.racket_hit:
                self.success_bonus_pending = True
                self._terminate_episode('Punto valido nel campo avversario.', penalty=False)
                return

            if 'net_collision' in pair:
                self.get_logger().info('Contatto con la rete.')

    # ================================================================
    # Episode management
    # ================================================================

    def _reset_episode_flags(self):
        self.episode_active = False
        self.episode_done = False
        self.has_bounced = False
        self.racket_hit = False
        self.first_valid_active_pose_seen = False
        self.bounce_bonus_pending = False
        self.hit_bonus_pending = False
        self.fault_penalty_pending = False
        self.success_bonus_pending = False
        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._prev_ball_time = None

    def _terminate_episode(self, reason: str, penalty: bool):
        """
        Chiamato da context sincroni (topic callback, timer).
        Usa fire-and-forget per la pausa: non possiamo `await` qui.
        Protetto da lock per evitare doppia terminazione concorrente con
        MultiThreadedExecutor + ReentrantCallbackGroup.
        """
        with self._terminate_lock:
            if self.episode_done:
                return
            # Imposta i flag PRIMA di rilasciare il lock, così callback
            # concorrenti vedranno episode_done=True al loro check.
            self.episode_done = True
            self.episode_active = False
            self.phase = 'done'

        self.get_logger().info(f'Episodio terminato: {reason}')
        if penalty:
            self.fault_penalty_pending = True
        self._pause_sim_nowait()

    def _ball_out_of_bounds(self, pos: np.ndarray):
        """
        Ritorna (is_oob, reason). reason descrive quale coordinata è fuori,
        utile per il logging.
        """
        x, y, z = pos
        if x < FIELD_X_MIN:
            return True, f'x={x:.2f} < {FIELD_X_MIN}'
        if x > FIELD_X_MAX:
            return True, f'x={x:.2f} > {FIELD_X_MAX}'
        if y < FIELD_Y_MIN:
            return True, f'y={y:.2f} < {FIELD_Y_MIN}'
        if y > FIELD_Y_MAX:
            return True, f'y={y:.2f} > {FIELD_Y_MAX}'
        if z > FIELD_Z_MAX:
            return True, f'z={z:.2f} > {FIELD_Z_MAX}'
        return False, ''

    # ================================================================
    # Sim control — varianti async (per service handlers)
    # e nowait (per topic callbacks/timer).
    # ================================================================

    def _pause_sim_nowait(self):
        req = ControlWorld.Request()
        req.world_control.pause = True
        self.control_world_client.call_async(req)

    async def _pause_sim_async(self):
        req = ControlWorld.Request()
        req.world_control.pause = True
        await self.control_world_client.call_async(req)

    async def _play_sim_async(self):
        req = ControlWorld.Request()
        req.world_control.pause = False
        await self.control_world_client.call_async(req)

    async def _set_ball_state_async(self, p0, v0) -> bool:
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
            msg = resp.message if resp is not None else 'no response'
            self.get_logger().error(f'set_ball_state fallito: {msg}')
            return False
        return True

    async def _reset_episode_async(self) -> bool:
        await self._pause_sim_async()

        p0          = self.sample_initial_ball_position()
        p_target    = self.sample_target_point_near_robot()
        flight_time = self.sample_flight_time()
        v0 = self.compute_ballistic_velocity(p0, p_target, flight_time)
        v0 += np.random.normal(0.0, [0.15, 0.15, 0.05])

        self.get_logger().info(
            f'reset_episode: p0={np.round(p0,2).tolist()}, '
            f'p_target={np.round(p_target,2).tolist()}, '
            f'T={flight_time:.2f}s, v0={np.round(v0,2).tolist()}'
        )

        return await self._set_ball_state_async(p0, v0)

    # ================================================================
    # Sampling helpers
    # ================================================================

    def compute_ballistic_velocity(self, p0, p_target, flight_time, g=9.81):
        p0       = np.array(p0,       dtype=float)
        p_target = np.array(p_target, dtype=float)
        gravity  = np.array([0.0, 0.0, -g])
        return (p_target - p0 - 0.5 * gravity * flight_time**2) / flight_time

    def sample_initial_ball_position(self):
        return np.array([
            np.random.uniform(-1.20, -0.70),
            np.random.uniform(-0.45,  0.45),
            np.random.uniform( 0.95,  1.20),
        ])

    def sample_target_point_near_robot(self):
        return np.array([
            np.random.uniform(0.55, 1.10),
            np.random.uniform(-0.35, 0.35),
            np.random.uniform(0.85, 1.10),
        ])

    def sample_flight_time(self):
        return np.random.uniform(0.65, 1.00)

    # ================================================================
    # Reward
    # ================================================================

    def _reward_cb(self):
        reward_msg = Float64()
        reward_msg.data = self.get_reward()
        self.reward_pub.publish(reward_msg)

        done_msg = Bool()
        done_msg.data = bool(self.episode_done)
        self.episode_done_pub.publish(done_msg)

    def get_reward(self) -> float:
        if not self.episode_active and not self.episode_done:
            return 0.0

        reward = 0.0

        ball_pos = self.current_ball_pos
        ball_vel = self.current_ball_vel
        racket_pos = self.current_racket_pos
        racket_vel = self.current_racket_vel

        # ball_pos is None significa "in attesa della prima pose post-start":
        # è uno stato transient legittimo, non un errore. NaN/Inf invece sì.
        if ball_pos is None:
            return 0.0

        if not np.all(np.isfinite(ball_pos)):
            if self.episode_active:
                self._terminate_episode('ball_pos non finita (NaN/Inf).', penalty=True)
            return -10.0

        if not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)

        # --- Bonus/penalty da eventi di contatto ---
        if self.bounce_bonus_pending:
            reward += 3.0
            self.bounce_bonus_pending = False

        if self.hit_bonus_pending:
            reward += 10.0
            self.hit_bonus_pending = False

        if self.success_bonus_pending:
            reward += 25.0
            self.success_bonus_pending = False

        if self.fault_penalty_pending:
            reward -= 15.0
            self.fault_penalty_pending = False

        if self.episode_done:
            return float(reward)

        # --- Controlli OOB e caduta ---
        if self.first_valid_active_pose_seen:
            is_oob, oob_reason = self._ball_out_of_bounds(ball_pos)
            if is_oob:
                self._terminate_episode(f'Pallina fuori dai limiti ({oob_reason}).', penalty=True)
                reward -= 10.0
                return float(reward)

            if ball_pos[2] < TABLETOP_HEIGHT - 0.05:
                self._terminate_episode(
                    f'Pallina caduta sotto il tavolo (z={ball_pos[2]:.2f}).',
                    penalty=True,
                )
                reward -= 10.0
                return float(reward)

        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            return float(reward)

        if not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        # --- Reward denso pre-colpo ---
        if not self.racket_hit:
            dist = np.linalg.norm(racket_pos - ball_pos)
            if np.isfinite(dist):
                reward += 2.0 * np.exp(-dist / 0.35)

            direction = ball_pos - racket_pos
            d_norm = np.linalg.norm(direction)
            if np.isfinite(d_norm) and d_norm > 1e-6:
                approach = np.dot(racket_vel, direction / d_norm)
                if np.isfinite(approach):
                    reward += 0.5 * np.clip(approach, -1.0, 1.0)

        # --- Reward denso post-colpo ---
        else:
            vx_toward_opponent = -ball_vel[0]
            if np.isfinite(vx_toward_opponent):
                reward += 5.0 * np.clip(vx_toward_opponent / 5.0, 0.0, 1.0)

            min_safe_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS
            if ball_pos[2] > min_safe_z:
                reward += 1.0

        return float(reward)

    # ================================================================
    # Utilities
    # ================================================================

    def _wait_for_services(self):
        for client, name in [
            (self.set_ball_state_client, '/simulation_manager/set_ball_state'),
            (self.control_world_client,  '/world/ping_pong_world/control'),
        ]:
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
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()