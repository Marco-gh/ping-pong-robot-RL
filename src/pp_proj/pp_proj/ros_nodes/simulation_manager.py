import threading

import numpy as np

import rclpy
from rclpy.node import Node, get_logger
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from geometry_msgs.msg import Pose, Twist, PoseStamped
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.srv import SetBallState, GetReward
from std_srvs.srv import Trigger

from pp_proj.ros_nodes.kinematic import forward_kinematics

from pp_proj.launch.config import (
    TABLETOP_HEIGHT,
    BALL_RADIUS,
    NET_HEIGHT,
    MIN_BALL_X,
    MAX_BALL_X,
    MIN_BALL_Y,
    MAX_BALL_Y,
    MIN_BALL_Z,
    MAX_BALL_Z,
    RACKET_LINK_RADIUS,
    PHYSICS_EXPLOSION_LIMIT,
)

RACKET_HIT_REWARD = 25.0
POINT_SCORED_REWARD = 100.0
POINT_LOST_REWARD = -10.0
FAULT_REWARD = -10.0

# Dense reward — scalati rispetto alle reward terminali.
# Con max_episode_steps=100 e dist media ~1m:
#   DIST_PENALTY_SCALE=0.1  → -10 totale  (≈ POINT_LOST_REWARD)
#   APPROACH_REWARD_SCALE   →  +5 totale max
#   POST_HIT_VX_SCALE       →  +5 per step max (~10 step post-hit → +50)
#   POST_HIT_Z_REWARD       →  +1 per step    (~10 step post-hit → +10)
DIST_PENALTY_SCALE = 0.1
APPROACH_REWARD_SCALE = 0.05
POST_HIT_VX_SCALE = 5.0
POST_HIT_Z_REWARD = 1.0

class SimulationManager(Node):

    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'
        self.shot_count = 0

        # ============================================================
        # Stato episodio
        # ============================================================
        # idle      = pronto, simulazione in pausa
        # resetting = reset in corso
        # starting = sim ripresa, attesa prima posa valida della nuova pallina
        # active   = episodio realmente attivo
        # done     = episodio terminato
        self.phase = 'idle'

        self.episode_active = False
        self.episode_done = False

        self.has_bounced = False
        self.racket_hit = False

        # Posizione/velocità richieste al reset.
        # Servono solo per filtrare eventuali pose vecchie appena dopo lo start.
        self.expected_p0 = None
        self.expected_v0 = None

        # Se la prima posa dopo lo start è troppo lontana da p0, viene ignorata.
        # Questo evita terminazioni assurde dovute a pose vecchie/bufferizzate.
        self.starting_pose_tolerance = 0.30
        self.ignored_starting_poses = 0

        # Reward
        self.terminal_reward = 0.0
        self.hit_bonus_pending = False

        # Protezione contro doppie terminazioni concorrenti
        self._terminate_lock = threading.Lock()

        # Soglia temporale per filtrare pose stantie dopo il reset.
        # Ogni pose con sim-time <= questo valore viene scartata silenziosamente
        # durante la fase 'starting' (è un messaggio della traiettoria precedente).
        self._reset_ball_time_threshold: float = 0.0

        self._JOINT_ORDER = [
            'waist_joint', 'shoulder_joint', 'elbow_joint',
            'x_wrist_joint', 'y_wrist_joint', 'z_wrist_joint',
        ]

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
        # Callback group
        # ============================================================
        self._cb_group = ReentrantCallbackGroup()

        # ============================================================
        # Service clients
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

        self.get_reward_srv = self.create_service(
            GetReward,
            '/simulation_manager/get_reward',
            self.handle_get_reward,
            callback_group=self._cb_group,
        )

        # ============================================================
        # Publishers verso RosInterface
        # ============================================================
        self.episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            10,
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


        self._joint_positions: dict = {}

        self.joint_state_sub = self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_state_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            callback_group=self._cb_group,
        )

        self._wait_for_services()

        self.get_logger().info('SimulationManager inizializzato.')

    # ================================================================
    # Service handlers
    # ================================================================

    async def handle_reset_episode(self, _request, response):
        """
        Reset pulito:
        1. mette Gazebo in pausa;
        2. azzera lo stato interno;
        3. genera p0 e v0;
        4. chiama il plugin SetBallState;
        5. segnala episodio pronto.
        """
        if self.phase == 'resetting':
            response.success = False
            response.message = 'Reset già in corso.'
            return response

        self.get_logger().info('handle_reset_episode: reset in corso.')

        self.phase = 'resetting'
        # Salva l'ultimo sim-time ricevuto prima del reset.
        # Qualunque posa con timestamp <= a questo è stantia (episodio precedente)
        # e verrà scartata silenziosamente nella fase 'starting'.
        self._reset_ball_time_threshold = (
            self._prev_ball_time if self._prev_ball_time is not None else 0.0
        )
        self._reset_episode_flags()

        await self._pause_sim_async()

        p0 = self.sample_initial_ball_position()
        p_target = self.sample_target_point_near_robot()
        flight_time = self.sample_flight_time()

        v0 = self.compute_ballistic_velocity(p0, p_target, flight_time)

        # Rumore piccolo, non sufficiente a generare dinamiche assurde.
        v0 += np.random.normal(0.0, [0.10, 0.10, 0.03])

        self.expected_p0 = p0.copy()
        self.expected_v0 = v0.copy()

        self.get_logger().info(
            f'reset_episode: '
            f'p0={np.round(p0, 2).tolist()}, '
            f'p_target={np.round(p_target, 2).tolist()}, '
            f'T={flight_time:.2f}s, '
            f'v0={np.round(v0, 2).tolist()}'
        )

        ok = await self._set_ball_state_async(p0, v0)

        if not ok:
            self.phase = 'idle'
            response.success = False
            response.message = 'reset_episode fallito: set_ball_state non riuscito.'
            return response

        self.phase = 'idle'

        ready_msg = Bool()
        ready_msg.data = True
        self.episode_ready_pub.publish(ready_msg)

        response.success = True
        response.message = 'Episodio pronto.'
        return response

    async def handle_start_episode(self, _request, response):
        """
        Riprende Gazebo, ma NON dichiara subito l'episodio active.
        L'episodio diventa active solo quando arriva una posa plausibile
        della pallina vicino alla p0 appena richiesta.
        """
        if self.phase != 'idle':
            response.success = False
            response.message = f'Impossibile avviare: fase = {self.phase}.'
            return response

        if self.expected_p0 is None:
            response.success = False
            response.message = 'Impossibile avviare: nessun reset valido eseguito.'
            return response

        self.get_logger().info('handle_start_episode: avvio episodio.')

        # Scarta qualsiasi stato precedente.
        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._prev_ball_time = None

        self.episode_active = False
        self.episode_done = False
        self.phase = 'starting'
        self.ignored_starting_poses = 0
        self.shot_count += 1

        # We do NOT run _play_sim_async() here.
        # Instead, the gym environment will step Gazebo synchronously using multi_step!
        # await self._play_sim_async()

        response.success = True
        response.message = 'Episodio avviato.'
        return response

    # ================================================================
    # Pose callbacks
    # ================================================================

    def _handle_ball_pose(self, msg: PoseStamped):
        p = msg.pose.position
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)

        if not np.all(np.isfinite(pos)):
            if self.phase in ('starting', 'active'):
                self._terminate_episode(
                    'ball_pos non finita nella callback pose.',
                    terminal_reward=0.0,
                )
            return
        
        pos_norm = np.linalg.norm(pos)
        if pos_norm > PHYSICS_EXPLOSION_LIMIT:
            if self.phase in ('starting', 'active'):
                self.get_logger().warn(
                    f'Posa ODE esplosa scartata: |pos|={pos_norm:.1f}m',
                    throttle_duration_sec=1.0,
                )
            # In fase active, forza terminazione senza penalty
            if self.phase == 'active':
                self._terminate_episode(
                    f'Esplosione numerica ODE: |pos|={pos_norm:.1f}m',
                    terminal_reward=0.0,
                )
            return  # NON incrementa ignored_starting_poses

        now = self._stamp_to_sec(msg.header.stamp)

        # ── Fase starting ──────────────────────────────────────────────────────
        if self.phase == 'starting':
            if self.expected_p0 is None:
                return

            # Filtro temporale: zombie pre-reset, scartati silenziosamente
            if now <= self._reset_ball_time_threshold:
                return

            dist_from_p0 = np.linalg.norm(pos - self.expected_p0)
            if not np.isfinite(dist_from_p0):
                return

            # if dist_from_p0 > self.starting_pose_tolerance:
            #     self.ignored_starting_poses += 1
            #     if self.ignored_starting_poses <= 5:
            #         self.get_logger().warn(
            #             f'Pose ignorata durante starting: '
            #             f'pos={np.round(pos, 2).tolist()}, '
            #             f'attesa vicino a p0={np.round(self.expected_p0, 2).tolist()}, '
            #             f'dist={dist_from_p0:.2f}'
            #         )
            #     if self.ignored_starting_poses >= 30:
            #         self.get_logger().error(
            #             f'Pallina non arriva vicino a p0 dopo {self.ignored_starting_poses} '
            #             f'pose ignorate (dist attuale={dist_from_p0:.2f}m). '
            #             f'Forzo terminazione per reset.'
            #         )
            #         self._terminate_episode(
            #             'Fallimento starting: pallina non raggiunge p0.',
            #             terminal_reward=0.0,
            #         )
            #     return

            # Posa valida → attivazione atomica con lock
            with self._terminate_lock:
                if self.phase != 'starting':
                    return  # altro thread già attivato, ignora
                self.phase = 'active'
                self.episode_active = True
                self.episode_done = False
                self.current_ball_pos = pos
                self.current_ball_vel = np.zeros(3, dtype=np.float64)
                self._prev_ball_pos = pos
                self._prev_ball_time = now

            # Log DOPO il lock: stampato una sola volta
            self.get_logger().info(
                f'Prima pose valida nuovo episodio: '
                f'pos={np.round(pos, 2).tolist()}, '
                f'dist_da_p0={dist_from_p0:.3f}'
            )
            return

        # ── Fasi idle / resetting / done: ignora ──────────────────────────────
        if self.phase != 'active':
            return

        # ── Fase active: aggiorna posizione e velocità ────────────────────────
        if self._prev_ball_pos is not None and self._prev_ball_time is not None:
            dt = now - self._prev_ball_time
            if dt > 1e-6:
                vel = (pos - self._prev_ball_pos) / dt
                if np.all(np.isfinite(vel)):
                    self.current_ball_vel = vel

        self.current_ball_pos = pos
        self._prev_ball_pos = pos
        self._prev_ball_time = now

    def _joint_state_callback(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            self._joint_positions[name] = float(pos)

        if not all(k in self._joint_positions for k in self._JOINT_ORDER):
            return  # joint state ancora incompleto

        q = [self._joint_positions[k] for k in self._JOINT_ORDER]

        # FK in frame braccio (wrist→tip = L4 = 0.10m)
        pos_arm, R06 = forward_kinematics(q)

        # Correzione: il centro della racket_link è a RACKET_LINK_RADIUS = 0.08m
        # oltre il tip dell'handle, lungo l'asse di approccio n = R06[:,0]
        n = R06[:, 0]
        pos_arm = pos_arm + RACKET_LINK_RADIUS * n

        # Trasformazione frame braccio → world
        # Base: (1.60, 0, 0), Rz(π) → x_w = 1.60 - x_arm, y_w = -y_arm, z_w = z_arm
        pos_world = np.array([1.60 - pos_arm[0], -pos_arm[1], pos_arm[2]])

        if not np.all(np.isfinite(pos_world)):
            return

        now = self._stamp_to_sec(msg.header.stamp)
        if self._prev_racket_pos is not None and self._prev_racket_time is not None:
            dt = now - self._prev_racket_time
            if dt > 1e-6:
                vel = (pos_world - self._prev_racket_pos) / dt
                if np.all(np.isfinite(vel)):
                    self.current_racket_vel = vel

        self.current_racket_pos = pos_world
        self._prev_racket_pos = pos_world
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

            if 'ground' in pair or 'torso' in pair:
                if self.has_bounced or self.racket_hit:
                    self._terminate_episode(
                        'Punto avversario: pallina a terra dopo rimbalzo o colpo.',
                        terminal_reward=POINT_LOST_REWARD,
                    )
                else:
                    self._terminate_episode(
                        'Lancio sbagliato, pallina a terra.',
                        terminal_reward=0,
                    )
                return

            if 'table_top_own_collision' in pair and not self.has_bounced:
                self.has_bounced = True
                self.get_logger().info('Primo rimbalzo valido nel campo robot.')
                return

            if 'racket_collision' in pair or 'handle_collision' in pair:
                if not self.has_bounced:
                    self._terminate_episode(
                        'Fallo: colpo prima del rimbalzo.',
                        terminal_reward=FAULT_REWARD,
                    )
                    return

                if not self.racket_hit:
                    self.racket_hit = True
                    self.hit_bonus_pending = True
                    self.get_logger().info('Colpo valido dopo rimbalzo.')
                    return

            if any(s in pair for s in (
                'lower_arm_collision',
                'upper_arm_collision',
                'elbow_collision',
            )):
                self._terminate_episode(
                    'Fallo: palla sul corpo del robot.',
                    terminal_reward=FAULT_REWARD,
                )
                return

            if 'table_top_opponent_collision' in pair and self.racket_hit:
                self._terminate_episode(
                    'Punto valido nel campo avversario.',
                    terminal_reward=POINT_SCORED_REWARD,
                )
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

        self.hit_bonus_pending = False

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._prev_ball_time = None

        self.last_reward = 0.0
        self.terminal_reward = 0.0

        self.ignored_starting_poses = 0

    def _terminate_episode(self, reason: str, terminal_reward: float):
        """
        Terminazione robusta e semplice.
        La reward terminale viene salvata e ripubblicata finché non parte
        il reset successivo.
        """
        with self._terminate_lock:
            if self.episode_done:
                return

            self.episode_done = True
            self.episode_active = False
            self.phase = 'done'

            self.terminal_reward = float(terminal_reward)

        self.get_logger().info(
            f'Episodio terminato: {reason} | '
            f'terminal_reward={self.terminal_reward:+.2f}'
        )

        self._pause_sim_nowait()

    def _ball_out_of_bounds(self, pos: np.ndarray):
        x, y, z = pos

        if x < MIN_BALL_X:
            return True, f'x={x:.2f} < {MIN_BALL_X}'
        if x > MAX_BALL_X:
            return True, f'x={x:.2f} > {MAX_BALL_X}'
        if y < MIN_BALL_Y:
            return True, f'y={y:.2f} < {MIN_BALL_Y}'
        if y > MAX_BALL_Y:
            return True, f'y={y:.2f} > {MAX_BALL_Y}'
        if z < MIN_BALL_Z:
            return True, f'z={z:.2f} < {MIN_BALL_Z}'
        if z > MAX_BALL_Z:
            return True, f'z={z:.2f} > {MAX_BALL_Z}'

        return False, ''

    # ================================================================
    # Sim control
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

        if resp is None:
            self.get_logger().error('set_ball_state fallito: risposta nulla.')
            return False

        if not resp.success:
            self.get_logger().error(f'set_ball_state fallito: {resp.message}')
            return False

        self.get_logger().info(f'set_ball_state OK: {resp.message}')
        return True

    # ================================================================
    # Sampling helpers
    # ================================================================

    def compute_ballistic_velocity(self, p0, p_target, flight_time, g=9.81):
        p0 = np.array(p0, dtype=np.float64)
        p_target = np.array(p_target, dtype=np.float64)

        gravity = np.array([0.0, 0.0, -g], dtype=np.float64)

        return (p_target - p0 - 0.5 * gravity * flight_time**2) / flight_time

    def sample_initial_ball_position(self):
        return np.array([
            np.random.uniform(-1.20, -0.70),
            np.random.uniform(-0.45, 0.45),
            np.random.uniform(0.95, 1.20),
        ], dtype=np.float64)

    def sample_target_point_near_robot(self):
        return np.array([
            np.random.uniform(0.55, 1.10),
            np.random.uniform(-0.35, 0.35),
            np.random.uniform(0.85, 1.10),
        ], dtype=np.float64)

    def sample_flight_time(self):
        return np.random.uniform(0.75, 1.10)

    # ================================================================
    # Reward
    # ================================================================

    def handle_get_reward(self, _request, response):
        response.reward = self.get_reward()
        response.episode_done = bool(self.episode_done)
        return response

    def get_reward(self) -> float:
        if self.episode_done:
            return float(self.terminal_reward)

        if self.phase != 'active' or not self.episode_active:
            return 0.0

        reward = 0.0

        ball_pos = self.current_ball_pos
        ball_vel = self.current_ball_vel
        racket_pos = self.current_racket_pos
        racket_vel = self.current_racket_vel

        if ball_pos is None:
            return 0.0

        if not np.all(np.isfinite(ball_pos)):
            self._terminate_episode(
                'ball_pos non finita.',
                terminal_reward=0.0,
            )
            return 0.0

        if not np.all(np.isfinite(ball_vel)):
            self.get_logger().warn('ball_vel non finita.')
            ball_vel = np.zeros(3, dtype=np.float64)

        # ------------------------------------------------------------
        # Bonus eventi non terminali
        # ------------------------------------------------------------

        if self.hit_bonus_pending:
            reward += RACKET_HIT_REWARD
            self.hit_bonus_pending = False

        # ------------------------------------------------------------
        # Terminazioni geometriche
        # ------------------------------------------------------------
        is_oob, oob_reason = self._ball_out_of_bounds(ball_pos)
        if is_oob:
            if self.racket_hit:
                self._terminate_episode(
                    f'Punto avversario: pallina fuori dai limiti dopo il colpo ({oob_reason}).',
                    terminal_reward=POINT_LOST_REWARD,
                )
                return POINT_LOST_REWARD
            else:
                self._terminate_episode(
                    f'Pallina fuori dai limiti ({oob_reason}).',
                    terminal_reward=0.0,
                )
                return 0.0

        # ------------------------------------------------------------
        # Reward denso semplice
        # ------------------------------------------------------------
        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            self.get_logger().warn('Racket_pos non disponibile o non finita.')
            return float(reward)

        if not np.all(np.isfinite(racket_vel)):
            self.get_logger().warn('Racket_vel non finita.')
            racket_vel = np.zeros(3, dtype=np.float64)

        if not self.racket_hit:
            dist = np.linalg.norm(racket_pos - ball_pos)

            if np.isfinite(dist):
                reward -= DIST_PENALTY_SCALE * dist

            direction = ball_pos - racket_pos
            d_norm = np.linalg.norm(direction)

            if np.isfinite(d_norm) and d_norm > 1e-6:
                approach = np.dot(racket_vel, direction / d_norm)

                if np.isfinite(approach):
                    reward += APPROACH_REWARD_SCALE * np.clip(approach, -1.0, 1.0)

        else:
            # Dopo il colpo, premia una pallina che va verso il campo avversario.
            vx_toward_opponent = -ball_vel[0]

            if np.isfinite(vx_toward_opponent):
                reward += POST_HIT_VX_SCALE * np.clip(vx_toward_opponent / 5.0, 0.0, 1.0)

            min_safe_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS

            if ball_pos[2] > min_safe_z:
                reward += POST_HIT_Z_REWARD

        return float(reward)

    # ================================================================
    # Utilities
    # ================================================================

    def _wait_for_services(self):
        services = [
            (self.set_ball_state_client, '/simulation_manager/set_ball_state'),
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