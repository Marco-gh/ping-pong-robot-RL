import threading
import time

import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from sensor_msgs.msg import JointState
from std_msgs.msg import Bool
from geometry_msgs.msg import Pose, Twist, PoseStamped
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.srv import SetBallState, GetReward, StepSim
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
FAULT_REWARD = -5.0

DIST_SHAPING_SCALE = 3.0          # era 2.0
APPROACH_REWARD_SCALE = 0.25      # era 0.05 — segnale di velocità troppo debole
BALL_PREDICT_DT = 0.10            # look-ahead pre-rimbalzo
BALL_PREDICT_DT_POST = 0.35       # look-ahead post-rimbalzo (orizzonte più lungo)
BOUNCE_URGENCY = 3.0              # moltiplicatore shaping dopo il rimbalzo

POST_HIT_VX_SCALE = 0.5           # era 0.0 — abilitato
POST_HIT_Z_REWARD = 0.1           # era 0.0 — abilitato

# Fase starting: pose esplose tollerate prima di forzare reset.
_MAX_EXPLODED_STARTING_POSES = 200

# Fase starting: pose finite ma troppo lontane da p0.
_MAX_FAR_STARTING_POSES = 30

# Distanza massima accettabile tra la prima posa valida e p0.
# Non troppo piccola: la pallina può già essersi mossa quando arriva il primo topic.
STARTING_POSE_MAX_DIST = 2.0

# Verifica leggera dopo il reset, prima di dire "episode_ready".
POST_RESET_MAX_DIST = 0.75

# Numero di step Gazebo usati per far applicare il comando del plugin.
# Con max_step_size = 0.001, 8 step = 8 ms.
POST_RESET_SETTLE_STEPS = 8


class SimulationManager(Node):

    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'
        self.shot_count = 0
        self._ep_step_count = 0

        # ============================================================
        # Stato episodio
        # ============================================================
        # idle      → pronto, simulazione in pausa
        # resetting → reset in corso
        # starting  → attesa della prima posa valida del nuovo episodio
        # active    → episodio realmente attivo
        # done      → episodio terminato, in attesa del prossimo reset
        self.phase = 'idle'

        self.episode_active = False
        self.episode_done = False

        self.has_bounced = False
        self.racket_hit = False

        # Stato richiesto al reset corrente.
        self.expected_p0 = None
        self.expected_v0 = None

        # Reward
        self.terminal_reward = 0.0
        self.hit_bonus_pending = False
        self._prev_dist = None
        self._was_bounced = False

        # Protezione contro doppie terminazioni e transizioni concorrenti.
        self._terminate_lock = threading.Lock()

        # Pose con sim-time <= questa soglia sono vecchie.
        self._reset_ball_time_threshold = 0.0

        # Contatori fase starting.
        self._starting_exploded_count = 0
        self._starting_far_pose_count = 0

        self._JOINT_ORDER = [
            'waist_joint',
            'shoulder_joint',
            'elbow_joint',
            'x_wrist_joint',
            'y_wrist_joint',
            'z_wrist_joint',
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
        # Callback groups
        # ============================================================
        # Service handlers e client: possono girare in parallelo tra loro.
        self._cb_group = ReentrantCallbackGroup()

        # Subscriber di stato (contact, posa pallina, joint): esecuzione
        # sequenziale (FIFO). Garantisce che quando la posa di uno step è
        # processata, tutti i contact dello stesso batch siano già elaborati.
        self._cb_group_state = MutuallyExclusiveCallbackGroup()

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

        # Sostituisce la coppia (ControlWorld + GetReward) chiamata dal
        # RosInterface: avanza la sim di N step e risponde con reward+done
        # solo dopo aver processato tutti i callback dello step.
        self.step_sim_srv = self.create_service(
            StepSim,
            '/simulation_manager/step_sim',
            self.handle_step_sim,
            callback_group=self._cb_group,
        )

        # ============================================================
        # Publisher verso RosInterface
        # ============================================================
        self.episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            10,
        )

        # ============================================================
        # Subscriber da Gazebo  (MutuallyExclusive → esecuzione FIFO)
        # ============================================================
        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self.handle_ball_contacts,
            10,
            callback_group=self._cb_group_state,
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
            callback_group=self._cb_group_state,
        )

        self._joint_positions = {}

        self.joint_state_sub = self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_state_callback,
            QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT),
            callback_group=self._cb_group_state,
        )

        self._wait_for_services()
        self.get_logger().info('SimulationManager inizializzato.')

    # ================================================================
    # Service handlers
    # ================================================================

    async def handle_reset_episode(self, _request, response):
        """
        Reset:
          1. mette Gazebo in pausa;
          2. azzera lo stato interno;
          3. genera p0 e v0;
          4. chiama il plugin SetBallState;
          5. fa pochi step per applicare il comando;
          6. pubblica episode_ready.
        """
        if self.phase == 'resetting':
            response.success = False
            response.message = 'Reset già in corso.'
            return response

        self.get_logger().info('handle_reset_episode: reset in corso.')

        self.phase = 'resetting'

        # Cattura l'ultimo sim-time valido prima di pulire lo stato.
        # Le pose con timestamp <= questa soglia sono considerate vecchie.
        self._reset_ball_time_threshold = (
            self._prev_ball_time if self._prev_ball_time is not None else 0.0
        )

        self._reset_episode_flags()

        await self._pause_sim_async()

        p0 = self.sample_initial_ball_position()
        p_target = self.sample_target_point_near_robot()
        T = self.sample_flight_time()

        v0 = self.compute_ballistic_velocity(p0, p_target, T)
        v0 += np.random.normal(0.0, [0.10, 0.10, 0.03])

        self.expected_p0 = p0.copy()
        self.expected_v0 = v0.copy()

        self.get_logger().info(
            f'reset_episode: '
            f'p0={np.round(p0, 2).tolist()}, '
            f'p_target={np.round(p_target, 2).tolist()}, '
            f'T={T:.2f}s, '
            f'v0={np.round(v0, 2).tolist()}'
        )

        ok = await self._set_ball_state_async(p0, v0)

        if not ok:
            self.phase = 'idle'
            response.success = False
            response.message = 'reset_episode fallito: set_ball_state non riuscito.'
            return response

        # Fa avanzare Gazebo di pochi step mentre resta controllato.
        # Serve per far eseguire il comando al plugin prima di dire "ready".
        await self._step_sim_async(POST_RESET_SETTLE_STEPS)

        # Verifica post-reset con retry: se la pallina è lontana da p0,
        # il plugin potrebbe non aver applicato il comando. Ritentiamo.
        _MAX_RESET_RETRIES = 3
        for retry in range(_MAX_RESET_RETRIES):
            if self.current_ball_pos is not None:
                dist = np.linalg.norm(self.current_ball_pos - p0)

                self.get_logger().info(
                    f'Verifica post-reset (tentativo {retry+1}): '
                    f'ball_pos={np.round(self.current_ball_pos, 3).tolist()}, '
                    f'p0={np.round(p0, 3).tolist()}, '
                    f'dist={dist:.3f}m'
                )

                if not np.isfinite(dist) or dist <= POST_RESET_MAX_DIST:
                    break

                self.get_logger().warn(
                    f'Reset sospetto (dist={dist:.2f}m), riprovo set_ball_state '
                    f'(tentativo {retry+1}/{_MAX_RESET_RETRIES}).'
                )
            else:
                self.get_logger().warn(
                    f'Verifica post-reset: nessuna posa ricevuta (tentativo {retry+1}).'
                )

            if retry < _MAX_RESET_RETRIES - 1:
                ok = await self._set_ball_state_async(p0, v0)
                if not ok:
                    break
                await self._step_sim_async(POST_RESET_SETTLE_STEPS)

        self.phase = 'idle'

        ready_msg = Bool()
        ready_msg.data = True
        self.episode_ready_pub.publish(ready_msg)

        response.success = True
        response.message = 'Episodio pronto.'
        return response

    async def handle_start_episode(self, _request, response):
        """
        Transizione idle → starting.

        Non riprende la simulazione: ci pensa il gym con i multi_step.
        L'episodio diventa active solo alla prima posa valida.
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

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._prev_ball_time = None

        self.episode_active = False
        self.episode_done = False

        self._starting_exploded_count = 0
        self._starting_far_pose_count = 0

        self.phase = 'starting'
        self.shot_count += 1
        self._ep_step_count = 0

        self.get_logger().info(
            f'[EP START shot={self.shot_count}] '
            f'p0={np.round(self.expected_p0, 3).tolist()} '
            f'v0={np.round(self.expected_v0, 3).tolist()}'
        )

        response.success = True
        response.message = 'Episodio avviato.'
        return response

    # ================================================================
    # Ball pose callback
    # ================================================================

    def _handle_ball_pose(self, msg: PoseStamped):
        p = msg.pose.position
        pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        now = self._stamp_to_sec(msg.header.stamp)

        # ------------------------------------------------------------
        # 1. NaN / Inf
        # ------------------------------------------------------------
        if not np.all(np.isfinite(pos)):
            if self.phase in ('starting', 'active'):
                self._terminate_episode(
                    'ball_pos non finita.',
                    terminal_reward=0.0,
                )
            return

        pos_norm = np.linalg.norm(pos)

        # ------------------------------------------------------------
        # 2. Esplosione numerica
        # ------------------------------------------------------------
        if pos_norm > PHYSICS_EXPLOSION_LIMIT:
            if self.phase == 'active':
                self.get_logger().warn(
                    f'Posa ODE esplosa scartata: |pos|={pos_norm:.1f}m',
                    throttle_duration_sec=1.0,
                )
                self._terminate_episode(
                    f'Esplosione numerica ODE: |pos|={pos_norm:.1f}m',
                    terminal_reward=0.0,
                )

            elif self.phase == 'starting':
                self.get_logger().warn(
                    f'Posa ODE esplosa in starting: |pos|={pos_norm:.1f}m',
                    throttle_duration_sec=1.0,
                )

                abort = False

                with self._terminate_lock:
                    if self.phase == 'starting':
                        self._starting_exploded_count += 1

                        if self._starting_exploded_count > _MAX_EXPLODED_STARTING_POSES:
                            abort = True

                if abort:
                    self._terminate_episode(
                        'Fallimento starting: ODE instabile, troppe pose esplose.',
                        terminal_reward=0.0,
                    )

            return

        # ------------------------------------------------------------
        # 3. Durante resetting: salva solo pose post-reset per verifica.
        # ------------------------------------------------------------
        if self.phase == 'resetting':
            if now <= self._reset_ball_time_threshold:
                return

            self.current_ball_pos = pos
            self.current_ball_vel = np.zeros(3, dtype=np.float64)
            self._prev_ball_pos = pos
            self._prev_ball_time = now
            return

        # ------------------------------------------------------------
        # 4. Fase starting: attiva solo se la posa è plausibile.
        # ------------------------------------------------------------
        if self.phase == 'starting':
            # Scarta pose dell'episodio precedente.
            if now <= self._reset_ball_time_threshold:
                return

            if self.expected_p0 is not None:
                dist_from_p0 = np.linalg.norm(pos - self.expected_p0)

                if not np.isfinite(dist_from_p0):
                    return

                if dist_from_p0 > STARTING_POSE_MAX_DIST:
                    abort = False

                    with self._terminate_lock:
                        if self.phase == 'starting':
                            self._starting_far_pose_count += 1

                            if self._starting_far_pose_count <= 5:
                                self.get_logger().warn(
                                    f'Pose starting troppo lontana da p0: '
                                    f'pos={np.round(pos, 2).tolist()}, '
                                    f'p0={np.round(self.expected_p0, 2).tolist()}, '
                                    f'dist={dist_from_p0:.2f}m'
                                )

                            if self._starting_far_pose_count > _MAX_FAR_STARTING_POSES:
                                abort = True

                    if abort:
                        self._terminate_episode(
                            'Fallimento starting: nessuna posa plausibile vicino alla p0.',
                            terminal_reward=0.0,
                        )

                    return

            # Prima posa valida: transizione atomica starting → active.
            activated = False

            with self._terminate_lock:
                if self.phase == 'starting':
                    self.phase = 'active'
                    self.episode_active = True
                    self.episode_done = False

                    self.current_ball_pos = pos
                    self.current_ball_vel = np.zeros(3, dtype=np.float64)
                    self._prev_ball_pos = pos
                    self._prev_ball_time = now

                    activated = True

            if activated:
                if self.expected_p0 is not None:
                    dist_from_p0 = np.linalg.norm(pos - self.expected_p0)
                    self.get_logger().info(
                        f'Prima pose valida nuovo episodio: '
                        f'pos={np.round(pos, 2).tolist()}, '
                        f'dist_da_p0={dist_from_p0:.2f}m'
                    )
                else:
                    self.get_logger().info(
                        f'Prima pose valida nuovo episodio: '
                        f'pos={np.round(pos, 2).tolist()}'
                    )

            return

        # ------------------------------------------------------------
        # 5. Fasi non attive: ignora.
        # ------------------------------------------------------------
        if self.phase != 'active':
            return

        # ------------------------------------------------------------
        # 6. Fase active: aggiorna posizione e velocità.
        # ------------------------------------------------------------
        if self._prev_ball_pos is not None and self._prev_ball_time is not None:
            dt = now - self._prev_ball_time

            if dt > 1e-6:
                vel = (pos - self._prev_ball_pos) / dt

                if np.all(np.isfinite(vel)):
                    self.current_ball_vel = vel

        self.current_ball_pos = pos
        self._prev_ball_pos = pos
        self._prev_ball_time = now

    # ================================================================
    # Joint state callback
    # ================================================================

    def _joint_state_callback(self, msg: JointState):
        for name, pos in zip(msg.name, msg.position):
            self._joint_positions[name] = float(pos)

        if not all(k in self._joint_positions for k in self._JOINT_ORDER):
            return

        q = [self._joint_positions[k] for k in self._JOINT_ORDER]

        pos_arm, R06 = forward_kinematics(q)

        # Offset dalla cinematica al centro/frontale racchetta.
        n = R06[:, 0]
        pos_arm = pos_arm + RACKET_LINK_RADIUS * n

        # Frame braccio → world: base a (1.60, 0, 0), rotazione Rz(pi).
        pos_world = np.array([
            1.60 - pos_arm[0],
            -pos_arm[1],
            pos_arm[2],
        ], dtype=np.float64)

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

            # Terra o torso.
            if 'ground' in pair or 'torso' in pair:
                if self.has_bounced or self.racket_hit:
                    self._terminate_episode(
                        'Punto avversario: pallina a terra dopo rimbalzo o colpo.',
                        terminal_reward=POINT_LOST_REWARD,
                    )
                else:
                    self._terminate_episode(
                        'Lancio sbagliato, pallina a terra.',
                        terminal_reward=0.0,
                    )
                return

            # Rimbalzo valido sul campo robot.
            if 'table_top_own_collision' in pair and not self.has_bounced:
                self.has_bounced = True
                self.get_logger().info('Primo rimbalzo valido nel campo robot.')
                return

            # Colpo racchetta o handle.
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

            # Contatto con corpo del braccio.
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

            # Punto nel campo avversario.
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

        self.terminal_reward = 0.0
        self._prev_dist = None

        self.expected_p0 = None
        self.expected_v0 = None

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._prev_ball_time = None

        self._starting_exploded_count = 0
        self._starting_far_pose_count = 0

    def _terminate_episode(self, reason: str, terminal_reward: float):
        """
        Terminazione robusta:
        - eseguita una sola volta;
        - ignora eventi vecchi arrivati durante resetting / idle / done.
        """
        with self._terminate_lock:
            if self.episode_done:
                return

            if self.phase not in ('starting', 'active'):
                return

            self.episode_done = True
            self.episode_active = False
            self.phase = 'done'
            self.terminal_reward = float(terminal_reward)

        self.get_logger().info(
            f'[EP END shot={self.shot_count} step={self._ep_step_count}] '
            f'{reason} | '
            f'bounced={self.has_bounced} hit={self.racket_hit} '
            f'reward={self.terminal_reward:+.2f}'
        )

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

    async def _step_sim_async(self, steps: int = 1):
        req = ControlWorld.Request()
        req.world_control.pause = True
        req.world_control.multi_step = int(steps)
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

    async def handle_step_sim(self, request, response):
        """
        Service sincrono per l'agente RL: avanza Gazebo di n_steps, poi
        aspetta che i callback di stato (contact + posa) siano elaborati
        prima di rispondere con reward e done.

        Garanzia di ordine:
          - contact e posa condividono _cb_group_state (MutuallyExclusive)
            → vengono eseguiti uno alla volta in ordine FIFO.
          - Gazebo pubblica contact durante la fisica e posa alla fine dello
            step, quindi il contact arriva prima nel buffer.
          - Aspettando che _prev_ball_time cambi (posa processata), tutti i
            contact dello stesso batch sono già stati elaborati.
        """
        n_steps = max(1, int(request.n_steps))
        self._ep_step_count += 1
        prev_ball_time = self._prev_ball_time

        await self._step_sim_async(n_steps)

        # Attendi che la posa del ball si aggiorni: significa che tutti i
        # contact dello stesso batch (processati prima, stesso gruppo FIFO)
        # sono già stati elaborati.
        for _ in range(500):
            time.sleep(0.001)
            if self._prev_ball_time != prev_ball_time or self.episode_done:
                break

        response.reward = self.get_reward()
        response.episode_done = bool(self.episode_done)
        response.success = True
        response.message = ''

        if self._ep_step_count % 5 == 0 or response.episode_done:
            ball_str = (np.round(self.current_ball_pos, 3).tolist()
                        if self.current_ball_pos is not None else 'N/A')
            vel_str = (np.round(self.current_ball_vel, 3).tolist()
                       if self.current_ball_vel is not None else 'N/A')
            racket_str = (np.round(self.current_racket_pos, 3).tolist()
                          if self.current_racket_pos is not None else 'N/A')
            self.get_logger().info(
                f'[S{self.shot_count} step da sim={self._ep_step_count:3d}] '
                f'ball da sim={ball_str} vel da sim={vel_str} '
                f'racket da sim={racket_str} '
                f'reward da sim={response.reward:+.4f} done={response.episode_done}'
            )

        return response

    def get_reward(self) -> float:
        # Reward terminale mantenuta fino al reset successivo.
        if self.episode_done:
            return float(self.terminal_reward)

        # Episodio non ancora attivo.
        if self.phase != 'active' or not self.episode_active:
            return 0.0

        ball_pos = self.current_ball_pos
        ball_vel = self.current_ball_vel
        racket_pos = self.current_racket_pos
        racket_vel = self.current_racket_vel

        if ball_pos is None:
            return 0.0

        if not np.all(np.isfinite(ball_pos)):
            self._terminate_episode(
                'ball_pos non finita in get_reward.',
                terminal_reward=0.0,
            )
            return 0.0

        if not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)

        reward = 0.0

        # Bonus colpo valido.
        if self.hit_bonus_pending:
            reward += RACKET_HIT_REWARD
            self.hit_bonus_pending = False

        # Terminazioni geometriche.
        is_oob, oob_reason = self._ball_out_of_bounds(ball_pos)
        if is_oob:
            terminal = POINT_LOST_REWARD if self.racket_hit else 0.0
            self._terminate_episode(
                f'Pallina fuori dai limiti ({oob_reason}).',
                terminal_reward=terminal,
            )
            return terminal

        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            return float(reward)

        if not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        if not self.racket_hit:
            # Rilevamento transizione pre → post rimbalzo.
            # Reset _prev_dist: il target cambia, evita un picco spazzatura nel potential.
            if self.has_bounced and not self._was_bounced:
                self._was_bounced = True
                self._prev_dist = None

            urgency = BOUNCE_URGENCY if self.has_bounced else 1.0

            # Target: posizione futura della palla con correzione gravità.
            # Post-rimbalzo: orizzonte più lungo per anticipare il punto di impatto.
            dt = BALL_PREDICT_DT_POST if self.has_bounced else BALL_PREDICT_DT
            target = np.array([
                ball_pos[0] + ball_vel[0] * dt,
                ball_pos[1] + ball_vel[1] * dt,
                ball_pos[2] + ball_vel[2] * dt - 0.5 * 9.81 * dt * dt,
            ])

            dist = np.linalg.norm(racket_pos - target)

            if np.isfinite(dist):
                # Potential-based: reward positiva se ci avviciniamo al target.
                if self._prev_dist is not None and np.isfinite(self._prev_dist):
                    reward += urgency * DIST_SHAPING_SCALE * (self._prev_dist - dist)
                self._prev_dist = dist

            # Componente di velocità del racket verso il target futuro.
            direction = target - racket_pos
            d_norm = np.linalg.norm(direction)
            if np.isfinite(d_norm) and d_norm > 1e-6:
                approach = np.dot(racket_vel, direction / d_norm)
                if np.isfinite(approach):
                    reward += urgency * APPROACH_REWARD_SCALE * np.clip(
                        approach, -1.0, 1.0,
                    )

        else:
            # Post-colpo: guida la palla verso il campo avversario.
            vx_toward = -ball_vel[0]
            if np.isfinite(vx_toward):
                reward += POST_HIT_VX_SCALE * np.clip(vx_toward / 5.0, 0.0, 1.0)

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