import random
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Float64, Bool

from scipy.spatial.transform import Rotation as R

from ros_gz_interfaces.msg import Contacts, Entity, EntityWrench
from ros_gz_interfaces.srv import SetEntityPose, ControlWorld

from pp_proj.launch.config import *


class SimulationManager(Node):
    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'
        self.shot_count = 0

        # ============================================================
        # Stato episodio
        # ============================================================

        self.phase = 'idle'
        # idle | resetting | launching | active | done

        self.episode_active = False
        self.episode_done = False

        self.has_bounced = False
        self.racket_hit = False
        self.ball_touched_floor = False

        self.bounce_bonus_pending = False
        self.hit_bonus_pending = False
        self.fault_penalty_pending = False
        self.success_bonus_pending = False

        # ============================================================
        # Stato racchetta
        # ============================================================

        self.current_racket_pos = None
        self.current_racket_rpy = None
        self.current_racket_vel = np.zeros(3, dtype=np.float64)

        self.last_racket_pos = None
        self.last_racket_time = None

        # ============================================================
        # Stato pallina
        # ============================================================

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)

        self.last_ball_pos = None
        self.last_ball_time = None

        self.position = [0.0, 0.0, TABLETOP_HEIGHT + BALL_RADIUS + 0.2]
        self.velocity = [0.0, 0.0, 0.0]

        self.pending_ball_position = None

        # Finestra di guardia dopo il lancio:
        # serve a ignorare pose vecchie/sporche provenienti dal bridge Gazebo.
        self.active_guard_until = 0.0
        self.first_valid_active_pose_seen = False

        self.max_valid_ball_speed = 80.0

        # Impulso più lungo di 1 ms per ridurre picchi numerici.
        self.launch_impulse_duration = 0.001

        # ============================================================
        # Service clients Gazebo
        # ============================================================

        self.set_ball_pose_client = self.create_client(
            SetEntityPose,
            f'/world/{self.world_name}/set_pose',
        )

        self.reset_world_client = self.create_client(
            ControlWorld,
            f'/world/{self.world_name}/control',
        )

        self.ball_entity = Entity()
        self.ball_entity.name = 'ping_pong_ball'
        self.ball_entity.type = Entity.MODEL

        self.ball_link_entity = Entity()
        self.ball_link_entity.name = 'ping_pong_ball::ball_link'
        self.ball_link_entity.type = Entity.LINK

        # ============================================================
        # Service server verso RosInterface
        # ============================================================

        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self.handle_reset_episode,
        )

        self.start_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/start_episode',
            self.handle_start_episode,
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
        )

        # ============================================================
        # Subscribers da Gazebo
        # ============================================================

        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self.handle_ball_contacts,
            10,
        )

        pose_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        self.ball_pose_sub_model = self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self.handle_ball_pose,
            pose_qos,
        )

        self.racket_sub = self.create_subscription(
            PoseStamped,
            '/model/manipulator_model/link/racket_link/pose',
            self._racket_pose_callback,
            pose_qos,
        )

        # ============================================================
        # Publisher verso Gazebo
        # ============================================================

        self.wrench_pub = self.create_publisher(
            EntityWrench,
            f'/world/{self.world_name}/wrench',
            10,
        )

        # ============================================================
        # Timers
        # ============================================================

        self.impulse_timer = None
        self.launch_delay_timer = None
        self.world_reset_delay_timer = None

        self.velocity_check_timer = None
        self.velocity_check_timeout_timer = None

        self.impulse_start_time = None
        self.impulse_target_dt = None
        self.impulse_force_cmd = None

        self.velocity_check_active = False
        self.velocity_check_samples = []
        self.velocity_check_min_dt = 0.02
        self.velocity_check_rx_start_total = 0

        self.pose_rx_total = 0

        self.get_logger().info('SimulationManager inizializzato.')

    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset_episode(self, request, response):
        """
        Reset logico dell'episodio.

        Non lancia una nuova pallina.
        Serve a pulire flag, reward, timers e forza residua.
        """
        self._cancel_timers()
        self._publish_zero_wrench()
        self._reset_episode_flags()

        self._publish_done(False)
        self._publish_ready(False)

        self.get_logger().info('Reset episodio logico completato.')

        response.success = True
        response.message = 'Reset episodio logico completato'
        return response

    def handle_start_episode(self, request, response):
        """
        Avvia un nuovo episodio.

        Sequenza:
        1. spegne eventuale wrench residua;
        2. resetta lo stato logico;
        3. richiede reset model_only a Gazebo;
        4. dopo un breve delay, posiziona la pallina;
        5. applica l'impulso;
        6. pubblica episode_ready=True.
        """
        self._cancel_timers()
        self._publish_zero_wrench()
        self._reset_episode_flags()

        self.phase = 'resetting'
        self.episode_active = True
        self.episode_done = False

        self._publish_done(False)
        self._publish_ready(False)

        future = self._request_world_model_reset()

        if future is not False:
            future.add_done_callback(self._on_world_reset_before_launch)
        else:
            self.get_logger().warning(
                'Reset fisico non disponibile. Procedo comunque con set_pose.'
            )
            self._schedule_after_world_reset_delay(delay=0.20)

        response.success = True
        response.message = 'Start episodio richiesto'
        return response

    # ============================================================
    # Reset fisico + set pose
    # ============================================================

    def _on_world_reset_before_launch(self, future):
        try:
            result = future.result()

            if result is not None and hasattr(result, 'success'):
                if not result.success:
                    self.get_logger().warning(
                        'ControlWorld ha risposto success=False. Procedo comunque.'
                    )

        except Exception as exc:
            self.get_logger().error(
                f'Errore reset fisico world: {exc}. Procedo comunque con set_pose.'
            )

        self._clear_ball_state()
        self._schedule_after_world_reset_delay(delay=0.20)

    def _schedule_after_world_reset_delay(self, delay: float):
        if self.world_reset_delay_timer is not None:
            self.world_reset_delay_timer.cancel()

        self.world_reset_delay_timer = self.create_timer(
            delay,
            self._after_world_reset_delay,
        )

    def _after_world_reset_delay(self):
        if self.world_reset_delay_timer is not None:
            self.world_reset_delay_timer.cancel()
            self.world_reset_delay_timer = None

        self._prepare_and_set_ball_pose()

    def _prepare_and_set_ball_pose(self):
        """
        Genera una traiettoria valida e posiziona la pallina.

        Non aspetta una conferma dal topic /model/ping_pong_ball/pose,
        perché quel topic può contenere messaggi vecchi dopo reset rapidi.
        La risposta del service SetEntityPose è usata come sincronizzazione.
        """
        self._launch_random_ball()

        start_pos = np.array(
            [
                float(self.position[0]),
                float(self.position[1]),
                float(max(self.position[2], TABLETOP_HEIGHT + BALL_RADIUS)),
            ],
            dtype=np.float64,
        )

        self.pending_ball_position = start_pos.copy()

        self._clear_ball_state()

        # Stato interno già coerente con la posa richiesta.
        self.current_ball_pos = start_pos.copy()
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self.last_ball_pos = start_pos.copy()
        self.last_ball_time = self._now_s()

        req = SetEntityPose.Request()
        req.entity = self.ball_entity

        req.pose.position.x = float(start_pos[0])
        req.pose.position.y = float(start_pos[1])
        req.pose.position.z = float(start_pos[2])

        req.pose.orientation.x = 0.0
        req.pose.orientation.y = 0.0
        req.pose.orientation.z = 0.0
        req.pose.orientation.w = 1.0

        if not self.set_ball_pose_client.wait_for_service(timeout_sec=2.0):
            self._terminate_episode(
                'SetEntityPose non disponibile.',
                penalty=True,
            )
            self._publish_ready(True)
            return

        self.phase = 'launching'

        future = self.set_ball_pose_client.call_async(req)
        future.add_done_callback(self._on_ball_pose_set)

    def _on_ball_pose_set(self, future):
        try:
            result = future.result()

            if result is not None and hasattr(result, 'success'):
                if not result.success:
                    self._terminate_episode(
                        'SetEntityPose ha risposto success=False.',
                        penalty=True,
                    )
                    self._publish_ready(True)
                    return

        except Exception as exc:
            self._terminate_episode(
                f'Errore nel set della posa della pallina: {exc}',
                penalty=True,
            )
            self._publish_ready(True)
            return

        if self.pending_ball_position is not None:
            self.current_ball_pos = self.pending_ball_position.copy()
            self.current_ball_vel = np.zeros(3, dtype=np.float64)
            self.last_ball_pos = self.pending_ball_position.copy()
            self.last_ball_time = self._now_s()

        if self.launch_delay_timer is not None:
            self.launch_delay_timer.cancel()

        # Lascia tempo a Gazebo di applicare la posa prima della forza.
        self.launch_delay_timer = self.create_timer(
            0.20,
            self._delayed_apply_initial_impulse,
        )

    def _delayed_apply_initial_impulse(self):
        if self.launch_delay_timer is not None:
            self.launch_delay_timer.cancel()
            self.launch_delay_timer = None

        self._apply_initial_impulse()

    # ============================================================
    # Subscribers
    # ============================================================

    def _racket_pose_callback(self, msg: PoseStamped):
        t = self._time_from_msg(msg)

        pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if self.last_racket_pos is not None and self.last_racket_time is not None:
            dt = t - self.last_racket_time

            if 1e-6 < dt < 0.5:
                v = (pos - self.last_racket_pos) / dt

                if np.all(np.isfinite(v)) and np.linalg.norm(v) < 50.0:
                    self.current_racket_vel = v
                else:
                    self.current_racket_vel = np.zeros(3, dtype=np.float64)
            else:
                self.current_racket_vel = np.zeros(3, dtype=np.float64)
        else:
            self.current_racket_vel = np.zeros(3, dtype=np.float64)

        self.current_racket_pos = pos.copy()
        self.last_racket_pos = pos.copy()
        self.last_racket_time = t

        quat = [
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ]

        try:
            self.current_racket_rpy = R.from_quat(quat).as_euler(
                'xyz',
                degrees=False,
            )
        except ValueError:
            self.current_racket_rpy = np.zeros(3, dtype=np.float64)

    def handle_ball_pose(self, msg: PoseStamped):
        self.pose_rx_total += 1
        t = self._time_from_msg(msg)

        p = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(p)):
            if self.phase == 'active':
                self._terminate_episode(
                    f'Pose pallina non valida: {p}.',
                    penalty=True,
                )
            return

        # Durante idle/reset/done ignora completamente pose vecchie.
        if self.phase in ('idle', 'resetting', 'done'):
            return

        # Durante launching non uso ancora le pose dal bridge.
        if self.phase == 'launching':
            return

        if self.phase != 'active':
            return

        out_of_bounds = self._ball_out_of_bounds(p)

        # Subito dopo il lancio possono arrivare pose vecchie/sporche.
        if out_of_bounds and self._now_s() < self.active_guard_until:
            return

        # Finché non vedo almeno una posa valida dell'episodio attivo,
        # non termino su una posa fuori scala.
        if out_of_bounds and not self.first_valid_active_pose_seen:
            return

        if out_of_bounds:
            self.current_ball_pos = p.copy()
            self.current_ball_vel = np.zeros(3, dtype=np.float64)

            self._terminate_episode(
                f'Pallina fuori dai limiti di sicurezza: '
                f'x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f}.',
                penalty=True,
            )
            return

        self.first_valid_active_pose_seen = True

        if self.last_ball_pos is not None and self.last_ball_time is not None:
            dt = t - self.last_ball_time

            if 1e-6 < dt < 0.5:
                v = (p - self.last_ball_pos) / dt

                if np.all(np.isfinite(v)) and np.linalg.norm(v) < self.max_valid_ball_speed:
                    self.current_ball_vel = v

        self.current_ball_pos = p.copy()
        self.last_ball_pos = p.copy()
        self.last_ball_time = t

        if self.pose_rx_total % 100 == 0:
            self.get_logger().info(
                f'Pose palla ricevuta: '
                f'x={p[0]:.3f}, y={p[1]:.3f}, z={p[2]:.3f}, '
                f'v=({self.current_ball_vel[0]:.3f}, '
                f'{self.current_ball_vel[1]:.3f}, '
                f'{self.current_ball_vel[2]:.3f}), '
                f'pose_rx_total={self.pose_rx_total}'
            )

        if self.velocity_check_active:
            self._collect_velocity_check_sample(t, p)

    def handle_ball_contacts(self, msg: Contacts):
        if self.phase != 'active':
            return

        if self.episode_done:
            return

        for contact in msg.contacts:
            collision_1 = contact.collision1.name
            collision_2 = contact.collision2.name

            pair = collision_1 + ' ' + collision_2

            self.get_logger().info(f'Contatto: {pair}')

            table_own_contact = 'table_top_own_collision' in pair
            table_opponent_contact = 'table_top_opponent_collision' in pair

            racket_contact = (
                'racket_collision' in pair
                or 'handle_collision' in pair
            )

            robot_body_contact = (
                'lower_arm_collision' in pair
                or 'upper_arm_collision' in pair
                or 'elbow_collision' in pair
            )

            net_contact = 'net_collision' in pair

            floor_contact = (
                'floor' in pair
                or 'ground' in pair
            )

            if floor_contact:
                self.ball_touched_floor = True
                self._terminate_episode(
                    'Palla a terra: episodio terminato.',
                    penalty=True,
                )
                return

            if table_own_contact and not self.has_bounced:
                self.has_bounced = True
                self.bounce_bonus_pending = True
                self.get_logger().info(
                    'Primo rimbalzo valido nel campo del robot.'
                )
                return

            if racket_contact and not self.has_bounced:
                self._terminate_episode(
                    'Fallo: colpo prima del primo rimbalzo.',
                    penalty=True,
                )
                return

            if racket_contact and self.has_bounced and not self.racket_hit:
                self.racket_hit = True
                self.hit_bonus_pending = True
                self.get_logger().info(
                    'Colpo valido dopo il primo rimbalzo.'
                )
                return

            if robot_body_contact:
                self._terminate_episode(
                    'Fallo: palla sul corpo del robot.',
                    penalty=True,
                )
                return

            if table_opponent_contact and self.racket_hit:
                self.success_bonus_pending = True
                self._terminate_episode(
                    'Punto valido: palla nel campo avversario.',
                    penalty=False,
                )
                return

            if net_contact:
                self.get_logger().info('Contatto con la rete.')

    # ============================================================
    # Lancio pallina
    # ============================================================

    def _launch_random_ball(self):
        valid_trajectory = False

        margin_x = 0.15
        margin_y = 0.15

        x0_min = TABLETOP_OPPONENT_RANGE_X[0] + margin_x
        x0_max = TABLETOP_OPPONENT_RANGE_X[1] - margin_x

        target_x_min = TABLETOP_OWN_RANGE_X[0] + margin_x
        target_x_max = TABLETOP_OWN_RANGE_X[1] - margin_x

        y_min = TABLETOP_RANGE_Y[0] + margin_y
        y_max = TABLETOP_RANGE_Y[1] - margin_y

        min_start_z = TABLETOP_HEIGHT + BALL_RADIUS + 0.20
        max_start_z = TABLETOP_HEIGHT + BALL_RADIUS + 0.50

        min_net_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS + 0.03
        max_net_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS + 0.30

        max_apex_z = TABLETOP_HEIGHT + 0.90

        min_vx = 2.0
        max_vx = 5.5

        min_flight_time = 0.38
        max_flight_time = 0.58

        max_attempts = 200
        attempts = 0

        while not valid_trajectory and attempts < max_attempts:
            attempts += 1

            x0 = random.uniform(x0_min, x0_max)
            y0 = random.uniform(y_min, y_max)
            z0 = random.uniform(min_start_z, max_start_z)

            target_x = random.uniform(target_x_min, target_x_max)
            target_y = random.uniform(y_min, y_max)
            target_z = TABLETOP_HEIGHT + BALL_RADIUS

            flight_time = random.uniform(min_flight_time, max_flight_time)

            vx = (target_x - x0) / flight_time
            vy = (target_y - y0) / flight_time
            vz = (target_z - z0 + 0.5 * G * flight_time**2) / flight_time

            if vx <= 0.0:
                continue

            if not (min_vx <= vx <= max_vx):
                continue

            t_net = (0.0 - x0) / vx

            if t_net <= 0.0 or t_net >= flight_time:
                continue

            z_net = z0 + vz * t_net - 0.5 * G * t_net**2

            if vz > 0.0:
                t_apex = vz / G
                z_apex = z0 + vz * t_apex - 0.5 * G * t_apex**2
            else:
                z_apex = z0

            net_ok = min_net_z <= z_net <= max_net_z
            apex_ok = z_apex <= max_apex_z

            if net_ok and apex_ok:
                valid_trajectory = True

        if not valid_trajectory:
            self.get_logger().warning(
                'Nessuna traiettoria random valida trovata. Uso fallback deterministico.'
            )

            x0 = -1.00
            y0 = 0.00
            z0 = 1.05

            target_x = 0.65
            target_y = 0.00
            target_z = TABLETOP_HEIGHT + BALL_RADIUS

            flight_time = 0.45

            vx = (target_x - x0) / flight_time
            vy = (target_y - y0) / flight_time
            vz = (target_z - z0 + 0.5 * G * flight_time**2) / flight_time

            t_net = (0.0 - x0) / vx
            z_net = z0 + vz * t_net - 0.5 * G * t_net**2

            if vz > 0.0:
                t_apex = vz / G
                z_apex = z0 + vz * t_apex - 0.5 * G * t_apex**2
            else:
                z_apex = z0

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]

        self.shot_count += 1

        self.get_logger().info(
            f'\n--- SHOT {self.shot_count} ---'
            f'\nPosizione Iniziale: ({x0:.3f}, {y0:.3f}, {z0:.3f})'
            f'\nTarget primo rimbalzo: ({target_x:.3f}, {target_y:.3f}, {target_z:.3f})'
            f'\nVelocita desiderata: ({vx:.3f}, {vy:.3f}, {vz:.3f})'
            f'\nTempo di volo: {flight_time:.3f}s'
            f'\nAltezza alla rete: {z_net:.3f} m'
            f'\nAltezza massima: {z_apex:.3f} m'
        )

    def _apply_initial_impulse(self):
        """
        Applica una forza breve ma non impulsiva su un solo step.
        Durata maggiore di 1 ms per evitare picchi numerici in Gazebo.
        """
        if self.phase != 'launching':
            return

        mass = BALL_MASS
        impulse_duration = self.launch_impulse_duration

        v_target = np.array(self.velocity, dtype=np.float64)

        v_est = np.array(self.current_ball_vel, dtype=np.float64)

        if np.all(np.isfinite(v_est)) and np.linalg.norm(v_est) < 2.5:
            v_current = v_est
        else:
            v_current = np.zeros(3, dtype=np.float64)

        delta_v = v_target - v_current

        wrench_msg = EntityWrench()
        wrench_msg.entity = self.ball_link_entity

        wrench_msg.wrench.force.x = float(mass * delta_v[0] / impulse_duration)
        wrench_msg.wrench.force.y = float(mass * delta_v[1] / impulse_duration)
        wrench_msg.wrench.force.z = float(mass * delta_v[2] / impulse_duration)

        self.get_logger().info(
            f'Impulso iniziale: '
            f'v_current=({v_current[0]:.3f}, {v_current[1]:.3f}, {v_current[2]:.3f}) m/s, '
            f'v_target=({v_target[0]:.3f}, {v_target[1]:.3f}, {v_target[2]:.3f}) m/s, '
            f'delta_v=({delta_v[0]:.3f}, {delta_v[1]:.3f}, {delta_v[2]:.3f}) m/s, '
            f'durata={impulse_duration:.4f}s, '
            f'F=({wrench_msg.wrench.force.x:.3f}, '
            f'{wrench_msg.wrench.force.y:.3f}, '
            f'{wrench_msg.wrench.force.z:.3f}) N'
        )

        self.wrench_pub.publish(wrench_msg)

        self.impulse_force_cmd = (
            wrench_msg.wrench.force.x,
            wrench_msg.wrench.force.y,
            wrench_msg.wrench.force.z,
        )

        self.impulse_start_time = self._now_s()
        self.impulse_target_dt = impulse_duration

        if self.impulse_timer is not None:
            self.impulse_timer.cancel()

        self.impulse_timer = self.create_timer(
            impulse_duration,
            self._stop_wrench,
        )

    def _stop_wrench(self):
        now_s = self._now_s()

        if (
            self.impulse_force_cmd is not None
            and self.impulse_start_time is not None
            and self.impulse_target_dt is not None
        ):
            actual_dt = max(0.0, now_s - self.impulse_start_time)
            fx, fy, fz = self.impulse_force_cmd

            self.get_logger().info(
                f'Verifica impulso: dt_target={self.impulse_target_dt:.4f}s, '
                f'dt_reale={actual_dt:.4f}s, '
                f'J_target=({fx * self.impulse_target_dt:.4f}, '
                f'{fy * self.impulse_target_dt:.4f}, '
                f'{fz * self.impulse_target_dt:.4f}) N*s, '
                f'J_cmd_reale=({fx * actual_dt:.4f}, '
                f'{fy * actual_dt:.4f}, '
                f'{fz * actual_dt:.4f}) N*s'
            )

        self._publish_zero_wrench()

        self.impulse_start_time = None
        self.impulse_target_dt = None
        self.impulse_force_cmd = None

        if self.impulse_timer is not None:
            self.impulse_timer.cancel()
            self.impulse_timer = None

        self.phase = 'active'
        self.episode_active = True
        self.episode_done = False

        now_s = self._now_s()

        if self.pending_ball_position is not None:
            self.current_ball_pos = self.pending_ball_position.copy()
            self.current_ball_vel = np.array(self.velocity, dtype=np.float64)
            self.last_ball_pos = self.pending_ball_position.copy()
            self.last_ball_time = now_s
        else:
            self.current_ball_vel = np.array(self.velocity, dtype=np.float64)
            self.last_ball_time = now_s

        self.active_guard_until = now_s + 0.75
        self.first_valid_active_pose_seen = False

        self.velocity_check_active = False
        self.velocity_check_samples = []

        if self.velocity_check_timer is not None:
            self.velocity_check_timer.cancel()

        self.velocity_check_timer = self.create_timer(
            0.01,
            self._start_velocity_check,
        )

        self._publish_done(False)
        self._publish_ready(True)

    # ============================================================
    # Diagnostica velocità
    # ============================================================

    def _start_velocity_check(self):
        if self.velocity_check_timer is not None:
            self.velocity_check_timer.cancel()
            self.velocity_check_timer = None

        if self.phase != 'active':
            return

        self.velocity_check_active = True
        self.velocity_check_samples = []
        self.velocity_check_rx_start_total = self.pose_rx_total

        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()

        self.velocity_check_timeout_timer = self.create_timer(
            1.0,
            self._velocity_check_timeout,
        )

        self.get_logger().info('Diagnostica velocita post-impulso attivata.')

    def _collect_velocity_check_sample(self, t, p):
        if self._ball_out_of_bounds(p):
            return

        self.velocity_check_samples.append((t, p.copy()))

        if len(self.velocity_check_samples) < 5:
            return

        t_first, p_first = self.velocity_check_samples[0]
        t_last, p_last = self.velocity_check_samples[-1]

        dt_obs = t_last - t_first

        if dt_obs < self.velocity_check_min_dt:
            return

        if dt_obs > 0.5:
            self.velocity_check_active = False
            self.velocity_check_samples = []
            return

        v_obs = (p_last - p_first) / dt_obs

        if not np.all(np.isfinite(v_obs)):
            self.velocity_check_active = False
            self.velocity_check_samples = []
            return

        if np.linalg.norm(v_obs) > self.max_valid_ball_speed:
            self.velocity_check_active = False
            self.velocity_check_samples = []
            return

        v_tgt = np.array(self.velocity, dtype=np.float64)
        err = v_obs - v_tgt

        self.get_logger().info(
            f'Verifica velocita iniziale: dt_obs={dt_obs:.4f}s, '
            f'v_target=({v_tgt[0]:.3f}, {v_tgt[1]:.3f}, {v_tgt[2]:.3f}) m/s, '
            f'v_obs=({v_obs[0]:.3f}, {v_obs[1]:.3f}, {v_obs[2]:.3f}) m/s, '
            f'err=({err[0]:+.3f}, {err[1]:+.3f}, {err[2]:+.3f}) m/s'
        )

        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None

        self.velocity_check_active = False
        self.velocity_check_samples = []

    def _velocity_check_timeout(self):
        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None

        if not self.velocity_check_active:
            return

        pose_rx_window = self.pose_rx_total - self.velocity_check_rx_start_total

        self.get_logger().warning(
            f'Verifica velocita iniziale non disponibile: '
            f'pose_rx={pose_rx_window}, '
            f'campioni_utili={len(self.velocity_check_samples)}.'
        )

        self.velocity_check_active = False
        self.velocity_check_samples = []

    # ============================================================
    # Reward
    # ============================================================

    def _reward_cb(self):
        reward_msg = Float64()
        reward_msg.data = self.get_reward()
        self.reward_pub.publish(reward_msg)

        done_msg = Bool()
        done_msg.data = bool(self.episode_done)
        self.episode_done_pub.publish(done_msg)

    def get_reward(self) -> float:
        reward = 0.0

        if not self.episode_active:
            return 0.0

        ball_pos = self.current_ball_pos
        ball_vel = self.current_ball_vel
        racket_pos = self.current_racket_pos
        racket_vel = self.current_racket_vel

        if ball_pos is None:
            return 0.0

        if not np.all(np.isfinite(ball_pos)):
            self._terminate_episode(
                'Reward: ball_pos non finita.',
                penalty=True,
            )
            return -10.0

        if ball_vel is None or not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)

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

        if self.first_valid_active_pose_seen and self._ball_out_of_bounds(ball_pos):
            self._terminate_episode(
                'Reward: pallina fuori dai limiti.',
                penalty=True,
            )
            reward -= 10.0
            return float(reward)

        if ball_pos[2] < TABLETOP_HEIGHT - 0.05:
            self._terminate_episode(
                'Reward: pallina caduta sotto il tavolo.',
                penalty=True,
            )
            reward -= 10.0
            return float(reward)

        if racket_pos is None:
            return float(reward)

        if not np.all(np.isfinite(racket_pos)):
            return float(reward)

        if racket_vel is None or not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        if not self.racket_hit:
            dist_racket_ball = np.linalg.norm(racket_pos - ball_pos)

            if np.isfinite(dist_racket_ball):
                reward += 2.0 * np.exp(-dist_racket_ball / 0.35)

            direction_to_ball = ball_pos - racket_pos
            direction_norm = np.linalg.norm(direction_to_ball)

            if np.isfinite(direction_norm) and direction_norm > 1e-6:
                direction_to_ball = direction_to_ball / direction_norm
                approach_speed = np.dot(racket_vel, direction_to_ball)

                if np.isfinite(approach_speed):
                    reward += 0.5 * np.clip(approach_speed, -1.0, 1.0)

        else:
            vx_toward_opponent = -ball_vel[0]

            if np.isfinite(vx_toward_opponent):
                reward += 5.0 * np.clip(vx_toward_opponent / 5.0, 0.0, 1.0)

            min_safe_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS

            if ball_pos[2] > min_safe_z:
                reward += 1.0

        return float(reward)

    # ============================================================
    # Utility
    # ============================================================

    def _request_world_model_reset(self):
        if not self.reset_world_client.wait_for_service(timeout_sec=2.0):
            self.get_logger().warning(
                'ControlWorld non disponibile: reset fisico saltato.'
            )
            return False

        req = ControlWorld.Request()

        req.world_control.pause = False
        req.world_control.reset.model_only = True

        future = self.reset_world_client.call_async(req)
        return future

    def _reset_episode_flags(self):
        self.phase = 'idle'

        self.episode_active = False
        self.episode_done = False

        self.has_bounced = False
        self.racket_hit = False
        self.ball_touched_floor = False

        self.bounce_bonus_pending = False
        self.hit_bonus_pending = False
        self.fault_penalty_pending = False
        self.success_bonus_pending = False

        self.velocity_check_active = False
        self.velocity_check_samples = []

        self.pending_ball_position = None

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)

        self.last_ball_pos = None
        self.last_ball_time = None

        self.active_guard_until = 0.0
        self.first_valid_active_pose_seen = False

        self.impulse_start_time = None
        self.impulse_target_dt = None
        self.impulse_force_cmd = None

        self.velocity_check_rx_start_total = self.pose_rx_total

    def _clear_ball_state(self):
        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self.last_ball_pos = None
        self.last_ball_time = None

        self.velocity_check_active = False
        self.velocity_check_samples = []

    def _cancel_timers(self):
        timer_names = [
            'impulse_timer',
            'launch_delay_timer',
            'world_reset_delay_timer',
            'velocity_check_timer',
            'velocity_check_timeout_timer',
        ]

        for name in timer_names:
            timer = getattr(self, name, None)

            if timer is not None:
                timer.cancel()
                setattr(self, name, None)

    def _publish_zero_wrench(self):
        zero_wrench = EntityWrench()
        zero_wrench.entity = self.ball_link_entity

        # Pubblico più volte per essere robusto rispetto al bridge.
        for _ in range(3):
            self.wrench_pub.publish(zero_wrench)

    def _publish_done(self, value: bool):
        msg = Bool()
        msg.data = bool(value)
        self.episode_done_pub.publish(msg)

    def _publish_ready(self, value: bool):
        msg = Bool()
        msg.data = bool(value)
        self.episode_ready_pub.publish(msg)

    def _terminate_episode(self, reason: str, penalty: bool = True):
        if penalty:
            self.fault_penalty_pending = True

        self.episode_done = True
        self.phase = 'done'

        self._publish_zero_wrench()
        self._publish_done(True)

        self.get_logger().warning(reason)

    def _ball_out_of_bounds(self, p: np.ndarray) -> bool:
        return (
            abs(p[0]) > 5.0
            or abs(p[1]) > 3.0
            or p[2] < -0.20
            or p[2] > 3.0
        )

    def _time_from_msg(self, msg: PoseStamped):
        """
        Usa il tempo locale del nodo invece del timestamp del PoseStamped.

        I timestamp provenienti dal bridge Gazebo possono essere discontinui
        dopo reset fisici rapidi del world.
        """
        return self._now_s()

    def _now_s(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9


def main(args=None):
    rclpy.init(args=args)

    node = SimulationManager()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()