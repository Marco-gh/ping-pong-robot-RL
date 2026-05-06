import random
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_srvs.srv import Trigger
from geometry_msgs.msg import PoseStamped

from ros_gz_interfaces.msg import Contacts, Entity, EntityWrench
from ros_gz_interfaces.srv import SetEntityPose, ControlWorld

from pp_proj.launch.config import BALL_MASS, BALL_RADIUS, G, MAX_FLIGHT_TIME, MAX_RACKET_Z, MIN_FLIGHT_TIME, NET_HEIGHT, TABLETOP_HEIGHT, TABLETOP_OPPONENT_RANGE_X, TABLETOP_OWN_RANGE_X, TABLETOP_RANGE_Y


class SimulationManager(Node):
    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'

        self.shot_count = 0

        # ============================================================
        # Service clients exposed by Gazebo
        # ============================================================

        self.set_ball_pose_client = self.create_client(
            SetEntityPose,
            f'/world/{self.world_name}/set_pose'
        )

        self.ball_entity = Entity()
        self.ball_entity.name = 'ping_pong_ball'
        self.ball_entity.type = Entity.MODEL     

        self.reset_world_client = self.create_client(
            ControlWorld,
            f'/world/{self.world_name}/control'
        )

        # ============================================================
        # Service servers exposed to ROS interface
        # ============================================================

        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self.handle_reset_episode
        )

        self.start_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/start_episode',
            self.handle_start_episode
        )

        # ============================================================
        # Topics from Gazebo subscribed
        # ============================================================

        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self.handle_ball_contacts,
            10
        )

        pose_qos = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
        )

        self.ball_pose_sub_model = self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self.handle_ball_pose,
            pose_qos
        )

        self.first_touch = False

        # ============================================================
        # Topics to Gazebo published
        # ============================================================

        self.wrench_pub = self.create_publisher(
            EntityWrench,
            f'/world/{self.world_name}/wrench',
            10
        )

        self.ball_link_entity = Entity()
        self.ball_link_entity.name = 'ping_pong_ball::ball_link'
        self.ball_link_entity.type = Entity.LINK 

        self.impulse_timer = None
        self.impulse_start_time = None
        self.impulse_target_dt = None
        self.impulse_force_cmd = None
        self.velocity_check_active = False
        self.velocity_check_t0 = None
        self.velocity_check_samples = []
        self.velocity_check_min_dt = 0.02
        self.velocity_check_timeout_timer = None
        self.pose_rx_total = 0
        self.velocity_check_rx_start_total = 0

        self.current_ball_pos = None
        self.current_ball_vel = np.zeros(3, dtype=np.float64)
        self.last_ball_time = None
        self.last_ball_pos = None
        self.launch_delay_timer = None
        self.velocity_check_timer = None


    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset_episode(self, request, response):
        # Ferma timer attivi
        if self.impulse_timer is not None:
            self.impulse_timer.cancel()
            self.impulse_timer = None

        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None

        if hasattr(self, 'velocity_check_timer') and self.velocity_check_timer is not None:
            self.velocity_check_timer.cancel()
            self.velocity_check_timer = None

        if hasattr(self, 'launch_delay_timer') and self.launch_delay_timer is not None:
            self.launch_delay_timer.cancel()
            self.launch_delay_timer = None

        # Ferma eventuali wrench residue
        zero_wrench = EntityWrench()
        zero_wrench.entity = self.ball_link_entity
        self.wrench_pub.publish(zero_wrench)

        self.velocity_check_active = False
        self.velocity_check_samples = []
        self.first_touch = False

        self.get_logger().info('Reset episodio logico completato, senza reset world.')
        response.success = True
        response.message = "Reset episodio logico completato"
        return response

    def handle_start_episode(self, request, response):
        """
            Service: /simulation_manager/start_episode
        """
        self._launch_random_ball()

        ball_pose_request = SetEntityPose.Request()
        ball_pose_request.entity = self.ball_entity
        ball_pose_request.pose.position.x = float(self.position[0])
        ball_pose_request.pose.position.y = float(self.position[1])
        ball_pose_request.pose.position.z = float(max(self.position[2], BALL_RADIUS))
        ball_pose_request.pose.orientation.x = 0.0
        ball_pose_request.pose.orientation.y = 0.0
        ball_pose_request.pose.orientation.z = 0.0
        ball_pose_request.pose.orientation.w = 1.0

        future = self.set_ball_pose_client.call_async(ball_pose_request)
        future.add_done_callback(self._on_ball_pose_set)

        response.success = True
        response.message = "Palla lanciata"
        return response


    def _on_ball_pose_set(self, future):
        try:
            future.result()
        except Exception as exc:
            self.get_logger().error(f'Errore nel set della posa della pallina: {exc}')
            return

        # Aspetta un attimo: lascia a Gazebo il tempo di aggiornare la posa
        if self.launch_delay_timer is not None:
            self.launch_delay_timer.cancel()

        self.launch_delay_timer = self.create_timer(
            0.05,
            self._delayed_apply_initial_impulse
        )

    def _delayed_apply_initial_impulse(self):
        if self.launch_delay_timer is not None:
            self.launch_delay_timer.cancel()
            self.launch_delay_timer = None

        self._apply_initial_impulse()

    def _on_world_resumed(self, future):
        try:
            future.result()
        except Exception as exc:
            self.get_logger().error(f'Errore nel riavvio del world Gazebo: {exc}')
            return

        self._apply_initial_impulse()


    def handle_ball_contacts(self, msg: Contacts):
        for contact in msg.contacts:
            collision_1 = contact.collision1.name
            collision_2 = contact.collision2.name

            pair = collision_1 + ' ' + collision_2

            self.get_logger().info(f'Contatto: {pair}')

            if not self.first_touch:
                # Primo tocco valido
                if 'table_top_own_collision' in pair:
                    self.get_logger().info('Primo rimbalzo.')
                    self.first_touch = True
                # Fallo
                elif 'racket_collision' in pair or 'handle_collision' in pair or 'lower_arm_collision' in pair or 'upper_arm_collision' in pair:
                    self.get_logger().info('Hai toccato la pallina prima del primo rimbalzo: fallo!')
                elif 'net_collision' in pair:
                    self.get_logger().info('La pallina ha toccato la rete: si continua!')
                # Fuori
                else:
                    self.get_logger().info('Fuori! Punto tuo.')
            else:
                self.first_touch = False
                # Palla giocata
                if 'racket_collision' in pair or 'handle_collision' in pair:
                    self.get_logger().info('Hai toccato la pallina dopo il primo rimbalzo: bravo!')
                elif 'net_collision' in pair:
                    self.get_logger().info('La pallina ha toccato la rete: si continua!')
                # Punto avversario
                else:
                    self.get_logger().info('Punto per l\'avversario!')

    def handle_ball_pose(self, msg: PoseStamped):
        self.pose_rx_total += 1

        t = self.get_clock().now().nanoseconds * 1e-9

        p = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ], dtype=np.float64)

        # Stima velocità corrente della pallina
        if self.last_ball_pos is not None and self.last_ball_time is not None:
            dt = t - self.last_ball_time
            if dt > 1e-6:
                self.current_ball_vel = (p - self.last_ball_pos) / dt

        self.current_ball_pos = p
        self.last_ball_pos = p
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

        if not self.velocity_check_active:
            return

        self.velocity_check_samples.append((t, p))

        if len(self.velocity_check_samples) < 5:
            return

        t_first, p_first = self.velocity_check_samples[0]
        t_last, p_last = self.velocity_check_samples[-1]

        dt_obs = t_last - t_first

        if dt_obs < 0.02:
            return

        v_obs = (p_last - p_first) / dt_obs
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
        
    # ============================================================
    # Lancio pallina
    # ============================================================
    def _launch_random_ball(self):
        """
        Lancio randomico controllato:
        - parte dal campo avversario, cioè x < 0
        - supera la rete
        - primo rimbalzo nel campo del robot, cioè x > 0
        - mantiene margini dai bordi del tavolo
        """

        valid_trajectory = False

        # Margini rispetto ai bordi del tavolo
        margin_x = 0.15
        margin_y = 0.15

        # Lato avversario: x negativa
        x0_min = TABLETOP_OPPONENT_RANGE_X[0] + margin_x
        x0_max = TABLETOP_OPPONENT_RANGE_X[1] - margin_x

        # Campo robot: x positiva
        target_x_min = TABLETOP_OWN_RANGE_X[0] + margin_x
        target_x_max = TABLETOP_OWN_RANGE_X[1] - margin_x

        y_min = TABLETOP_RANGE_Y[0] + margin_y
        y_max = TABLETOP_RANGE_Y[1] - margin_y

        # Altezza iniziale della palla
        min_start_z = TABLETOP_HEIGHT + BALL_RADIUS + 0.20
        max_start_z = TABLETOP_HEIGHT + BALL_RADIUS + 0.50

        # Vincoli sulla rete
        min_net_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS + 0.03
        max_net_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS + 0.30

        # Limite altezza massima per evitare palle troppo alte
        max_apex_z = TABLETOP_HEIGHT + 0.90

        # Limiti velocità orizzontale
        min_vx = 2.0
        max_vx = 5.5

        # Limiti tempo di volo
        min_flight_time = 0.38
        max_flight_time = 0.58

        max_attempts = 200
        attempts = 0

        while not valid_trajectory and attempts < max_attempts:
            attempts += 1

            # Posizione iniziale nel campo avversario
            x0 = random.uniform(x0_min, x0_max)
            y0 = random.uniform(y_min, y_max)
            z0 = random.uniform(min_start_z, max_start_z)

            # Target del primo rimbalzo nel campo del robot
            target_x = random.uniform(target_x_min, target_x_max)
            target_y = random.uniform(y_min, y_max)
            target_z = TABLETOP_HEIGHT + BALL_RADIUS

            flight_time = random.uniform(min_flight_time, max_flight_time)

            # Velocità balistica desiderata
            vx = (target_x - x0) / flight_time
            vy = (target_y - y0) / flight_time
            vz = (target_z - z0 + 0.5 * G * flight_time**2) / flight_time

            # Controllo direzione: deve andare verso x positiva
            if vx <= 0.0:
                continue

            # Controllo velocità orizzontale
            if not (min_vx <= vx <= max_vx):
                continue

            # Tempo di attraversamento della rete, posta a x = 0
            t_net = (0.0 - x0) / vx

            if t_net <= 0.0 or t_net >= flight_time:
                continue

            # Altezza alla rete
            z_net = z0 + vz * t_net - 0.5 * G * t_net**2

            # Altezza massima della parabola
            if vz > 0.0:
                t_apex = vz / G
                z_apex = z0 + vz * t_apex - 0.5 * G * t_apex**2
            else:
                z_apex = z0

            net_ok = min_net_z <= z_net <= max_net_z
            apex_ok = z_apex <= max_apex_z

            if net_ok and apex_ok:
                valid_trajectory = True
            else:
                self.get_logger().info(
                    f'Traiettoria non valida, rigenero... '
                    f'z_net={z_net:.3f}, z_apex={z_apex:.3f}, '
                    f'vx={vx:.3f}, flight_time={flight_time:.3f}'
                )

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

    def _deterministic_launch_random_ball(self):
        """
        Lancio deterministico:
        parte dal campo avversario e deve rimbalzare nel campo del robot.
        """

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
        Applica un impulso one-step che porta la pallina dalla velocità attuale
        alla velocità desiderata.
        """
        mass = BALL_MASS
        dt = 0.001  # max_step_size del world SDF

        v_target = np.array(self.velocity, dtype=np.float64)

        if self.current_ball_vel is None:
            v_current = np.zeros(3, dtype=np.float64)
        else:
            v_current = np.array(self.current_ball_vel, dtype=np.float64)

        delta_v = v_target - v_current

        wrench_msg = EntityWrench()
        wrench_msg.entity = self.ball_link_entity

        wrench_msg.wrench.force.x = float(mass * delta_v[0] / dt)
        wrench_msg.wrench.force.y = float(mass * delta_v[1] / dt)
        wrench_msg.wrench.force.z = float(mass * delta_v[2] / dt)

        self.get_logger().info(
            f'Impulso one-step: '
            f'v_current=({v_current[0]:.3f}, {v_current[1]:.3f}, {v_current[2]:.3f}) m/s, '
            f'v_target=({v_target[0]:.3f}, {v_target[1]:.3f}, {v_target[2]:.3f}) m/s, '
            f'delta_v=({delta_v[0]:.3f}, {delta_v[1]:.3f}, {delta_v[2]:.3f}) m/s, '
            f'F=({wrench_msg.wrench.force.x:.3f}, '
            f'{wrench_msg.wrench.force.y:.3f}, '
            f'{wrench_msg.wrench.force.z:.3f}) N'
        )

        self.wrench_pub.publish(wrench_msg)

        self.velocity_check_active = False
        self.velocity_check_samples = []

        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None

        if self.velocity_check_timer is not None:
            self.velocity_check_timer.cancel()
            self.velocity_check_timer = None

        self.velocity_check_timer = self.create_timer(
            0.03,
            self._start_velocity_check
        )

    def _start_velocity_check(self):
        if hasattr(self, 'velocity_check_timer') and self.velocity_check_timer is not None:
            self.velocity_check_timer.cancel()
            self.velocity_check_timer = None

        self.velocity_check_active = True
        self.velocity_check_samples = []
        self.velocity_check_rx_start_total = self.pose_rx_total

        self.velocity_check_timeout_timer = self.create_timer(
            1.0,
            self._velocity_check_timeout
        )

        self.get_logger().info('Diagnostica velocita post-impulso attivata.')

    def _time_from_msg(self, msg: PoseStamped):
        stamp = msg.header.stamp

        if stamp.sec == 0 and stamp.nanosec == 0:
            return self.get_clock().now().nanoseconds * 1e-9

        return float(stamp.sec) + float(stamp.nanosec) * 1e-9


    def _velocity_check_timeout(self):
        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None

        if not self.velocity_check_active:
            return

        pose_rx_window = self.pose_rx_total - self.velocity_check_rx_start_total

        self.get_logger().warning(
            f'Verifica velocita iniziale non disponibile: pose_rx={pose_rx_window}, '
            f'campioni_utili={len(self.velocity_check_samples)}.'
        )
        self.velocity_check_active = False
        self.velocity_check_t0 = None
        self.velocity_check_samples = []

    def _stop_wrench(self):
        """
            Pubblica una forza nulla per lasciare il controllo a Gazebo.
        """
        now_s = self.get_clock().now().nanoseconds * 1e-9

        if self.impulse_force_cmd is not None and self.impulse_start_time is not None and self.impulse_target_dt is not None:
            actual_dt = max(0.0, now_s - self.impulse_start_time)
            fx, fy, fz = self.impulse_force_cmd
            self.get_logger().info(
                f'Verifica impulso: dt_target={self.impulse_target_dt:.4f}s, '
                f'dt_reale={actual_dt:.4f}s, '
                f'J_target=({fx * self.impulse_target_dt:.4f}, {fy * self.impulse_target_dt:.4f}, {fz * self.impulse_target_dt:.4f}) N*s, '
                f'J_cmd_reale=({fx * actual_dt:.4f}, {fy * actual_dt:.4f}, {fz * actual_dt:.4f}) N*s'
            )

        zero_wrench = EntityWrench()
        zero_wrench.entity = self.ball_link_entity
        # Tutti i campi di Vector3 sono inizializzati a 0.0 di default in ROS 2
        self.wrench_pub.publish(zero_wrench)
        self.impulse_start_time = None
        self.impulse_target_dt = None
        self.impulse_force_cmd = None
        
        # Ripulisci il timer
        if self.impulse_timer is not None:
            self.impulse_timer.cancel()
            self.impulse_timer = None


def main(args=None):
    rclpy.init(args=args)

    node = SimulationManager()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()