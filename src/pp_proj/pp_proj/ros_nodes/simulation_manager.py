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

        # Fallback topic used in some bridge configurations.
        self.ball_pose_sub_gazebo = self.create_subscription(
            PoseStamped,
            '/gazebo/ball_pose',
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


    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset_episode(self, request, response):
        """
            Service: /simulation_manager/reset_episode
        """
        gz_request = ControlWorld.Request()
        gz_request.world_control.reset.all = True
        gz_request.world_control.pause = True

        future = self.reset_world_client.call_async(gz_request)

        # Non possiamo fare spin_until_future_complete dentro una callback,
        # ma per il caso d'uso base torniamo semplicemente subito.
        self.get_logger().info('Reset mondo Gazebo richiesto.')
        response.success = True
        response.message = "Reset richiesto"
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

        self._apply_initial_impulse()

        sim_control_request = ControlWorld.Request()
        sim_control_request.world_control.pause = False

        future = self.reset_world_client.call_async(sim_control_request)
        future.add_done_callback(self._on_world_resumed)


    def _on_world_resumed(self, future):
        try:
            future.result()
        except Exception as exc:
            self.get_logger().error(f'Errore nel riavvio del world Gazebo: {exc}')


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

        if not self.velocity_check_active:
            return

        t = self.get_clock().now().nanoseconds * 1e-9

        if self.velocity_check_t0 is None:
            return

        if t < self.velocity_check_t0:
            return

        p = np.array([
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z,
        ], dtype=np.float64)
        self.velocity_check_samples.append((t, p))

        if len(self.velocity_check_samples) < 2:
            return

        t_first, p_first = self.velocity_check_samples[0]
        t_last, p_last = self.velocity_check_samples[-1]
        dt_obs = t_last - t_first

        if dt_obs < self.velocity_check_min_dt:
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
        self.velocity_check_t0 = None
        self.velocity_check_samples = []

    # ============================================================
    # Lancio pallina
    # ============================================================

    def _launch_random_ball(self):
        """
            Generates a random initial position and velocity for the ball, 
            ensuring it will fly over the net and land on the opponent's side.
        """
        valid_trajectory = False

        while not valid_trajectory:

            x0 = random.uniform(TABLETOP_OPPONENT_RANGE_X[0], TABLETOP_OPPONENT_RANGE_X[1])
            y0 = random.uniform(TABLETOP_RANGE_Y[0], TABLETOP_RANGE_Y[1])
            z0 = random.uniform(TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS, MAX_RACKET_Z)

            target_x = random.uniform(TABLETOP_OWN_RANGE_X[0], TABLETOP_OWN_RANGE_X[1])
            target_y = random.uniform(TABLETOP_RANGE_Y[0], TABLETOP_RANGE_Y[1])
            target_z = TABLETOP_HEIGHT + BALL_RADIUS

            flight_time = random.uniform(MIN_FLIGHT_TIME, MAX_FLIGHT_TIME)

            vx = (target_x - x0) / flight_time
            vy = (target_y - y0) / flight_time
            vz = (target_z - z0 + 0.5 * G * flight_time**2) / flight_time

            t_net = (0 - x0) / vx
            z_net = z0 + vz * t_net - 0.5 * G * t_net**2

            if z_net > (TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS):
                valid_trajectory = True
            else:
                self.get_logger().info('Traiettoria non valida (tocca la rete), rigenero...')

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]

        self.shot_count += 1

        self.get_logger().info(
            f'\n--- SHOT {self.shot_count} ---'
            f'\nPosizione Iniziale: ({x0:.3f}, {y0:.3f}, {z0:.3f})'
            f'\nTarget: ({target_x:.3f}, {target_y:.3f}, {target_z:.3f})'
            f'\nVelocita (Impulso): ({vx:.3f}, {vy:.3f}, {vz:.3f})'
            f'\nTempo di volo: {flight_time:.3f}s | Altezza alla rete: {z_net:.3f}m'
        )

    def _apply_initial_impulse(self):
        """
            Applica una forza costante per un breve istante dt.
        """
        mass = BALL_MASS
        dt = 0.06
        
        wrench_msg = EntityWrench()
        wrench_msg.entity = self.ball_link_entity
        # F = (m * v) / dt. La forza viene pubblicata in continuo per dt secondi di sim-time.
        wrench_msg.wrench.force.x = (self.velocity[0] * mass) / dt
        wrench_msg.wrench.force.y = (self.velocity[1] * mass) / dt
        wrench_msg.wrench.force.z = ((self.velocity[2] * mass) / dt) + (mass * G)
        
        self.get_logger().info(
            f'Velocità calcolata: vx={self.velocity[0]:.3f}, '
            f'vy={self.velocity[1]:.3f}, vz={self.velocity[2]:.3f} m/s'
        )
        self.get_logger().info(
            f'Impulso applicato (dt={dt}s, single publish): Fx={wrench_msg.wrench.force.x:.3f}, '
            f'Fy={wrench_msg.wrench.force.y:.3f}, '
            f'Fz={wrench_msg.wrench.force.z:.3f} N'
        )

        self.impulse_start_time = self.get_clock().now().nanoseconds * 1e-9
        self.impulse_target_dt = dt
        self.impulse_force_cmd = (
            wrench_msg.wrench.force.x,
            wrench_msg.wrench.force.y,
            wrench_msg.wrench.force.z,
        )

        # Avvia una diagnostica della velocita iniziale osservata subito dopo l'impulso.
        self.velocity_check_active = True
        self.velocity_check_t0 = self.impulse_start_time + dt + 0.005
        self.velocity_check_samples = []
        self.velocity_check_rx_start_total = self.pose_rx_total
        self.get_logger().info('Diagnostica velocita iniziale attivata.')

        if self.velocity_check_timeout_timer is not None:
            self.velocity_check_timeout_timer.cancel()
            self.velocity_check_timeout_timer = None
        self.velocity_check_timeout_timer = self.create_timer(0.35, self._velocity_check_timeout)

        if self.impulse_timer is not None:
            self.impulse_timer.cancel()
            self.impulse_timer = None

        # Invia un singolo comando di wrench e pianifica lo stop dopo dt (sim-time).
        self.wrench_pub.publish(wrench_msg)
        self.impulse_timer = self.create_timer(dt, self._stop_wrench)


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