import random
import numpy as np

import rclpy
from rclpy.node import Node

from std_srvs.srv import Trigger

from ros_gz_interfaces.msg import Contacts, Entity
from ros_gz_interfaces.srv import SetEntityPose, ControlWorld

from pp_proj.launch.config import BALL_RADIUS, G


class SimulationManager(Node):
    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'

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
        # Topics subscribed
        # ============================================================

        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self.handle_ball_contacts,
            10
        )

        self.first_touch = False

    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset_episode(self, request, response):
        """
            Service: /simulation_manager/reset_episode
        """
        request = ControlWorld.Request()
        request.world_control.reset.all = True
        request.world_control.pause = True

        future = self.world_control_client.call_async(request)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=2.0
        )

        if not future.done():
            self.get_logger().warn('Timeout durante reset mondo Gazebo.')

        result = future.result()

        if result is None or not result.success:
            self.get_logger().warn('Reset mondo Gazebo non riuscito.')

        self.get_logger().info('Reset mondo Gazebo completato.')


    def handle_start_episode(self, request, response):
        """
            Service: /simulation_manager/start_episode
        """
        self._launch_random_ball()

        request = SetEntityPose.Request()
        request.entity = self.ball_entity
        request.pose.position.x = float(self.position[0])
        request.pose.position.y = float(self.position[1])
        request.pose.position.z = float(max(self.position[2], BALL_RADIUS))
        request.pose.orientation.x = 0.0
        request.pose.orientation.y = 0.0
        request.pose.orientation.z = 0.0
        request.pose.orientation.w = 1.0
        self.set_ball_pose_client.call_async(request)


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

    # ============================================================
    # Lancio pallina
    # ============================================================

    def _launch_random_ball(self):
        """
            Genera un lancio randomico della pallina verso la zona del robot.
        """
        x0 = random.uniform(-1.25, -0.75)
        y0 = random.uniform(-0.55, 0.55)
        z0 = random.uniform(1.05, 1.25)

        target_x = random.uniform(0.55, 1.20)
        target_y = random.uniform(-0.55, 0.55)
        target_z = random.uniform(0.85, 1.05)

        flight_time = random.uniform(0.45, 0.75)

        vx = (target_x - x0) / flight_time
        vy = (target_y - y0) / flight_time
        vz = (
            target_z
            - z0
            + 0.5 * G * flight_time**2
        ) / flight_time

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]

        self.active = True
        self.table_touch_count = 0
        self.shot_count += 1

        self.get_logger().info(
            f'Shot {self.shot_count}: '
            f'pos=({x0:.2f}, {y0:.2f}, {z0:.2f}), '
            f'vel=({vx:.2f}, {vy:.2f}, {vz:.2f}), '
            f'target=({target_x:.2f}, {target_y:.2f}, {target_z:.2f})'
        )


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