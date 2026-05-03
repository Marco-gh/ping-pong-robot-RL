import random
import numpy as np

import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64
from std_srvs.srv import Trigger

from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose


class SimulationManager(Node):
    def __init__(self):
        super().__init__('simulation_manager')

        self.world_name = 'ping_pong_world'

        # ============================================================
        # Client verso Gazebo: imposta posa della pallina
        # ============================================================

        self.set_ball_pose_client = self.create_client(
            SetEntityPose,
            f'/world/{self.world_name}/set_pose'
        )

        self.ball_entity = Entity()
        self.ball_entity.name = 'ping_pong_ball'
        self.ball_entity.type = Entity.MODEL

        # ============================================================
        # Service esposti verso RosInterface
        # ============================================================

        self.reset_episode_srv = self.create_service(
            Trigger,
            '/simulation_manager/reset_episode',
            self.handle_reset_episode
        )

        self.launch_random_srv = self.create_service(
            Trigger,
            '/simulation_manager/launch_random',
            self.handle_launch_random
        )

        # ============================================================
        # Robot home pose
        # ============================================================

        self.joint_names = [
            'waist_joint',
            'shoulder_joint',
            'elbow_joint',
            'x_wrist_joint',
            'y_wrist_joint',
            'z_wrist_joint',
        ]

        self.n_joints = len(self.joint_names)

        self.home_q = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32
        )

        # Pubblisher comandi giunti
        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                10
            )
            for name in self.joint_names
        ]

        # ============================================================
        # Parametri pallina / tavolo
        # ============================================================

        self.dt = 0.01
        self.gravity = 9.81
        self.ball_radius = 0.02

        self.table_top_z = 0.76
        self.table_x_min = -1.37
        self.table_x_max = 1.37
        self.table_y_min = -0.7625
        self.table_y_max = 0.7625

        # Stato interno pallina
        self.position = [0.0, 0.0, 1.10]
        self.velocity = [0.0, 0.0, 0.0]

        self.active = False
        self.table_touch_count = 0
        self.shot_count = 0

        # Timer cinematico pallina
        self.timer = self.create_timer(self.dt, self.update_ball)

        # Reset iniziale
        self.reset_episode_internal(reason='startup')

        self.get_logger().info('SimulationManager pronto.')

    # ============================================================
    # Service callbacks
    # ============================================================

    def handle_reset_episode(self, request, response):
        """
        Service:
            /simulation_manager/reset_episode

        Reset dell'episodio:
            - ferma la pallina;
            - resetta la posa della pallina;
            - manda il robot in home.
        """
        self.reset_episode_internal(reason='service_reset_episode')

        response.success = True
        response.message = 'Episodio resettato: pallina ferma e robot in home.'

        return response

    def handle_launch_random(self, request, response):
        """
        Service:
            /simulation_manager/launch_random

        Lancia casualmente la pallina.
        """
        self.launch_random_ball(reason='service_launch_random')

        response.success = True
        response.message = 'Pallina lanciata casualmente.'

        return response

    # ============================================================
    # Reset episodio
    # ============================================================

    def reset_episode_internal(self, reason: str = 'reset_episode'):
        """
        Reset interno usato sia allo startup sia dal service.
        """
        self.active = False
        self.table_touch_count = 0

        self.reset_ball_pose(reason=reason)
        self.reset_manipulator_pose()

    def reset_ball_pose(self, reason: str = 'reset_ball'):
        """
        Resetta la pallina in una posa iniziale ferma.
        """
        self.position = [0.0, 0.0, 1.10]
        self.velocity = [0.0, 0.0, 0.0]

        self.active = False
        self.table_touch_count = 0

        self.send_ball_pose_request()

        self.get_logger().info(
            f'Reset ball ({reason}): '
            f'pos=({self.position[0]:.2f}, '
            f'{self.position[1]:.2f}, '
            f'{self.position[2]:.2f})'
        )

    def reset_manipulator_pose(self):
        """
        Manda il manipolatore nella posa home decisa dal SimulationManager.
        """
        self.send_joint_positions(self.home_q)

        self.get_logger().info(
            f'Robot mandato in home: {self.home_q.tolist()}'
        )

    # ============================================================
    # Lancio pallina
    # ============================================================

    def launch_random_ball(self, reason: str = 'launch_random'):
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
            + 0.5 * self.gravity * flight_time**2
        ) / flight_time

        self.position = [x0, y0, z0]
        self.velocity = [vx, vy, vz]

        self.active = True
        self.table_touch_count = 0
        self.shot_count += 1

        self.send_ball_pose_request()

        self.get_logger().info(
            f'Shot {self.shot_count}: launch ({reason}), '
            f'pos=({x0:.2f}, {y0:.2f}, {z0:.2f}), '
            f'vel=({vx:.2f}, {vy:.2f}, {vz:.2f}), '
            f'target=({target_x:.2f}, {target_y:.2f}, {target_z:.2f})'
        )

    # ============================================================
    # Update cinematico pallina
    # ============================================================

    def update_ball(self):
        """
        Aggiorna cinematicamente la pallina solo quando active=True.
        """
        if not self.active:
            return

        self.velocity[2] -= self.gravity * self.dt

        self.position[0] += self.velocity[0] * self.dt
        self.position[1] += self.velocity[1] * self.dt
        self.position[2] += self.velocity[2] * self.dt

        if self._is_hitting_table():
            self.table_touch_count += 1

            self.position[2] = self.table_top_z + self.ball_radius

            restitution = random.uniform(0.82, 0.90)
            self.velocity[2] = -self.velocity[2] * restitution

            if self.table_touch_count >= 2:
                self.reset_ball_pose(reason='second_table_touch')
                return

        if self.position[2] <= self.ball_radius:
            self.reset_ball_pose(reason='floor_touch')
            return

        self.send_ball_pose_request()

    def _is_hitting_table(self) -> bool:
        in_table_area = (
            self.table_x_min <= self.position[0] <= self.table_x_max
            and self.table_y_min <= self.position[1] <= self.table_y_max
        )

        reached_table_height = self.position[2] <= self.table_top_z + self.ball_radius
        moving_down = self.velocity[2] < 0.0

        return in_table_area and reached_table_height and moving_down

    # ============================================================
    # Comunicazione con robot e Gazebo
    # ============================================================

    def send_joint_positions(self, q_cmd):
        """
        Pubblica una posizione desiderata per ogni giunto.
        """
        q_cmd = np.asarray(q_cmd, dtype=np.float32).reshape(self.n_joints)

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def send_ball_pose_request(self):
        """
        Imposta la posa della pallina in Gazebo tramite:

            /world/ping_pong_world/set_pose
        """
        if not self.set_ball_pose_client.service_is_ready():
            self.get_logger().warn(
                f'Gazebo service /world/{self.world_name}/set_pose non pronto.',
                throttle_duration_sec=2.0
            )
            return

        request = SetEntityPose.Request()

        request.entity = self.ball_entity

        request.pose.position.x = float(self.position[0])
        request.pose.position.y = float(self.position[1])
        request.pose.position.z = float(max(self.position[2], self.ball_radius))

        request.pose.orientation.x = 0.0
        request.pose.orientation.y = 0.0
        request.pose.orientation.z = 0.0
        request.pose.orientation.w = 1.0

        self.set_ball_pose_client.call_async(request)


# Alias opzionale: se nel launch file stavi ancora usando BallManager
BallManager = SimulationManager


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