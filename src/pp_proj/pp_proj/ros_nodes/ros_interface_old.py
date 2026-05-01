import numpy as np
import rclpy
from rclpy.node import Node

from std_msgs.msg import Float64
from sensor_msgs.msg import JointState
from geometry_msgs.msg import Pose
from std_srvs.srv import Trigger

from pp_proj.ros_nodes import kinematic as km

class RosInterface(Node):
    def __init__(self):
        super().__init__('ros_interface')

        self.joint_names = [
            'waist_joint',
            'shoulder_joint',
            'elbow_joint',
            'x_wrist_joint',
            'y_wrist_joint',
            'z_wrist_joint',
        ]

        self.n_joints = len(self.joint_names)

        # Home configuration del robot per il reset
        self.home_q = np.array(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32
        )

        self.pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                10
            )
            for name in self.joint_names
        ]

        self.joint_state_sub = self.create_subscription(
            JointState,
            '/arm/joint_state',
            self.on_joint_state,
            10
        )

        self.ball_pose_sub = self.create_subscription(
            Pose,
            '/model/ping_pong_ball/pose',
            self.on_ball_pose,
            10
        )

        self.last_joint_pos = np.zeros(self.n_joints, dtype=np.float32)
        self.last_joint_vel = np.zeros(self.n_joints, dtype=np.float32)

        self.last_ball_pos = np.zeros(3, dtype=np.float32)

        # Stato interno racchetta: posizione + orientamento
        self.last_racket_pose = (
            np.zeros(3, dtype=np.float32),
            np.eye(3, dtype=np.float32)
        )

        self.joint_state_received = False
        self.ball_pose_received = False
        self.racket_pose_received = False

        # Limiti articolari
        self.q_min = np.array(
            [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6],
            dtype=np.float32
        )

        self.q_max = np.array(
            [3.14, 3.14, 3.14, 1.6, 1.6, 1.6],
            dtype=np.float32
        )

        # Client verso il BallManager
        self.launch_ball_random_client = self.create_client(
            Trigger,
            '/ball_manager/launch_random'
        )

        self.reset_ball_client = self.create_client(
            Trigger,
            '/ball_manager/reset'
        )

        self.get_logger().info('RosInterface inizializzato correttamente.')

    # ______________Funzione di callback per topic______________

    def on_joint_state(self, msg: JointState):
        """
        Callback del topic /arm/joint_state.
        Aggiorna posizione e velocità dei giunti.
        """
        n_pos = min(self.n_joints, len(msg.position))

        if n_pos > 0:
            self.last_joint_pos[:n_pos] = np.array(
                msg.position[:n_pos],
                dtype=np.float32
            )

        if len(msg.velocity) >= self.n_joints:
            self.last_joint_vel = np.array(
                msg.velocity[:self.n_joints],
                dtype=np.float32
            )
        else:
            self.last_joint_vel = np.zeros(self.n_joints, dtype=np.float32)

        # Calcolo posa racchetta tramite cinematica diretta
        self.last_racket_pose = km.forward_kinematics(self.last_joint_pos)

        self.joint_state_received = True
        self.racket_pose_received = True

    def on_ball_pose(self, msg: Pose):
        """
        Callback del topic /model/ping_pong_ball/pose.
        Aggiorna la posizione corrente della pallina.
        """
        self.last_ball_pos = np.array(
            [
                msg.position.x,
                msg.position.y,
                msg.position.z,
            ],
            dtype=np.float32
        )

        self.ball_pose_received = True

    # ______________Comandi robot______________

    def send_joint_positions(self, q_cmd):
        """
        Pubblica un comando di posizione per tutti i giunti.
        """
        q_cmd = self.clip_joint_positions(q_cmd)

        for i, pub in enumerate(self.pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def send_racket_target(self, racket_pos, racket_orient, q0=None):
        """
        Converte un target task-space della racchetta in configurazione articolare
        tramite cinematica inversa e pubblica il comando ai giunti.
        """
        if q0 is None:
            q0 = self.last_joint_pos.copy()

        q_sol, ok, info = km.inverse_kinematics_pingpong(
            target_pos=np.asarray(racket_pos, dtype=float),
            target_R=np.asarray(racket_orient, dtype=float),
            q0=q0
        )

        if not ok:
            self.get_logger().warn(
                f'IK non convergente: '
                f'pos_error={info["pos_error"]:.4e}, '
                f'rot_error={info["rot_error"]:.4e}'
            )

        self.send_joint_positions(q_sol)

        return q_sol, ok, info

    # ______________Stato osservabile______________

    def get_joint_state(self):
        """
        Restituisce posizione e velocità dei giunti.
        """
        if not self.joint_state_received:
            return None

        return {
            'position': self.last_joint_pos.copy(),
            'velocity': self.last_joint_vel.copy(),
        }

    def get_racket_pose(self):
        """
        Restituisce la posa della racchetta: posizione e matrice di rotazione.
        """
        if not self.racket_pose_received:
            return None

        racket_pos, racket_R = self.last_racket_pose

        return {
            'position': np.asarray(racket_pos, dtype=np.float32).copy(),
            'orientation': np.asarray(racket_R, dtype=np.float32).copy(),
        }

    def get_ball_pose(self):
        """
        Restituisce la posizione corrente della pallina.
        """
        if not self.ball_pose_received:
            return None

        return self.last_ball_pos.copy()

    def get_observation(self):
        """
        Restituisce l'osservazione completa per controllo/RL.
        """
        joint_state = self.get_joint_state()
        ball_pose = self.get_ball_pose()
        racket_pose = self.get_racket_pose()

        if joint_state is None:
            return None

        return {
            'joint_position': joint_state['position'],
            'joint_velocity': joint_state['velocity'],
            'racket_position': None if racket_pose is None else racket_pose['position'],
            'racket_orientation': None if racket_pose is None else racket_pose['orientation'],
            'ball_position': None if ball_pose is None else ball_pose,
        }

    # ______________Episode / BallManager via service______________

    def reset_episode(self):
        """
        Reset logico dell'episodio:
        - rimette il robot in home;
        - resetta la pallina tramite BallManager;
        - azzera i flag di osservazione.
        """
        self.send_joint_positions(self.home_q)

        self.joint_state_received = False
        self.ball_pose_received = False
        self.racket_pose_received = False

        ok, msg = self.reset_ball()

        if not ok:
            self.get_logger().warn(f'Reset pallina fallito: {msg}')

        return ok, msg

    def launch_ball_random(self):
        """
        Richiede al BallManager un lancio randomico della pallina.
        """
        ok, msg = self._call_trigger_service(
            self.launch_ball_random_client,
            '/ball_manager/launch_random'
        )

        if not ok:
            self.get_logger().warn(f'Launch random fallito: {msg}')

        return ok, msg

    def reset_ball(self):
        """
        Richiede al BallManager il reset della pallina.
        """
        ok, msg = self._call_trigger_service(
            self.reset_ball_client,
            '/ball_manager/reset'
        )

        if not ok:
            self.get_logger().warn(f'Reset ball fallito: {msg}')

        return ok, msg

    def _call_trigger_service(
        self,
        client,
        service_name,
        timeout_wait=2.0,
        timeout_call=5.0
    ):
        """
        Chiamata sincrona a un servizio Trigger.

        Ritorna:
            success: bool
            message: str
        """
        if not client.wait_for_service(timeout_sec=timeout_wait):
            return False, f'servizio {service_name} non disponibile'

        req = Trigger.Request()
        future = client.call_async(req)

        rclpy.spin_until_future_complete(
            self,
            future,
            timeout_sec=timeout_call
        )

        if not future.done():
            return False, f'timeout chiamata servizio {service_name}'

        result = future.result()

        if result is None:
            return False, f'nessuna risposta da {service_name}'

        return bool(result.success), str(result.message)

    # ______________Utility______________

    def clip_joint_positions(self, q):
        """
        Limita i comandi articolari entro i limiti ammessi.
        """
        q = np.asarray(q, dtype=np.float32).reshape(self.n_joints)
        return np.clip(q, self.q_min, self.q_max)
    
def main(args=None):
    rclpy.init(args=args)

    node = RosInterface()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass

    node.destroy_node()
    rclpy.shutdown()