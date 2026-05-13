# ============================================================
# ros_interface.py
# ============================================================

import time
import threading
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from sensor_msgs.msg import JointState
from ros_gz_interfaces.srv import ControlWorld

from scipy.spatial.transform import Rotation

import pp_proj.ros_nodes.kinematic as kin


class RosInterface(Node):

    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Lock per accesso sicuro da callback ROS + env Gym
        # ============================================================

        self._lock = threading.Lock()

        # ============================================================
        # Robot joints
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

        self.q_min = np.array(
            [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6],
            dtype=np.float32,
        )

        self.q_max = np.array(
            [3.14, 3.14, 3.14, 1.6, 1.6, 1.6],
            dtype=np.float32,
        )

        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/arm/{name}/cmd_pos',
                10,
            )
            for name in self.joint_names
        ]

        # ============================================================
        # QoS
        # ============================================================

        qos_sensor = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
        )

        # ============================================================
        # Stato interno
        # ============================================================

        self._ball_pos = np.zeros(3, dtype=np.float32)
        self._racket_pos = np.zeros(3, dtype=np.float32)
        self._racket_rpy = np.zeros(3, dtype=np.float32)
        self._joint_pos = np.zeros(self.n_joints, dtype=np.float32)

        # Reward accumulata tra due env.step()
        self._reward_acc = 0.0

        # Terminazione episodio ricevuta dal SimulationManager
        self._episode_done = False

        # Flag per aspettare la prima posa palla dopo start_episode()
        self._ball_received = False

        # Segnalato dal SimulationManager quando reset_episode è completato
        # (palla posizionata, sim in pausa pronta a partire).
        self._episode_ready = False

        # ============================================================
        # Subscribers
        # ============================================================

        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_sensor,
        )

        self.create_subscription(
            PoseStamped,
            '/model/manipulator_model/link/racket_link/pose',
            self._racket_cb,
            qos_sensor,
        )

        self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_cb,
            qos_sensor,
        )

        self.create_subscription(
            Float64,
            '/simulation_manager/reward',
            self._reward_cb,
            10,
        )

        self.create_subscription(
            Bool,
            '/simulation_manager/episode_done',
            self._episode_done_cb,
            10,
        )

        self.create_subscription(
            Bool,
            '/simulation_manager/episode_ready',
            self._episode_ready_cb,
            10,
        )

        # ============================================================
        # Service clients
        # ============================================================

        self._reset_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/reset_episode',
        )

        self._start_episode_client = self.create_client(
            Trigger,
            '/simulation_manager/start_episode',
        )

        self.control_world_client = self.create_client(ControlWorld, '/world/ping_pong_world/control')

        self.get_logger().info('RosInterface inizializzata.')

    # ============================================================
    # Callbacks
    # ============================================================

    def _ball_cb(self, msg: PoseStamped):
        ball_pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(
                f'Posizione pallina non valida ricevuta: {ball_pos}. Messaggio ignorato.'
            )
            return

        # Clipping per evitare osservazioni numericamente ingestibili lato RL.
        # La terminazione fisica vera viene gestita nel SimulationManager.
        ball_pos = np.clip(ball_pos, [-10.0, -10.0, -2.0], [10.0, 10.0, 5.0])

        with self._lock:
            self._ball_pos = ball_pos.astype(np.float32)
            self._ball_received = True

    def _racket_cb(self, msg: PoseStamped):
        racket_pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(racket_pos)):
            self.get_logger().warning(
                f'Posizione racchetta non valida ricevuta: {racket_pos}. Messaggio ignorato.'
            )
            return

        quat = np.array(
            [
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ],
            dtype=np.float64,
        )

        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            self.get_logger().warning(
                f'Quaternion racchetta non valido ricevuto: {quat}. Messaggio ignorato.'
            )
            return

        try:
            racket_rpy = Rotation.from_quat(quat).as_euler(
                'xyz',
                degrees=False,
            ).astype(np.float32)
        except Exception as exc:
            self.get_logger().warning(
                f'Errore conversione quaternion racchetta: {exc}. Messaggio ignorato.'
            )
            return

        with self._lock:
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy

    def _joint_cb(self, msg: JointState):
        """
        Aggiorna le posizioni giunto rispettando l'ordine self.joint_names.
        Scarta NaN/inf e valori numericamente esplosi.
        """
        with self._lock:
            q = self._joint_pos.copy()

        if msg.name:
            for i, joint_name in enumerate(self.joint_names):
                if joint_name in msg.name:
                    idx = msg.name.index(joint_name)

                    if idx < len(msg.position):
                        value = float(msg.position[idx])

                        if np.isfinite(value):
                            q[i] = np.clip(
                                value,
                                self.q_min[i],
                                self.q_max[i],
                            )
                        else:
                            self.get_logger().warning(
                                f'Joint {joint_name} non valido: {value}. Valore ignorato.'
                            )
        else:
            n = min(self.n_joints, len(msg.position))

            for i in range(n):
                value = float(msg.position[i])

                if np.isfinite(value):
                    q[i] = np.clip(
                        value,
                        self.q_min[i],
                        self.q_max[i],
                    )
                else:
                    self.get_logger().warning(
                        f'Joint index {i} non valido: {value}. Valore ignorato.'
                    )

        with self._lock:
            self._joint_pos = q.astype(np.float32)

    def _reward_cb(self, msg: Float64):
        """
        Accumula la reward pubblicata dal SimulationManager.
        In questo modo l'env.step() non perde reward one-shot (bounce, hit,
        success bonus). Nota: la dense reward viene anch'essa accumulata, quindi
        i pesi nella reward shaping vanno scelti tenendo conto del rate di
        pubblicazione (50 Hz lato SimulationManager).
        """
        with self._lock:
            self._reward_acc += float(msg.data)

    def _episode_done_cb(self, msg: Bool):
        with self._lock:
            self._episode_done = bool(msg.data)

    def _episode_ready_cb(self, msg: Bool):
        with self._lock:
            self._episode_ready = bool(msg.data)

    # ============================================================
    # API esposta all'environment
    # ============================================================

    def get_state(self) -> np.ndarray:
        """
        Restituisce lo stato come array piatto (9,):

            [ball_x, ball_y, ball_z,
             racket_x, racket_y, racket_z,
             racket_roll, racket_pitch, racket_yaw]
        """
        with self._lock:
            state = np.concatenate(
                [
                    self._ball_pos.copy(),
                    self._racket_pos.copy(),
                    self._racket_rpy.copy(),
                ]
            ).astype(np.float32)

        return state

    def get_reward(self) -> float:
        """
        Restituisce la reward accumulata dall'ultimo env.step() e poi la azzera.
        """
        with self._lock:
            reward = self._reward_acc
            self._reward_acc = 0.0

        return float(reward)

    def check_episode_done(self):
        """
        Restituisce (terminated, truncated) secondo convenzione Gymnasium.

        terminated:
            True se il SimulationManager ha concluso l'episodio.
        truncated:
            False qui — il limite massimo di step si gestisce dentro l'environment.
        """
        with self._lock:
            terminated = self._episode_done

        return bool(terminated), False

    def send_command(self, target_pose: np.ndarray):
        """
        Converte target_pose [x, y, z, roll, pitch, yaw] in posizioni giunti
        tramite IK e pubblica i comandi sui topic /arm/<joint>/cmd_pos.

        Protegge Gazebo da NaN/Inf o comandi fuori scala prodotti dall'agente.
        """
        target_pose = np.asarray(target_pose, dtype=np.float64).reshape(6)

        if not np.all(np.isfinite(target_pose)):
            self.get_logger().warning(
                f'Comando target_pose non valido: {target_pose}. Comando ignorato.'
            )
            return

        # Limiti di sicurezza sul workspace operativo della racchetta.
        target_pose[0] = np.clip(target_pose[0], -0.2, 1.6)
        target_pose[1] = np.clip(target_pose[1], -0.9, 0.9)
        target_pose[2] = np.clip(target_pose[2], 0.6, 1.6)

        target_pose[3] = np.clip(target_pose[3], -1.57, 1.57)
        target_pose[4] = np.clip(target_pose[4], -1.57, 1.57)
        target_pose[5] = np.clip(target_pose[5], -3.14, 3.14)

        try:
            joint_action, _ = kin.inverse_kinematics_pingpong(
                target_pose[:3],
                target_pose[3:],
            )
        except Exception as exc:
            self.get_logger().warning(
                f'IK fallita per target_pose={target_pose}: {exc}. Comando ignorato.'
            )
            return

        joint_action = np.asarray(joint_action, dtype=np.float64).reshape(self.n_joints)

        if not np.all(np.isfinite(joint_action)):
            self.get_logger().warning(
                f'IK ha prodotto joint non validi: {joint_action}. Comando ignorato.'
            )
            return

        q_cmd = self._clip_joints(joint_action)

        if not np.all(np.isfinite(q_cmd)):
            self.get_logger().warning(
                f'Comando giunti non valido dopo clipping: {q_cmd}. Comando ignorato.'
            )
            return

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def reset_episode(self):
        """
        Chiama il service reset_episode del SimulationManager e aspetta
        che la palla sia posizionata e la sim sia in pausa pronta a partire.
        """
        with self._lock:
            self._reward_acc = 0.0
            self._episode_done = False
            self._episode_ready = False
            self._ball_received = False

        self._call_trigger(
            self._reset_episode_client,
            'reset_episode',
        )

        # Aspetta che il SimulationManager segnali che l'episodio è pronto
        # (palla posizionata + sim in pausa).
        self._wait_episode_ready(timeout=5.0)

    def start_episode(self):
        """
        Chiama il service start_episode (toglie la pausa alla simulazione)
        e aspetta che la palla inizi a essere pubblicata.

        Presuppone che reset_episode() sia già stato chiamato e completato.
        """
        with self._lock:
            self._reward_acc = 0.0
            self._episode_done = False
            self._ball_received = False

        self._call_trigger(
            self._start_episode_client,
            'start_episode',
        )

        # Non aspettiamo la posa della pallina qui: la sim è in pausa e avanza
        # solo tramite step_simulation(). La prima posa arriverà al prossimo step.

    def wait_for_simulation_manager(self, timeout: float = 60.0):
        """
        Attende che i service del SimulationManager siano disponibili.
        Da chiamare prima del primo reset.
        """
        reset_ok = self._reset_episode_client.wait_for_service(timeout_sec=timeout)
        start_ok = self._start_episode_client.wait_for_service(timeout_sec=timeout)

        if not reset_ok:
            raise RuntimeError(
                f'Service reset_episode non disponibile dopo {timeout}s'
            )

        if not start_ok:
            raise RuntimeError(
                f'Service start_episode non disponibile dopo {timeout}s'
            )

        return True

    # ============================================================
    # Helpers privati
    # ============================================================

    def _wait_episode_ready(self, timeout: float = 5.0, poll: float = 0.05):
        """
        Blocca finché il SimulationManager non segnala
        /simulation_manager/episode_ready = True.
        """
        deadline = time.time() + timeout

        while True:
            with self._lock:
                episode_ready = self._episode_ready

            if episode_ready:
                return

            if time.time() > deadline:
                raise RuntimeError(
                    'Timeout: episodio non pronto dopo reset_episode'
                )

            time.sleep(poll)

    def _wait_ball(self, timeout: float = 5.0, poll: float = 0.05):
        """
        Blocca finché non arriva almeno una posa della palla dopo lo start.
        """
        deadline = time.time() + timeout

        while True:
            with self._lock:
                ball_received = self._ball_received

            if ball_received:
                return

            if time.time() > deadline:
                raise RuntimeError(
                    'Timeout: nessuna posa palla ricevuta dopo start_episode'
                )

            time.sleep(poll)

    def _call_trigger(self, client, name: str, timeout: float = 10.0):
        """
        Chiama un service Trigger in modo bloccante.

        Funziona se RosInterface viene spinnata in un thread separato
        dal RosManager.
        """
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(
                f'Service {name} non disponibile dopo {timeout}s'
            )

        future = client.call_async(Trigger.Request())

        deadline = time.time() + timeout

        while not future.done():
            if time.time() > deadline:
                raise RuntimeError(
                    f'Service {name}: timeout dopo {timeout}s'
                )

            time.sleep(0.01)

        result = future.result()

        if result is None:
            raise RuntimeError(
                f'Service {name} fallito: nessuna risposta'
            )

        if not result.success:
            raise RuntimeError(
                f'Service {name} fallito: {result.message}'
            )
        
        return result

    def step_simulation(self, dt: float):
        # Gazebo step size is 0.001
        steps = max(1, int(dt / 0.001))
        req = ControlWorld.Request()
        req.world_control.multi_step = steps
        
        # Gym runs in main thread, ROS spins in daemon thread.
        future = self.control_world_client.call_async(req)
        
        # Wait for the future to finish (since we are not in the ROS executor thread, we can block here)
        while rclpy.ok() and not future.done():
            time.sleep(0.001)

    def _clip_joints(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(self.n_joints)

        q = np.nan_to_num(
            q,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        q = np.clip(
            q,
            self.q_min.astype(np.float64),
            self.q_max.astype(np.float64),
        )

        return q.astype(np.float32)


def main(args=None):
    rclpy.init(args=args)

    node = RosInterface()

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