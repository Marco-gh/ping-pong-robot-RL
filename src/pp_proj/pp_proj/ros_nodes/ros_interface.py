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
from pp_proj_interfaces.srv import StepSim

from scipy.spatial.transform import Rotation

import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import RACKET_LINK_RADIUS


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

        # Flag per aspettare la prima posa palla dopo start_episode()
        self._ball_received = False

        # Segnalato dal SimulationManager quando reset_episode è completato
        # (palla posizionata, sim in pausa pronta a partire).
        self._episode_ready = False

        # Velocità pallina calcolata numericamente dalle pose consecutive
        self._ball_vel = np.zeros(3, dtype=np.float32)
        self._prev_ball_pos_ros = None
        self._prev_ball_time_ros = None

        # Contatore aggiornamenti posa: usato da step_simulation per sincronizzarsi
        # con i callback ROS dopo che Gazebo ha completato i suoi step.
        self._ball_update_count = 0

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
            JointState,
            '/arm/joint_state',
            self._joint_cb,
            qos_sensor,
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

        # step_sim: avanza Gazebo di N step e restituisce reward+done in
        # modo sincrono rispetto ai callback del SimulationManager.
        # Sostituisce la vecchia coppia (ControlWorld + GetReward).
        self._step_sim_client = self.create_client(
            StepSim,
            '/simulation_manager/step_sim',
        )

        # Cache dell'ultimo risultato di step_sim, letta da get_reward_and_done()
        self._last_reward: float = 0.0
        self._last_episode_done: bool = False

        # Contatore globale comandi inviati (throttle log)
        self._cmd_count = 0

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

        now = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

        with self._lock:
            if self._prev_ball_pos_ros is not None and self._prev_ball_time_ros is not None:
                dt = now - self._prev_ball_time_ros
                if dt > 1e-6:
                    vel = (ball_pos - self._prev_ball_pos_ros) / dt
                    if np.all(np.isfinite(vel)) and np.linalg.norm(vel) < 50.0:
                        self._ball_vel = vel.astype(np.float32)

            self._ball_pos = ball_pos.astype(np.float32)
            self._prev_ball_pos_ros = ball_pos.copy()
            self._prev_ball_time_ros = now
            self._ball_received = True
            self._ball_update_count += 1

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

        try:
            pos_arm, R06 = kin.forward_kinematics(q.tolist())

            # Trasformazione dal frame locale del modello manipulator_model al frame world di Gazebo.
            # Nel world il modello è incluso con posa:
            # translation = [1.60, 0, 0], yaw = pi.
            pos_world = np.array([
                1.60 - pos_arm[0],
                -pos_arm[1],
                pos_arm[2],
            ], dtype=np.float64)
            if np.all(np.isfinite(pos_world)):
                # Trasformazione della matrice di rotazione dal sistema del braccio a quello globale
                R_model_world = Rotation.from_euler('z', np.pi).as_matrix()
                R_world = R_model_world @ R06
                rpy = Rotation.from_matrix(R_world).as_euler('xyz', degrees=False).astype(np.float32)
                with self._lock:
                    self._racket_pos = pos_world.astype(np.float32)
                    if np.all(np.isfinite(rpy)):
                        self._racket_rpy = rpy
        except Exception:
            pass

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

    def get_reward_and_done(self) -> tuple[float, bool]:
        """
        Restituisce (reward, episode_done) dalla cache dell'ultimo step_sim.

        I valori sono già sincronizzati con i callback del SimulationManager:
        step_simulation() aspetta che handle_step_sim risponda solo dopo aver
        elaborato contact e posa dello step.
        """
        with self._lock:
            return self._last_reward, self._last_episode_done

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
            joint_action, _ = .inverse_ematics_pingpong(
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

        self._cmd_count += 1
        if self._cmd_count % 10 == 1:
            self.get_logger().info(
                f'[CMD #{self._cmd_count}] '
                f'target xyz=[{target_pose[0]:.3f} {target_pose[1]:.3f} {target_pose[2]:.3f}] '
                f'rpy=[{target_pose[3]:.3f} {target_pose[4]:.3f} {target_pose[5]:.3f}] '
                f'q={np.round(q_cmd, 3).tolist()}'
            )

        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def reset_episode(self):
        """
        Chiama il service reset_episode del SimulationManager e aspetta
        che la palla sia posizionata e la sim sia in pausa pronta a partire.
        """
        self.get_logger().info('[RESET] reset_episode chiamato.')

        with self._lock:
            self._episode_ready = False
            self._ball_received = False
            self._cmd_count = 0

        self._call_trigger(
            self._reset_episode_client,
            'reset_episode',
        )

        # Aspetta che il SimulationManager segnali che l'episodio è pronto
        # (palla posizionata + sim in pausa).
        self._wait_episode_ready(timeout=5.0)
        self.get_logger().info('[RESET] Episodio pronto, sim in pausa.')

    def start_episode(self):
        """
        Chiama il service start_episode (toglie la pausa alla simulazione)
        e aspetta che la palla inizi a essere pubblicata.

        Presuppone che reset_episode() sia già stato chiamato e completato.
        """
        self.get_logger().info('[START] start_episode chiamato.')

        with self._lock:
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
        services = [
            (self._reset_episode_client, 'reset_episode'),
            (self._start_episode_client, 'start_episode'),
            (self._step_sim_client, 'step_sim'),
        ]

        for client, name in services:
            if not client.wait_for_service(timeout_sec=timeout):
                raise RuntimeError(
                    f'Service {name} non disponibile dopo {timeout}s'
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
        """
        Avanza la simulazione di dt secondi.

        Chiama il service step_sim del SimulationManager, che:
          1. Fa avanzare Gazebo di n_steps.
          2. Aspetta internamente che contact + posa siano processati (FIFO).
          3. Risponde con reward e done già coerenti con lo step.

        Il risultato è messo in cache e letto da get_reward_and_done().
        """
        steps = max(1, int(dt / 0.002))
        req = StepSim.Request()
        req.n_steps = steps

        future = self._step_sim_client.call_async(req)

        deadline = time.time() + 10.0
        while rclpy.ok() and not future.done():
            if time.time() > deadline:
                raise RuntimeError('step_sim: timeout dopo 10s')
            time.sleep(0.001)

        result = future.result()
        if result is None:
            raise RuntimeError('step_sim: nessuna risposta')

        with self._lock:
            self._last_reward = float(result.reward)
            self._last_episode_done = bool(result.episode_done)

        if result.episode_done:
            self.get_logger().info(
                f'[STEP] episode_done=True reward={result.reward:+.4f}'
            )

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