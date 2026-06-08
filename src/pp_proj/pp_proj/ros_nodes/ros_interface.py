import time
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from tf2_msgs.msg import TFMessage
from pp_proj_interfaces.msg import StepInfo
from scipy.spatial.transform import Rotation
import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import *


RESET_EPISODE_WAIT_DEADLINE = 5.0
RESET_EPISODE_WAIT_POLLING_TIME = 0.001

# Timeout di sicurezza per step_simulation(): se il SimulationManager non pubblica
# entro questo tempo qualcosa e' andato storto (simulation bloccata, reset in corso, ecc.)
STEP_INFO_TIMEOUT = 1.0

def _wrap_pi_array(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return (q + np.pi) % (2.0 * np.pi) - np.pi


def _mujoco_to_gazebo_joints(q_mujoco: np.ndarray) -> np.ndarray:
    q = np.asarray(q_mujoco, dtype=np.float64).reshape(6)
    q_gazebo = np.array([
        q[0],
        -q[1],
        -q[2],
        -q[3],
        -q[4],
        q[5] - np.pi,
    ], dtype=np.float64)
    q_gazebo[:5] = _wrap_pi_array(q_gazebo[:5])
    return q_gazebo


def _gazebo_to_mujoco_joints(q_gazebo: np.ndarray) -> np.ndarray:
    q = np.asarray(q_gazebo, dtype=np.float64).reshape(6)
    q_mujoco = np.array([
        q[0],
        -q[1],
        -q[2],
        -q[3],
        -q[4],
        q[5] + np.pi,
    ], dtype=np.float64)
    q_mujoco[:5] = _wrap_pi_array(q_mujoco[:5])
    return q_mujoco


# Home del reset MuJoCo in ping_pong_env_v2.py. Questa è la coordinata che
# vede la policy in observation e ctrl.
MUJOCO_HOME_QPOS = np.array(
    [0.0, 0.5, -1.8, 0.0, 0.0, 0.0],
    dtype=np.float64,
)

# Target equivalente da pubblicare ai controller Gazebo/SDF.
GAZEBO_HOME_QPOS = _mujoco_to_gazebo_joints(MUJOCO_HOME_QPOS)

# Limiti usati dal training MuJoCo joint mode per clip dei target ctrl.
# z_wrist in Gazebo usa il ramo continuo q_gz = q_mj - pi per evitare
# salti di comando attorno a ±pi.
MUJOCO_JOINT_LOW = np.array([-3.14, -3.14, -3.14, -1.6, -1.6, -1.6], dtype=np.float64)
MUJOCO_JOINT_HIGH = np.array([3.14, 3.14, 3.14, 1.6, 1.6, 1.6], dtype=np.float64)
GAZEBO_JOINT_LOW = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES], dtype=np.float64)
GAZEBO_JOINT_HIGH = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES], dtype=np.float64)

# Dopo episode_ready aspettiamo almeno un JointState fresco: serve per riallineare
# _cmd_joints allo stato fisico reale DOPO il settle a HOME.
POST_READY_JOINT_WAIT_TIMEOUT = 0.5
POST_READY_INITIAL_VEL_WAIT_TIMEOUT = 0.5
POST_READY_BALL_POSE_WAIT_TIMEOUT = 0.5
RESET_HOME_TOL = np.array(
    [0.10, 0.10, 0.10, 0.20, 0.20, 0.20],
    dtype=np.float64,
)

# Per allineamento con MuJoCo cartesian:
# in ping_pong_env.py, dopo il primo contatto racchetta-palla, _apply_action()
# non viene piu' chiamata. Qui replichiamo lo stesso comportamento: dopo
# /simulation_manager/racket_hit=True manteniamo l'ultimo comando joint.
FREEZE_AFTER_RACKET_HIT = True


class RosInterface(Node):

    def __init__(self):
        super().__init__('rl_gazebo_interface')

        # ============================================================
        # Lock per accesso sicuro da callback ROS + env Gym
        # ============================================================
        self._lock = threading.Lock()

        # ============================================================
        # Publishers: joint commands to Gazebo
        # ============================================================
        self.joint_cmd_pubs = [
            self.create_publisher(
                Float64,
                f'/ros_interface/cmd/{name}',
                qos_reliable,
            )
            for name in JOINT_NAMES
        ]

        # ============================================================
        # Subscribers
        # ============================================================
        self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_best_effort,
        )

        self.create_subscription(
            TFMessage,
            '/world/ping_pong_world/dynamic_pose/info',
            self._racket_cb,
            qos_best_effort,
        )

        self.create_subscription(
            Bool,
            '/simulation_manager/episode_ready',
            self._episode_ready_cb,
            qos_reliable,
        )

        # Pubblicato dal SimulationManager corretto.
        # True dal primo contatto valido palla-racchetta in poi.
        self.create_subscription(
            Bool,
            '/simulation_manager/racket_hit',
            self._racket_hit_cb,
            qos_reliable,
        )

        self.create_subscription(
            StepInfo,
            '/simulation_manager/step_info',
            self._step_info_cb,
            qos_reliable,
        )

        self.create_subscription(
            TwistStamped,
            '/simulation_manager/initial_ball_twist',
            self._initial_ball_twist_cb,
            qos_reliable,
        )
        self.create_subscription(
            PoseStamped,
            '/simulation_manager/initial_ball_pose',
            self._initial_ball_pose_cb,
            qos_reliable,
        )

        self.create_subscription(
            JointState,
            '/arm/joint_state',
            self._joint_state_cb,
            qos_best_effort,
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
        # ============================================================
        # Internal variables
        # ============================================================
        self._ball_pos = np.zeros(3, dtype=np.float32)
        self._racket_pos = np.zeros(3, dtype=np.float32)
        self._racket_rpy = np.zeros(3, dtype=np.float32)

        self._ball_vel = np.zeros(3, dtype=np.float32)
        self._racket_vel = np.zeros(3, dtype=np.float32)
        self._racket_angvel = np.zeros(3, dtype=np.float32)

        self._ball_prev_pos: np.ndarray | None = None
        self._ball_prev_time: float | None = None
        self._initial_ball_pos = np.zeros(3, dtype=np.float32)
        self._initial_ball_pos_seq = 0
        self._initial_ball_vel = np.zeros(3, dtype=np.float32)
        self._initial_ball_vel_seq = 0
        self._ball_pose_seq = 0
        self._racket_prev_pos: np.ndarray | None = None
        self._racket_prev_rpy: np.ndarray | None = None
        self._racket_prev_time: float | None = None
        self._sim_time: float | None = None

        # Posizioni joint reali da Gazebo (/arm/joint_state)
        self._actual_joints = GAZEBO_HOME_QPOS.astype(np.float32).copy()
        self._actual_joints_received = False
        self._joint_state_seq = 0

        # Ultimo comando joint in coordinate MuJoCo/policy; viene convertito
        # in coordinate Gazebo solo al momento della pubblicazione.
        self._cmd_joints = MUJOCO_HOME_QPOS.copy()
        self._last_sent_joints = MUJOCO_HOME_QPOS.astype(np.float32).copy()

        self._episode_ready = False
        self._episode_started = False
        self._racket_hit = False
        self._freeze_log_printed = False

        self._last_reward: float = 0.0
        self._last_episode_done: bool = False
        self._last_termination_reason: str = ''
        self._step_info_event = threading.Event()

    # ============================================================
    # Callbacks
    # ============================================================

    def _ball_cb(self, msg: PoseStamped):
        """Aggiorna posizione pallina e stima velocita' usando il timestamp del messaggio."""
        ball_pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(f'Ball Pose invalid: {ball_pos}.')
            return

        stamp_time = self._stamp_to_sec(msg.header.stamp)
        now = stamp_time
        if now is None:
            now = self.get_clock().now().nanoseconds * 1e-9

        with self._lock:
            if self._ball_prev_pos is not None and self._ball_prev_time is not None:
                dt = now - self._ball_prev_time
                if 1e-4 < dt < 0.5:
                    vel = (ball_pos - self._ball_prev_pos) / dt
                    if np.all(np.isfinite(vel)):
                        self._ball_vel = (0.8 * vel + 0.2 * self._ball_vel).astype(np.float32)

            self._ball_pos = ball_pos.astype(np.float32)
            self._ball_prev_pos = ball_pos.copy()
            self._ball_prev_time = now
            self._ball_pose_seq += 1
            if stamp_time is not None:
                self._sim_time = stamp_time

    def _racket_cb(self, msg: TFMessage):
        """Estrae la posa di racket_link e stima velocita' lineare/angolare."""
        if not msg.transforms:
            return

        tf = next(
            (candidate for candidate in msg.transforms
             if getattr(candidate, 'child_frame_id', '').endswith('racket_link')),
            msg.transforms[-1],
        )

        t = tf.transform.translation
        r = tf.transform.rotation

        # Il topic /world/.../dynamic_pose/info, per i link del modello incluso,
        # sta arrivando nel MODEL frame del manipulator_model.
        # Lo si vede perché a HOME la racchetta viene letta circa x=1.36,
        # mentre in world frame, con il robot incluso a x=1.60 e yaw=pi,
        # dovrebbe stare circa x=1.60 - 1.36 = 0.24.
        #
        # Quindi qui convertiamo MODEL -> WORLD prima di dare la posa al modello RL
        # e prima di usarla come target per la IK.
        racket_pos_model = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat_model = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)

        if not np.all(np.isfinite(racket_pos_model)):
            return
        if not np.all(np.isfinite(quat_model)) or np.linalg.norm(quat_model) < 1e-8:
            return

        R_model_world = Rotation.from_matrix(np.asarray(ROBOT_BASE_ROTATION, dtype=np.float64))
        base_t = np.array([ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z], dtype=np.float64)

        R_racket_model = Rotation.from_quat(quat_model)

        racket_pos = base_t + R_model_world.as_matrix() @ racket_pos_model
        racket_rpy = (R_model_world * R_racket_model).as_euler('xyz', degrees=False)

        stamp_time = self._stamp_to_sec(tf.header.stamp)
        now = stamp_time
        if now is None:
            now = self.get_clock().now().nanoseconds * 1e-9

        with self._lock:
            if (
                self._racket_prev_pos is not None
                and self._racket_prev_rpy is not None
                and self._racket_prev_time is not None
            ):
                dt = now - self._racket_prev_time
                if 1e-4 < dt < 0.5:
                    vel = (racket_pos - self._racket_prev_pos) / dt
                    drpy = racket_rpy - self._racket_prev_rpy
                    drpy = (drpy + np.pi) % (2.0 * np.pi) - np.pi
                    angvel = drpy / dt
                    if np.all(np.isfinite(vel)):
                        self._racket_vel = (0.8 * vel + 0.2 * self._racket_vel).astype(np.float32)
                    if np.all(np.isfinite(angvel)):
                        self._racket_angvel = (0.8 * angvel + 0.2 * self._racket_angvel).astype(np.float32)

            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)
            self._racket_prev_pos = racket_pos.copy()
            self._racket_prev_rpy = racket_rpy.copy()
            self._racket_prev_time = now
            if stamp_time is not None:
                self._sim_time = stamp_time

    def _episode_ready_cb(self, msg: Bool):
        with self._lock:
            self._episode_ready = bool(msg.data)

    def _racket_hit_cb(self, msg: Bool):
        with self._lock:
            prev = self._racket_hit
            self._racket_hit = bool(msg.data)
            if not self._racket_hit:
                self._freeze_log_printed = False

        if self._racket_hit and not prev:
            self.get_logger().info('racket_hit=True: da ora mantengo ultimo comando joint.')

    def _step_info_cb(self, msg: StepInfo):
        with self._lock:
            self._last_reward = float(msg.reward)
            self._last_episode_done = bool(msg.episode_done)
            self._last_termination_reason = msg.message if msg.episode_done else ''
        self._step_info_event.set()

    def _initial_ball_twist_cb(self, msg: TwistStamped):
        vel = np.array(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(vel)):
            return

        with self._lock:
            self._initial_ball_vel = vel
            self._initial_ball_vel_seq += 1

    def _initial_ball_pose_cb(self, msg: PoseStamped):
        pos = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z],
            dtype=np.float32,
        )
        if not np.all(np.isfinite(pos)):
            return

        stamp_time = self._stamp_to_sec(msg.header.stamp)
        with self._lock:
            self._initial_ball_pos = pos
            self._initial_ball_pos_seq += 1
            self._ball_pos = pos.copy()
            self._ball_prev_pos = pos.astype(np.float64)
            self._ball_prev_time = stamp_time
            if stamp_time is not None:
                self._sim_time = stamp_time

    def _joint_state_cb(self, msg: JointState):
        """
        Legge i joint reali da Gazebo nell'ordine JOINT_NAMES.
        Non azzera i joint mancanti: parte dall'ultimo vettore valido e aggiorna
        solo i nomi presenti nel messaggio.
        """
        if not msg.name or not msg.position:
            return

        name_to_idx = {name: i for i, name in enumerate(JOINT_NAMES)}
        seen = set()

        with self._lock:
            joints = self._actual_joints.astype(np.float64).copy()

            for name, pos in zip(msg.name, msg.position):
                short = name.split('::')[-1]
                idx = name_to_idx.get(short)
                if idx is None:
                    continue

                value = float(pos)
                if not np.isfinite(value):
                    continue

                joints[idx] = value
                seen.add(idx)

            if not seen:
                return

            joints = self._clip_gazebo_joints(joints).astype(np.float32)
            self._actual_joints = joints
            self._joint_state_seq += 1

            # Diventa True solo quando almeno un messaggio contiene tutti i joint.
            # Evita di considerare valido un vettore parziale pieno di default.
            if len(seen) == len(JOINT_NAMES):
                self._actual_joints_received = True

    # ============================================================
    # API exposed to inference loop
    # ============================================================

    def get_full_state(self, *, include_joints: bool = False) -> np.ndarray:
        """
        Returns observation matching MuJoCo training format (raw units):
            [ball_pos(3), ball_vel(3), racket_pos(3), racket_rpy(3), racket_vel(3), racket_angvel(3)]
            + [joint_pos(6)] when include_joints=True.
        """
        with self._lock:
            parts = [
                self._ball_pos.copy(),
                self._ball_vel.copy(),
                self._racket_pos.copy(),
                self._racket_rpy.copy(),
                self._racket_vel.copy(),
                self._racket_angvel.copy(),
            ]
            if include_joints:
                parts.append(self._last_sent_joints.astype(np.float32))
            return np.concatenate(parts).astype(np.float32)

    def get_actual_joints(self) -> tuple[np.ndarray, bool]:
        with self._lock:
            return (
                _gazebo_to_mujoco_joints(self._actual_joints).astype(np.float32),
                self._actual_joints_received,
            )

    def get_last_sent_joints(self) -> np.ndarray:
        with self._lock:
            return self._last_sent_joints.copy()

    def get_reward_and_done(self) -> tuple[float, bool]:
        with self._lock:
            return self._last_reward, self._last_episode_done

    def get_racket_hit(self) -> bool:
        """True dopo il primo contatto palla-racchetta dell'episodio corrente."""
        with self._lock:
            return bool(self._racket_hit)

    def get_sim_time(self) -> float:
        """Ultimo timestamp di simulazione letto dai topic Gazebo/ROS."""
        with self._lock:
            if self._sim_time is None:
                return float("nan")
            return float(self._sim_time)

    def send_command(self, target_pose: np.ndarray):
        """
        Converte la posa racchetta desiderata in joint command via IK + rate limiting.

        Se FREEZE_AFTER_RACKET_HIT=True e il SimulationManager ha pubblicato
        racket_hit=True, repubblica l'ultimo comando invece di inseguire nuovi target.
        Questo replica il comportamento MuJoCo cartesian, dove dopo il primo contatto
        _apply_action() non viene piu' chiamata.
        """
        with self._lock:
            freeze_now = FREEZE_AFTER_RACKET_HIT and self._racket_hit
            last_cmd = self._last_sent_joints.astype(np.float64).copy()
            last_cmd_gazebo = _mujoco_to_gazebo_joints(last_cmd)
            if freeze_now and not self._freeze_log_printed:
                self._freeze_log_printed = True
                should_log_freeze = True
            else:
                should_log_freeze = False

        if freeze_now:
            if should_log_freeze:
                self.get_logger().info('send_command: freeze post-hit attivo, mantengo ultimo comando.')
            self._publish_joint_command(last_cmd_gazebo)
            return

        target_pose = np.asarray(target_pose, dtype=np.float64).reshape(6)

        if not np.all(np.isfinite(target_pose)):
            self.get_logger().warning(f'Target pose invalid: {target_pose}. Command ignored.')
            return

        try:
            joint_action, _ = kin.inverse_kinematics_pingpong(
                target_pose[:3],
                target_pose[3:],
            )
        except Exception as exc:
            self.get_logger().warning(
                f'IK failed for target_pose={target_pose}: {exc}. Command ignored.'
            )
            return

        ik_joints = np.asarray(joint_action, dtype=np.float64).reshape(len(JOINT_NAMES))
        if not np.all(np.isfinite(ik_joints)):
            self.get_logger().warning(f'IK returned invalid joints: {ik_joints}. Command ignored.')
            return

        with self._lock:
            ref = _mujoco_to_gazebo_joints(self._cmd_joints.astype(np.float64).copy())
            ik_joints = self._closest_equivalent_joints(ik_joints, ref)
            q_cmd_gazebo = self._clip_gazebo_joints(ik_joints).astype(np.float64)
            q_cmd_mujoco = self._clip_mujoco_joints(_gazebo_to_mujoco_joints(q_cmd_gazebo))
            self._cmd_joints = q_cmd_mujoco.copy()
            self._last_sent_joints = q_cmd_mujoco.astype(np.float32)

        self._publish_joint_command(q_cmd_gazebo)
        return q_cmd_mujoco.astype(np.float32)

    def apply_joint_delta(self, action: np.ndarray, *, delta_bound: float = 0.2) -> np.ndarray:
        """
        Applica action_mode="joints" come MuJoCo:
            ctrl = clip(ctrl + action * JOINTS_DELTA_BOUND, JOINT_LOW, JOINT_HIGH)
        """
        with self._lock:
            freeze_now = FREEZE_AFTER_RACKET_HIT and self._racket_hit
            q_ref = self._cmd_joints.astype(np.float64).copy()
            last_cmd = self._last_sent_joints.astype(np.float64).copy()
            last_cmd_gazebo = _mujoco_to_gazebo_joints(last_cmd)
            if freeze_now and not self._freeze_log_printed:
                self._freeze_log_printed = True
                should_log_freeze = True
            else:
                should_log_freeze = False

        if freeze_now:
            if should_log_freeze:
                self.get_logger().info('apply_joint_delta: freeze post-hit attivo, mantengo ultimo comando.')
            self._publish_joint_command(last_cmd_gazebo)
            return last_cmd.astype(np.float32)

        action = np.asarray(action, dtype=np.float64).reshape(len(JOINT_NAMES))
        if not np.all(np.isfinite(action)):
            self.get_logger().warning(f'Joint action invalid: {action}. Command ignored.')
            return last_cmd.astype(np.float32)

        delta = np.clip(action, -1.0, 1.0) * float(delta_bound)
        q_cmd = self._clip_mujoco_joints(q_ref + delta).astype(np.float64)
        q_cmd_gazebo = self._clip_gazebo_joints(_mujoco_to_gazebo_joints(q_cmd))

        with self._lock:
            self._cmd_joints = q_cmd.copy()
            self._last_sent_joints = q_cmd.astype(np.float32)

        self._publish_joint_command(q_cmd_gazebo)
        return q_cmd.astype(np.float32)

    def reset_episode(self):
        """
        Chiama /simulation_manager/reset_episode, aspetta episode_ready e poi
        riallinea _cmd_joints ai joint reali post-HOME.
        """
        with self._lock:
            self._episode_ready = False
            self._racket_hit = False
            self._freeze_log_printed = False
            self._last_reward = 0.0
            self._last_episode_done = False
            self._last_termination_reason = ''
            start_joint_seq = self._joint_state_seq
            start_initial_ball_pos_seq = self._initial_ball_pos_seq
            start_initial_ball_vel_seq = self._initial_ball_vel_seq
            self._episode_started = False
            self._reset_velocity_estimators_locked()

        self._step_info_event.clear()

        self._call_trigger_service(
            self._reset_episode_client,
            'reset_episode',
            timeout=15.0,
        )

        self._wait_for_episode_ready(timeout=RESET_EPISODE_WAIT_DEADLINE)

        initial_pos, initial_pos_ok = self._wait_for_initial_ball_pose(
            min_seq=start_initial_ball_pos_seq,
            timeout=POST_READY_INITIAL_VEL_WAIT_TIMEOUT,
        )
        initial_vel, initial_vel_ok = self._wait_for_initial_ball_velocity(
            min_seq=start_initial_ball_vel_seq,
            timeout=POST_READY_INITIAL_VEL_WAIT_TIMEOUT,
        )
        if not initial_pos_ok:
            ball_pos_ok = self._wait_for_fresh_ball_pose(
                min_seq=0,
                timeout=POST_READY_BALL_POSE_WAIT_TIMEOUT,
            )
            self.get_logger().warning(
                'reset_episode: posa iniziale pallina non ricevuta dal manager; '
                f'fallback su ultimo campione Gazebo (fresh={ball_pos_ok}).'
            )

        # Dopo episode_ready il braccio dovrebbe essere a HOME. Aspettiamo un
        # JointState fresco, cosi' _cmd_joints parte dallo stato reale e non da
        # quello di fine episodio precedente.
        q_actual, ok = self._wait_for_fresh_actual_joints(
            min_seq=start_joint_seq,
            timeout=POST_READY_JOINT_WAIT_TIMEOUT,
        )

        if not ok:
            q_actual, ok = self.get_actual_joints()

        if not ok:
            raise RuntimeError('reset_episode: nessun JointState valido dopo episode_ready.')

        q_actual = q_actual.astype(np.float64)
        home_err = _wrap_pi_array(q_actual - MUJOCO_HOME_QPOS)
        arm_err = float(np.max(np.abs(home_err[:3])))
        wrist_err = float(np.max(np.abs(home_err[3:])))
        if not np.all(np.abs(home_err) <= RESET_HOME_TOL):
            raise RuntimeError(
                'reset_episode: robot non allineato a HOME MuJoCo '
                f'(actual={np.round(q_actual, 4).tolist()}, '
                f'err={np.round(home_err, 4).tolist()}, '
                f'arm_err={arm_err:.4f}, wrist_err={wrist_err:.4f}, '
                f'tol={np.round(RESET_HOME_TOL, 3).tolist()}).'
            )

        q0 = q_actual.copy()

        with self._lock:
            ball_pos0 = (
                initial_pos.astype(np.float64).copy()
                if initial_pos_ok
                else self._ball_pos.astype(np.float64).copy()
            )
            ball_time0 = self._sim_time
            q0 = self._clip_mujoco_joints(q0).astype(np.float64)
            self._cmd_joints = q0.copy()
            self._last_sent_joints = q0.astype(np.float32)
            self._reset_velocity_estimators_locked()
            if np.all(np.isfinite(ball_pos0)) and ball_time0 is not None:
                self._ball_prev_pos = ball_pos0
                self._ball_prev_time = float(ball_time0)
                self._sim_time = float(ball_time0)
            if initial_vel_ok:
                self._ball_vel = initial_vel.astype(np.float32)
            self._episode_started = False

        self.get_logger().info(
            'reset_episode: cmd_joints_mujoco aligned to actual '
            f'actual_joints_mujoco={np.round(q_actual, 4).tolist()} '
            f'home_err={np.round(home_err, 4).tolist()} '
            f'initial_ball_pos={np.round(ball_pos0, 4).tolist() if initial_pos_ok else "fallback"} '
            f'initial_ball_vel={np.round(initial_vel, 4).tolist() if initial_vel_ok else "missing"}'
        )

    def step_simulation(self, dt: float):
        """
        Real-time mode: la simulazione resta libera come un robot reale.
        Qui aspettiamo solo il prossimo tick reward/done del SimulationManager.
        """
        self._step_info_event.clear()
        self._start_episode_if_needed()
        timeout = max(dt * 5.0, STEP_INFO_TIMEOUT)
        if not self._step_info_event.wait(timeout=timeout):
            self.get_logger().warning(
                f'step_simulation: nessun StepInfo real-time ricevuto entro {timeout:.2f}s.'
            )

    def wait_for_simulation_manager(self, timeout: float = 60.0):
        if not self._reset_episode_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'Service reset_episode not available after {timeout}s')
        if not self._start_episode_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'Service start_episode not available after {timeout}s')
        return True

    # ============================================================
    # Utility methods
    # ============================================================

    def _wait_for_episode_ready(self, timeout: float):
        deadline = time.time() + timeout
        while True:
            with self._lock:
                episode_ready = self._episode_ready

            if episode_ready:
                return

            if time.time() > deadline:
                raise RuntimeError('Timeout: episode not ready after reset_episode')

            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

    def _wait_for_fresh_actual_joints(self, min_seq: int, timeout: float) -> tuple[np.ndarray, bool]:
        deadline = time.time() + timeout
        while time.time() <= deadline:
            with self._lock:
                if self._actual_joints_received and self._joint_state_seq > min_seq:
                    return (
                        _gazebo_to_mujoco_joints(self._actual_joints).astype(np.float32),
                        True,
                    )
            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

        with self._lock:
            return (
                _gazebo_to_mujoco_joints(self._actual_joints).astype(np.float32),
                self._actual_joints_received,
            )

    def _wait_for_initial_ball_velocity(self, min_seq: int, timeout: float) -> tuple[np.ndarray, bool]:
        deadline = time.time() + timeout
        while time.time() <= deadline:
            with self._lock:
                if self._initial_ball_vel_seq > min_seq:
                    return self._initial_ball_vel.copy(), True
            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

        with self._lock:
            return self._initial_ball_vel.copy(), self._initial_ball_vel_seq > min_seq

    def _wait_for_initial_ball_pose(self, min_seq: int, timeout: float) -> tuple[np.ndarray, bool]:
        deadline = time.time() + timeout
        while time.time() <= deadline:
            with self._lock:
                if self._initial_ball_pos_seq > min_seq:
                    return self._initial_ball_pos.copy(), True
            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

        with self._lock:
            return self._initial_ball_pos.copy(), self._initial_ball_pos_seq > min_seq

    def _wait_for_fresh_ball_pose(self, min_seq: int, timeout: float) -> bool:
        deadline = time.time() + timeout
        while time.time() <= deadline:
            with self._lock:
                if self._ball_pose_seq > min_seq:
                    return True
            time.sleep(RESET_EPISODE_WAIT_POLLING_TIME)

        with self._lock:
            return self._ball_pose_seq > min_seq

    def _reset_velocity_estimators_locked(self):
        self._ball_prev_pos = None
        self._ball_prev_time = None
        self._ball_vel = np.zeros(3, dtype=np.float32)
        self._sim_time = None

        self._racket_prev_pos = None
        self._racket_prev_rpy = None
        self._racket_prev_time = None
        self._racket_vel = np.zeros(3, dtype=np.float32)
        self._racket_angvel = np.zeros(3, dtype=np.float32)

    def _call_trigger_service(self, client, name: str, timeout: float = 1.0):
        """Blocking Trigger service call. Richiede che RosInterface venga spin-nato in un altro thread."""
        if not client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError(f'Service {name} not available after {timeout}s')

        future = client.call_async(Trigger.Request())
        deadline = time.time() + timeout

        while not future.done():
            if time.time() > deadline:
                raise RuntimeError(f'Service {name}: timeout dopo {timeout}s')
            time.sleep(0.01)

        result = future.result()
        if result is None:
            raise RuntimeError(f'Service {name} fallito: nessuna risposta')
        if not result.success:
            raise RuntimeError(f'Service {name} fallito: {result.message}')

        return result

    def _start_episode_if_needed(self):
        with self._lock:
            if self._episode_started:
                return

        self._call_trigger_service(
            self._start_episode_client,
            'start_episode',
            timeout=2.0,
        )

        with self._lock:
            self._episode_started = True

    def _publish_joint_command(self, q_cmd: np.ndarray):
        q_cmd = np.asarray(q_cmd, dtype=np.float64).reshape(len(JOINT_NAMES))
        for i, pub in enumerate(self.joint_cmd_pubs):
            msg = Float64()
            msg.data = float(q_cmd[i])
            pub.publish(msg)

    def _clip_mujoco_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, MUJOCO_JOINT_LOW, MUJOCO_JOINT_HIGH).astype(np.float32)

    def _clip_gazebo_joints(self, q: np.ndarray) -> np.ndarray:
        return np.clip(q, GAZEBO_JOINT_LOW, GAZEBO_JOINT_HIGH).astype(np.float32)

    def _closest_equivalent_joints(self, q: np.ndarray, ref: np.ndarray) -> np.ndarray:
        """
        Evita salti IK numerici quando un giunto ha range circa 2*pi o maggiore.
        Se l'equivalente q + 2*pi*k piu' vicino a ref resta nei limiti, lo usa.
        Altrimenti lascia q invariato.
        """
        q = np.asarray(q, dtype=np.float64).copy()
        ref = np.asarray(ref, dtype=np.float64).copy()

        q_min = GAZEBO_JOINT_LOW
        q_max = GAZEBO_JOINT_HIGH

        for i in range(len(JOINT_NAMES)):
            if q_max[i] - q_min[i] < (2.0 * np.pi - 0.05):
                continue

            candidate = ref[i] + ((q[i] - ref[i] + np.pi) % (2.0 * np.pi) - np.pi)
            if q_min[i] - 1e-6 <= candidate <= q_max[i] + 1e-6:
                q[i] = candidate

        return q

    @staticmethod
    def _stamp_to_sec(stamp) -> float | None:
        sec = float(stamp.sec) + float(stamp.nanosec) * 1e-9
        if sec <= 0.0:
            return None
        return sec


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
