from enum import Enum
import threading
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import Bool
from geometry_msgs.msg import Pose, Twist, PoseStamped
from tf2_msgs.msg import TFMessage
from ros_gz_interfaces.msg import Contacts
from ros_gz_interfaces.srv import ControlWorld
from pp_proj_interfaces.srv import SetBallState, StepSim
from std_srvs.srv import Trigger
import pp_proj.ros_nodes.ballistic_generator as bg
from pp_proj.ros_nodes.referee import PingPongReferee

from scipy.spatial.transform import Rotation

from pp_proj.launch.config import *

class SimulationPhase(Enum):
    IDLE = 1
    RESETTING = 2
    STARTING = 3
    ACTIVE = 4
    DONE = 5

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

        self._shot_count = 0
        self._ep_step_count = 0
        self.phase = SimulationPhase.IDLE
        
        # Stato arbitro (ha_rimbalzato, colpo_valido, reward terminale, ecc.)
        self._referee = PingPongReferee(self.get_logger())

        # Stato richiesto al reset corrente.
        self.expected_p0 = None
        self.expected_v0 = None
        self.expected_p_target = None

        # Protezione contro doppie terminazioni e transizioni concorrenti.
        self._terminate_lock = threading.Lock()
        self._lock = threading.Lock()

        # Pose con sim-time <= questa soglia sono vecchie.
        self._reset_ball_time_threshold = 0.0


        # ============================================================
        # Stato racchetta
        # ============================================================
        self._racket_pos = None
        self._racket_rpy = None
        self._prev_racket_pos = None
        self._prev_racket_time = None

        # ============================================================
        # Stato pallina
        # ============================================================
        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)

        self._prev_ball_pos = None
        self._ball_time = None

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
        # Publishers:
        #  - episode_ready (to RosInterface)
        # ============================================================
        self._episode_ready_pub = self.create_publisher(
            Bool,
            '/simulation_manager/episode_ready',
            qos_reliable,
        )

        # ============================================================
        # Subscribers:
        #  - contacts (from Gazebo)
        #  - ball pose (from Gazebo)
        #  - racket pose (from Gazebo)
        # ============================================================

        self.ball_contacts_sub = self.create_subscription(
            Contacts,
            '/ball/contacts',
            self._contacts_cb,
            qos_reliable,
            callback_group=self._cb_group_state,
        )

        self.ball_pose_sub = self.create_subscription(
            PoseStamped,
            '/model/ping_pong_ball/pose',
            self._ball_cb,
            qos_best_effort,
            callback_group=self._cb_group_state,
        )

        self.create_subscription(
            TFMessage,
            '/world/ping_pong_world/dynamic_pose/info',
            self._racket_cb,
            qos_best_effort,
        )

        # ============================================================
        # Service clients to Gazebo:
        #  - SetBallState
        #  - ControlWorld
        # ============================================================
        self.set_ball_state_client = self.create_client(
            SetBallState,
            '/ball/set_state',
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
            self._reset_episode_handler,
            callback_group=self._cb_group,
        )

        self.step_sim_srv = self.create_service(
            StepSim,
            '/simulation_manager/step_sim',
            self._step_sim_handler,
            callback_group=self._cb_group,
        )

        # ====== END OF INIT ============================================================

    # ================================================================
    # Callback:
    #  - ball pose
    #  - racket pose
    #  - contacts
    # ================================================================

    def _ball_cb(self, msg: PoseStamped):

        now = self._stamp_to_sec(msg.header.stamp)

        if now <= self._reset_ball_time_threshold:
            return

        ball_pos = np.array(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            dtype=np.float64,
        )
        
        if not np.all(np.isfinite(ball_pos)):
            self.get_logger().warning(f'Ball Pose invalid: {ball_pos}.')
            return
        
        prev_ball_pos = self._ball_pos
        prev_ball_time = self._ball_time

        if prev_ball_pos is not None and prev_ball_time is not None:
            dt = now - prev_ball_time

            if dt > 1e-6:
                vel = (ball_pos - prev_ball_pos) / dt

                if np.all(np.isfinite(vel)):
                    self._ball_vel = vel

        is_first_pose = self._ball_pos is None
        self._ball_pos = ball_pos
        self._ball_time = now

        with self._terminate_lock:
            if self.phase == SimulationPhase.STARTING:
                self.phase = SimulationPhase.ACTIVE

        if (is_first_pose
                and self.phase == SimulationPhase.STARTING
                and self.expected_p0 is not None):
            delta = ball_pos - self.expected_p0
            self.get_logger().info(
                f'Posizione iniziale: actual={np.round(ball_pos, 3).tolist()} '
                f'p0={np.round(self.expected_p0, 3).tolist()} '
                f'delta=[dx={delta[0]:+.3f} dy={delta[1]:+.3f} dz={delta[2]:+.3f}] '
                f'dist={np.linalg.norm(delta):.3f}m'
            )

    def _racket_cb(self, msg: TFMessage):
        """Extracts racket_link pose from the world dynamic_pose/info TFMessage.
        racket_link is always the last transform (child_frame_id is empty in this topic).
        """
        if not msg.transforms:
            return
        tf = msg.transforms[-1]
        t = tf.transform.translation
        r = tf.transform.rotation
        racket_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        quat = np.array([r.x, r.y, r.z, r.w], dtype=np.float64)
        if not np.all(np.isfinite(racket_pos)):
            return
        if not np.all(np.isfinite(quat)) or np.linalg.norm(quat) < 1e-8:
            return
        racket_rpy = Rotation.from_quat(quat).as_euler('xyz', degrees=False)

        now = self._ball_time
        if (self._prev_racket_pos is not None
                and self._prev_racket_time is not None
                and now is not None):
            dt = now - self._prev_racket_time
            if dt > 1e-6:
                vel = (racket_pos - self._prev_racket_pos) / dt
                if np.all(np.isfinite(vel)):
                    self._racket_vel = vel

        self._prev_racket_pos = racket_pos
        self._prev_racket_time = now

        with self._lock:
            self._racket_pos = racket_pos.astype(np.float32)
            self._racket_rpy = racket_rpy.astype(np.float32)

    def _contacts_cb(self, msg: Contacts):
        if self.phase != SimulationPhase.ACTIVE:
            return
        
        done, reason, reward = self._referee.process_contacts(msg.contacts)
        if done:
            self.phase = SimulationPhase.DONE
            self.get_logger().info(
                f'[EP END shot={self._shot_count} step={self._ep_step_count}] '
                f'{reason} | '
                f'bounced={self._referee.has_bounced} hit={self._referee.racket_hit} '
                f'reward={reward:+.2f}'
            )

    # ================================================================
    # Service handlers:
    #  - reset_episode
    #  - step_sim
    # ================================================================

    async def _reset_episode_handler(self, _request, response):
        """
        Reset:
          1. mette Gazebo in pausa;
          2. azzera lo stato interno;
          3. genera p0 e v0;
          4. chiama il plugin SetBallState;
          5. fa pochi step per applicare il comando;
          6. pubblica episode_ready.
        """
        if self.phase == SimulationPhase.RESETTING:
            response.success = False
            response.message = 'Reset già in corso.'
            return response

        self.get_logger().info('handle_reset_episode: reset in corso.')

        self.phase = SimulationPhase.RESETTING

        # Cattura l'ultimo sim-time valido prima di pulire lo stato.
        # Le pose con timestamp <= questa soglia sono considerate vecchie.
        self._reset_ball_time_threshold = (
            self._ball_time if self._ball_time is not None else 0.0
        )

        self._referee.reset()

        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._ball_time = None

        self._racket_vel = np.zeros(3, dtype=np.float64)
        self._prev_racket_pos = None
        self._prev_racket_time = None

        p0 = bg.sample_initial_ball_position()
        p_target = bg.sample_target_point_near_robot()
        flight_time = bg.sample_flight_time()
        v0 = bg.compute_ballistic_velocity(p0, p_target, flight_time)

        self.expected_p0 = p0.copy()
        self.expected_v0 = v0.copy()
        self.expected_p_target = p_target.copy()
        self._referee.expected_p_target = p_target.copy()
        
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
            ok = False

        if not resp.success:
            self.get_logger().error(f'set_ball_state fallito: {resp.message}')
            ok = False

        self.get_logger().info(f'set_ball_state OK: {resp.message}')
        ok = True

        if not ok:
            self.phase = SimulationPhase.IDLE
            response.success = False
            response.message = 'reset_episode fallito: set_ball_state non riuscito.'
            return response

        # Fa avanzare Gazebo di pochi step mentre resta controllato.
        # Serve per far eseguire il comando al plugin prima di dire "ready".
        await self._step_sim_async(POST_RESET_SETTLE_STEPS)

        self._ball_pos = None
        self._ball_vel = np.zeros(3, dtype=np.float64)
        self._prev_ball_pos = None
        self._ball_time = None

        self.phase = SimulationPhase.STARTING
        self._shot_count += 1
        self._ep_step_count = 0

        self.get_logger().info(
            f'[EP START shot={self._shot_count}] '
            f'p0={np.round(self.expected_p0, 3).tolist()} '
            f'v0={np.round(self.expected_v0, 3).tolist()}'
        )

        ready_msg = Bool()
        ready_msg.data = True
        self._episode_ready_pub.publish(ready_msg)

        response.success = True
        response.message = 'Episodio avviato.'
        return response
    

    async def _step_sim_handler(self, request, response):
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
        prev_ball_time = self._ball_time

        await self._step_sim_async(n_steps)

        # Attendi che la posa del ball si aggiorni: significa che tutti i
        # contact dello stesso batch (processati prima, stesso gruppo FIFO)
        # sono già stati elaborati.
        for _ in range(500):
            time.sleep(0.001)
            if self._ball_time != prev_ball_time or self.phase != SimulationPhase.ACTIVE:
                break

        done, reward = self._referee.get_reward(self._ball_pos, self._ball_vel,
                                                      self._racket_pos, self._racket_vel,
                                                      phase_active=(self.phase == SimulationPhase.ACTIVE))

        response.reward = reward
        response.episode_done = done
        response.success = True
        response.message = ''

        if self._ep_step_count % 5 == 0 or response.episode_done:
            ball_str = (np.round(self._ball_pos, 3).tolist()
                        if self._ball_pos is not None else 'N/A')
            vel_str = (np.round(self._ball_vel, 3).tolist()
                       if self._ball_vel is not None else 'N/A')
            racket_str = (np.round(self._racket_pos, 3).tolist()
                          if self._racket_pos is not None else 'N/A')
            self.get_logger().info(
                f'[S{self._shot_count} step da sim={self._ep_step_count:3d}] '
                f'ball da sim={ball_str} vel da sim={vel_str} '
                f'racket da sim={racket_str} '
                f'reward da sim={response.reward:+.4f} done={response.episode_done}'
            )

        return response

    # ================================================================
    # Internal methods:
    #  - step_simulation
    # ================================================================

    async def _step_sim_async(self, steps: int = 1):
        req = ControlWorld.Request()
        req.world_control.pause = True
        req.world_control.multi_step = int(steps)
        await self.control_world_client.call_async(req)

    # ================================================================
    # Utilities
    # ================================================================

    def _wait_for_services(self):
        services = [
            (self.set_ball_state_client, '/ball/set_state'),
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