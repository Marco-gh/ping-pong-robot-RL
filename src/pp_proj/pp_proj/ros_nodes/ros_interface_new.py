import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray
from geometry_msgs.msg import PoseStamped
from rl_agent.sim_interface_base import BaseSimulatorInterface

class GazeboPingPongInterface(Node, BaseSimulatorInterface):
    def __init__(self):
        super().__init__('rl_gazebo_interface')
        
        # 1. Configurazione QoS per RL (Bassa latenza, niente ritrasmissioni)
        qos_profile = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT
        )

        # 2. Publisher per comandare i giunti (adatta il topic al tuo controller)
        self.action_pub = self.create_publisher(
            Float64MultiArray, 
            '/joint_trajectory_controller/commands', 
            10
        )

        # 3. Subscribers per leggere lo stato (i dati arriveranno dal ros_gz_bridge)
        self.ball_sub = self.create_subscription(
            PoseStamped, '/gazebo/ball_pose', self._ball_callback, qos_profile)
        self.robot_sub = self.create_subscription(
            PoseStamped, '/gazebo/racket_pose', self._robot_callback, qos_profile)

        # 4. Clients per i Servizi (Lancio palla e Controllo Tempo)
        # NOTA: Sostituisci i tipi con quelli specifici di ros_gz_interfaces
        # self.pause_client = self.create_client(ControlWorld, '/world/pingpong/control')
        # self.ball_launcher_client = self.create_client(SetEntityState, '/launch_ball')

        # Variabili di stato interne aggiornate dai callback
        self.current_ball_pose = None
        self.current_racket_pose = None

    # --- CALLBACKS ---
    def _ball_callback(self, msg):
        self.current_ball_pose = msg

    def _robot_callback(self, msg):
        self.current_racket_pose = msg

    # --- METODI ESPOSTI ALL'ENVIRONMENT ---
    def get_state(self):
        """Restituisce le ultime posizioni lette"""
        rclpy.spin_once(self, timeout_sec=0.0)
        return self.current_racket_pose, self.current_ball_pose

    def send_action(self, action_array):
        """Invia i comandi ai motori (es. gli angoli calcolati dall'IK)"""
        msg = Float64MultiArray(data=action_array.tolist())
        self.action_pub.publish(msg)

    def step_physics(self, dt=0.05):
        """Il cuore del controllo del tempo: avanza Gazebo di un istante (dt)"""
        # In pseudocodice:
        # 1. Chiama il servizio unpause
        # 2. time.sleep(dt)
        # 3. Chiama il servizio pause
        
        # Assicuriamoci di processare i messaggi in entrata (i callback)
        rclpy.spin_once(self, timeout_sec=0.0)

    def reset_world(self):
        """Chiama il tuo Nodo Lanciapalle per resettare l'episodio"""
        # In pseudocodice: 
        # Chiama self.ball_launcher_client
        rclpy.spin_once(self, timeout_sec=0.1) # Diamo tempo a ROS di aggiornare