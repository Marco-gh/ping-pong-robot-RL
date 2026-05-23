import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy

TABLETOP_LENGTH = 2.74
TABLETOP_WIDTH = 1.525
TABLETOP_HEIGHT = 0.76

FIELD_X_MIN = -1.37
FIELD_X_MAX =  1.37
FIELD_Y_MIN = -0.80
FIELD_Y_MAX =  0.80
FIELD_Z_MAX =  3.00

NET_HEIGHT = 0.1525

TABLETOP_OWN_RANGE_X = [0.0, TABLETOP_LENGTH / 2] # metà del tavolo
TABLETOP_OPPONENT_RANGE_X = [0.0, - TABLETOP_LENGTH / 2] # metà del tavolo
TABLETOP_RANGE_Y = [-TABLETOP_WIDTH / 2, TABLETOP_WIDTH / 2] # tutta la larghezza del tavolo

ROBOT_BASE_X = 1.60
ROBOT_BASE_Y = 0.0
ROBOT_BASE_Z = 0.0
ROBOT_BASE_ROTATION = np.array([
                                [-1, 0, 0],
                                [0, -1, 0],
                                [0, 0, 1]
                            ]) # 180° around Z

TORSO_LINK_LENGTH = 1.60
UPPER_ARM_LINK_LENGTH = 0.70
LOWER_ARM_LINK_LENGTH = 0.70
HANDLE_LINK_LENGTH = 0.10
RACKET_LINK_RADIUS = 0.08

MIN_RACKET_X = 0.0 # table center
MAX_RACKET_X = 1.60 # torso link center
MIN_RACKET_Y = -1.0 # 1m from the table center
MAX_RACKET_Y = 1.0 # 1m from the table center
MIN_RACKET_Z = TABLETOP_HEIGHT # floor level
MAX_RACKET_Z = TORSO_LINK_LENGTH + UPPER_ARM_LINK_LENGTH + LOWER_ARM_LINK_LENGTH + HANDLE_LINK_LENGTH # max reach of the racket
MAX_RACKET_YAW = np.pi / 4 # radians
MIN_RACKET_YAW = -np.pi / 4 # radians
MAX_RACKET_ROLL = 165.0 * np.pi / 180 # radians
MIN_RACKET_ROLL = -165.0 * np.pi / 180 # radians
MAX_RACKET_PITCH = np.pi / 4 # radians
MIN_RACKET_PITCH = -np.pi / 4 # radians

BALL_RADIUS = 0.02
BALL_MASS = 0.0027

MAX_BALL_X = TABLETOP_LENGTH / 2 + 5.0
MIN_BALL_X = - MAX_BALL_X
MIN_BALL_Y = -TABLETOP_WIDTH / 2 - 5.0
MAX_BALL_Y =  TABLETOP_WIDTH / 2 + 5.0
MIN_BALL_Z = 0.0
MAX_BALL_Z = 5.0


# Joint names for topic directory (defined in the SDF file)
JOINT_NAMES = [
    "waist_joint",
    "shoulder_joint",
    "elbow_joint",
    "x_wrist_joint",
    "y_wrist_joint",
    "z_wrist_joint",
]
# Joint limits (defined in the SDF file)
JOINT_LIMITS = {
    "waist_joint": (-np.pi/2, np.pi/2),
    "shoulder_joint": (-np.pi/2, np.pi/2),
    "elbow_joint": (-np.pi/2, np.pi/2),
    "x_wrist_joint": (-np.pi/2, np.pi/2),
    "y_wrist_joint": (-np.pi/2, np.pi/2),
    "z_wrist_joint": (-np.pi/2, np.pi/2)
}

# For ball launching
MIN_FLIGHT_TIME = 0.25
MAX_FLIGHT_TIME = 1

PHYSICS_EXPLOSION_LIMIT = 8.0  # nessuna pallina valida supera 8m dall'origine

# Simulation step size in seconds (defined in the SDF file)
SIMULATION_STEP_SIZE = 0.002

# Balistic generator parameters
G = 9.81
MIN_BALL_INIT_X = -1.20
MAX_BALL_INIT_X = -0.70
MIN_BALL_INIT_Y = -0.45
MAX_BALL_INIT_Y = 0.45
MIN_BALL_INIT_Z = 0.95
MAX_BALL_INIT_Z = 1.20
MIN_TARGET_X = 0.55
MAX_TARGET_X = 1.10
MIN_TARGET_Y = -0.35
MAX_TARGET_Y = 0.35
MIN_TARGET_Z = 0.85
MAX_TARGET_Z = 1.10
MIN_FLIGHT_TIME = 0.75
MAX_FLIGHT_TIME = 1.10

# Ball accuracy warning thresholds
START_POSE_DIST_WARN = 0.05   # meters: warn if first ball pose deviates more than this from p0
BOUNCE_DIST_WARN = 0.30       # meters: warn if bounce point deviates more than this from target
OBS_BALL_DIST_WARN = 0.01     # meters: warn if ball pos seen by env differs from ros_interface snapshot
OBS_RACKET_DIST_WARN = 0.01   # meters: warn if racket pos seen by env differs from ros_interface snapshot

# QoS profiles
qos_best_effort = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)

qos_reliable = QoSProfile(
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
)