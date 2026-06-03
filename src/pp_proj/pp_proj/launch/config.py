import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy


# ============================================================
# Table / field
# ============================================================

TABLETOP_LENGTH = 2.74
TABLETOP_WIDTH = 1.525
TABLETOP_HEIGHT = 0.76

FIELD_X_MIN = -1.37
FIELD_X_MAX = 1.37
FIELD_Y_MIN = -0.80
FIELD_Y_MAX = 0.80
FIELD_Z_MAX = 3.00

NET_HEIGHT = 0.1525

# Convenzione world:
#   x < 0  : lato avversario
#   x > 0  : lato robot / proprio
TABLETOP_OWN_RANGE_X = [0.0, TABLETOP_LENGTH / 2.0]
TABLETOP_OPPONENT_RANGE_X = [-TABLETOP_LENGTH / 2.0, 0.0]
TABLETOP_RANGE_Y = [-TABLETOP_WIDTH / 2.0, TABLETOP_WIDTH / 2.0]


# ============================================================
# Robot base pose in world
# ============================================================

ROBOT_BASE_X = 1.60
ROBOT_BASE_Y = 0.0
ROBOT_BASE_Z = 0.0

# Rotazione del modello robot nel world: Rz(pi).
# World = base_translation + ROBOT_BASE_ROTATION @ model_frame
ROBOT_BASE_ROTATION = np.array(
    [
        [-1.0,  0.0, 0.0],
        [ 0.0, -1.0, 0.0],
        [ 0.0,  0.0, 1.0],
    ],
    dtype=np.float64,
)


# ============================================================
# Robot geometry
# ============================================================

TORSO_LINK_LENGTH = 1.60
UPPER_ARM_LINK_LENGTH = 0.70
LOWER_ARM_LINK_LENGTH = 0.70

# Lunghezza fisica del manico nel modello SDF.
# Nel tuo SDF handle_link ha collision/visual box di lunghezza 0.10,
# con centro a x=0.05.
HANDLE_LINK_LENGTH = 0.10

# Distanza cinematica dal centro del polso / handle frame al centro della racchetta.
# Questa è la quantità da usare in IK/FK per:
#   wrist = racket - R_racket[:,0] * RACKET_CENTER_OFFSET
#
# NON usare HANDLE_LINK_LENGTH per questo offset.
# Dal SDF corretto:
#   <link name="racket_link">
#       <pose relative_to="handle_link">0.18 0 0 0 0 0</pose>
RACKET_CENTER_OFFSET = 0.18

# Alias leggibile, utile se vuoi importarlo con un nome esplicito.
WRIST_TO_RACKET_CENTER = RACKET_CENTER_OFFSET

RACKET_LINK_RADIUS = 0.08


# ============================================================
# Cartesian racket workspace
# ============================================================

MIN_RACKET_X = 0.0
MAX_RACKET_X = ROBOT_BASE_X

MIN_RACKET_Y = -1.0
MAX_RACKET_Y = 1.0

MIN_RACKET_Z = TABLETOP_HEIGHT
MAX_RACKET_Z = (
    TORSO_LINK_LENGTH
    + UPPER_ARM_LINK_LENGTH
    + LOWER_ARM_LINK_LENGTH
    + RACKET_CENTER_OFFSET
)

# IMPORTANTISSIMO:
# Dopo la trasformazione model->world, a HOME la racchetta ha yaw circa ±pi.
# Se lasci yaw in [-pi/4, +pi/4], _apply_delta_action() clippa sempre yaw
# anche con action=0 e forza la IK verso una posa sbagliata.
MIN_RACKET_YAW = -np.pi
MAX_RACKET_YAW = np.pi

# Roll ampio: evita clipping non desiderato vicino a configurazioni equivalenti.
MIN_RACKET_ROLL = -np.pi
MAX_RACKET_ROLL = np.pi

# Pitch: a HOME dai log è circa 0.50 rad, quindi ±pi/4 lo contiene.
# Lo tengo un po' più largo per evitare clipping durante il gioco.
MIN_RACKET_PITCH = -np.pi / 2.0
MAX_RACKET_PITCH = np.pi / 2.0


# ============================================================
# Ball
# ============================================================

BALL_RADIUS = 0.02
BALL_MASS = 0.0027

MAX_BALL_X = TABLETOP_LENGTH / 2.0 + 5.0
MIN_BALL_X = -MAX_BALL_X
MIN_BALL_Y = -TABLETOP_WIDTH / 2.0 - 5.0
MAX_BALL_Y = TABLETOP_WIDTH / 2.0 + 5.0
MIN_BALL_Z = 0.0
MAX_BALL_Z = 5.0


# ============================================================
# Joint names and limits
# ============================================================

JOINT_NAMES = [
    "waist_joint",
    "shoulder_joint",
    "elbow_joint",
    "x_wrist_joint",
    "y_wrist_joint",
    "z_wrist_joint",
]

# Devono rimanere coerenti col modello SDF.
# Nel modello corretto:
#   x_wrist_joint: [-1.6, 1.6]
#   y_wrist_joint: [-3.14, 3.14]
#   z_wrist_joint: [-3.14, 3.14]
JOINT_LIMITS = {
    "waist_joint":    (-3.14, 3.14),
    "shoulder_joint": (-3.14, 3.14),
    "elbow_joint":    (-3.14, 3.14),
    "x_wrist_joint":  (-1.6,  1.6),
    "y_wrist_joint":  (-3.14, 3.14),
    "z_wrist_joint":  (-3.14, 3.14),
}


# ============================================================
# Physics / simulation
# ============================================================

PHYSICS_EXPLOSION_LIMIT = 8.0

# Deve corrispondere al max_step_size del world SDF.
SIMULATION_STEP_SIZE = 0.002


# ============================================================
# Ballistic generator
# ============================================================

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


# ============================================================
# Debug / warning thresholds
# ============================================================

START_POSE_DIST_WARN = 0.10
BOUNCE_DIST_WARN = 0.40
OBS_BALL_DIST_WARN = 0.01
OBS_RACKET_DIST_WARN = 0.01


# ============================================================
# QoS profiles
# ============================================================

qos_best_effort = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.BEST_EFFORT,
)

qos_reliable = QoSProfile(
    depth=10,
    reliability=ReliabilityPolicy.RELIABLE,
)