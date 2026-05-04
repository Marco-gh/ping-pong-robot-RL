from math import pi

MIN_RACKET_X = 0.0 # table center
MAX_RACKET_X = 1.60 # torso link center
MIN_RACKET_Y = -1.0 # 1m from the table center
MAX_RACKET_Y = 1.0 # 1m from the table center
MIN_RACKET_Z = 0.0 # floor level
MAX_RACKET_Z = 2.5 # 3m from the floor
MAX_RACKET_YAW = pi / 4 # radians
MIN_RACKET_YAW = -pi / 4 # radians
MAX_RACKET_ROLL = 165.0 * pi / 180 # radians
MIN_RACKET_ROLL = -165.0 * pi / 180 # radians
MAX_RACKET_PITCH = pi / 4 # radians
MIN_RACKET_PITCH = -pi / 4 # radians

TORSO_LINK_LENGTH = 1.60
UPPER_ARM_LINK_LENGTH = 0.70
LOWER_ARM_LINK_LENGTH = 0.70
HANDLE_LINK_LENGTH = 0.10
RACKET_LINK_RADIUS = 0.08

BALL_RADIUS = 0.02

G = 9.81