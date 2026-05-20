import time
from pp_proj.launch.config import TORSO_LINK_LENGTH as L1, UPPER_ARM_LINK_LENGTH as L2, LOWER_ARM_LINK_LENGTH as L3, HANDLE_LINK_LENGTH as L4
from pp_proj.launch.config import ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z, ROBOT_BASE_ROTATION

import numpy as np
from scipy.spatial.transform import Rotation

def inverse_kinematics_pingpong(target_pos, target_orientation=None) -> tuple[list, float]:
    """
        args:
            target_pos: desired position of the racket as [x, y, z] in meters
            target_orientation: desired orientation of the racket as roll, pitch, yaw in radians
                If None, it is assumed that the racket should be oriented with the approach axis pointing downward (n_vector = [0, 0, -1])
        returns:
            q_cmd: list of 6 angles [waist, shoulder, elbow, wrist_x, wrist_y, wrist_z] in radians, to be sent to Gazebo
    """

    computation_start = time.time()

    if target_orientation is None:
        target_rot_matrix = np.eye(3)
    else:
        roll, pitch, yaw = target_orientation
        target_rot_matrix = np.array([
            [np.cos(yaw)*np.cos(pitch), np.sin(roll)*np.sin(yaw) + np.cos(roll)*np.cos(yaw)*np.sin(pitch), -np.cos(roll)*np.sin(yaw) + np.sin(roll)*np.cos(yaw)*np.sin(pitch)],
            [-np.sin(yaw)*np.cos(pitch), np.cos(roll)*np.cos(yaw) - np.sin(roll)*np.sin(yaw)*np.sin(pitch), np.sin(roll)*np.sin(yaw) + np.cos(roll)*np.cos(yaw)*np.sin(pitch)],
            [np.sin(pitch), -np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)]
        ])

    # Asse di approccio (n_vector) è la prima colonna della matrice di rotazione desiderata
    n_vector = target_rot_matrix[:, 0] 
    # Calcola la posizione del polso (wc) sottraendo la lunghezza della racchetta (L4) lungo l'asse di approccio
    wrist_pos = target_pos - L4 * n_vector

    q1 = np.arctan2(wrist_pos[1], wrist_pos[0])
    # Distanza lungo il piano XY del polso e altezza rispetto alla base
    r = np.sqrt(wrist_pos[0]**2 + wrist_pos[1]**2)
    h = wrist_pos[2] - L1
    
    # Teorema del coseno 
    D_sq = r**2 + h**2
    cos_q3 = (D_sq - L2**2 - L3**2) / (2 * L2 * L3)
    cos_q3 = np.clip(cos_q3, -1.0, 1.0)
    q3_math = np.arccos(cos_q3)

    q2_math = np.arctan2(h, r) - np.arctan2(L3 * np.sin(q3_math), L2 + L3 * np.cos(q3_math))

    # q2_temp = (np.pi / 2) + q2_math
    q2_gazebo = -q2_math
    q3_gazebo = -q3_math

    q23 = q2_math + q3_math
    c1, s1 = np.cos(q1), np.sin(q1)
    c23, s23 = np.cos(q23), np.sin(q23)

    # Matrice di rotazione del frame dopo il giunto 3
    R03 = np.array([
        [c1 * c23, -s1, -c1 * s23],
        [s1 * c23,  c1, -s1 * s23],
        [s23,       0,   c23]
    ])

    # Rotazione che deve essere coperta dal polso tramite la 
    # trasposta di R03 moltiplicata per la matrice di rotazione desiderata
    R_wrist = R03.T @ target_rot_matrix

    # Estrazione angoli Euler sequenza X-Y-Z (Intrinsic)
    # R_wrist = Rx(q4) * Ry(q5) * Rz(q6)
    q5 = np.arcsin(np.clip(R_wrist[0, 2], -1.0, 1.0))

    if np.abs(np.cos(q5)) > 1e-6:
        q4 = np.arctan2(-R_wrist[1, 2], R_wrist[2, 2])
        q6 = np.arctan2(-R_wrist[0, 1], R_wrist[0, 0])
    else:
        # Gimbal lock: q5 è +-90 gradi, q4 e q6 si sovrappongono
        # -> ne scegliamo uno
        q4 = np.arctan2(R_wrist[2, 1], R_wrist[1, 1])
        q6 = 0.0

    # Mapping per gazebo
    q2_gazebo = -q2_math
    q3_gazebo = -q3_math
    
    # Per possibili modifiche future, per ora q4, q5, q6 invariati
    q4_gazebo = q4
    q5_gazebo = q5
    q6_gazebo = q6

    q_out = [q1, q2_gazebo, q3_gazebo, q4_gazebo, q5_gazebo, q6_gazebo]
    
    computation_time = time.time() - computation_start
    # Normalizzazione tra -pi e pi
    return [(q + np.pi) % (2 * np.pi) - np.pi for q in q_out], computation_time


def forward_kinematics(q, world_frame=False):
    """
    Calcola la posa (posizione + rotazione) della racchetta partendo dagli angoli.
    q: lista/array di 6 angoli [waist, shoulder, elbow, q4, q5, q6] (in radianti Gazebo)
    """

    q1 = q[0]
    q2_m = -q[1]
    q3_m = -q[2]
    q4, q5, q6 = q[3], q[4], q[5]

    r_wrist = L2 * np.cos(q2_m) + L3 * np.cos(q2_m + q3_m)
    z_wrist = L1 + L2 * np.sin(q2_m) + L3 * np.sin(q2_m + q3_m)

    x_wrist = r_wrist * np.cos(q1)
    y_wrist = r_wrist * np.sin(q1)
    pos_wrist = np.array([x_wrist, y_wrist, z_wrist])

    c1, s1 = np.cos(q1), np.sin(q1)
    c23, s23 = np.cos(q2_m + q3_m), np.sin(q2_m + q3_m)
    
    R03 = np.array([
        [c1 * c23, -s1, -c1 * s23],
        [s1 * c23,  c1, -s1 * s23],
        [s23,       0,   c23]
    ])

    c4, s4 = np.cos(q4), np.sin(q4)
    c5, s5 = np.cos(q5), np.sin(q5)
    c6, s6 = np.cos(q6), np.sin(q6)

    Rx = np.array([[1, 0, 0], [0, c4, -s4], [0, s4, c4]])
    Ry = np.array([[c5, 0, s5], [0, 1, 0], [-s5, 0, c5]])
    Rz = np.array([[c6, -s6, 0], [s6, c6, 0], [0, 0, 1]])
    
    R36 = Rx @ Ry @ Rz

    R06 = R03 @ R36
    
    # x_axis rappresenta l'asse x locale della base della racchetta nel sistema
    # di riferimento globale, che è anche l'asse di approccio. La posizione della racchetta
    # è calcolata partendo dalla posizione del polso (pos_wrist) e aggiungendo la lunghezza
    # della racchetta (L4) lungo l'asse di approccio (x_axis).
    x_axis = R06[:, 0]
    racket_pose = pos_wrist + L4 * x_axis

    if world_frame:
        # Robot to world frame traslation
        racket_pose = racket_pose + np.array([ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z])
        # Robot to world frame rotation
        R06 = R06 @ ROBOT_BASE_ROTATION

    # Racket orientation in Roll-Pitch-Yaw angles
    racket_orientation = Rotation.from_matrix(R06).as_euler('xyz', degrees=False).astype(np.float32)
        
    return racket_pose, racket_orientation