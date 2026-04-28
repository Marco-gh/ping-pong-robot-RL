import numpy as np

def inverse_kinematics_pingpong(target_pos, target_rot_matrix=None):
    L1, L2, L3, L4 = 1.60, 0.70, 0.70, 0.10
    if target_rot_matrix is None:
        target_rot_matrix = np.eye(3)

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
    
    # Normalizzazione tra -pi e pi
    return [(q + np.pi) % (2 * np.pi) - np.pi for q in q_out]

def forward_kinematics(q):
    """
    Specchio esatto dell'IK per calcolare la posizione reale della racchetta.
    """
    q1, q2, q3 = q[0], q[1], q[2]
    L1, L2, L3, L4 = 1.60, 0.70, 0.70, 0.10

    q2_math = -q2 - (np.pi / 2)
    q3_math = -q3
    
    r = L2 * np.cos(q2_math) + L3 * np.cos(q2_math + q3_math) + L4 * np.cos(q2_math + q3_math)
    z = L1 + L2 * np.sin(q2_math) + L3 * np.sin(q2_math + q3_math) + L4 * np.sin(q2_math + q3_math)

    x = r * np.cos(q1)
    y = r * np.sin(q1)
    
    return np.array([float(x), float(y), float(z)])