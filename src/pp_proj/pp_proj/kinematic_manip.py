import numpy as np

def inverse_kinematics_pingpong(target_pos, target_rot_matrix=None):
    L1, A2, A3, D6 = 1.60, 0.70, 0.70, 0.18
    if target_rot_matrix is None:
        target_rot_matrix = np.eye(3)

    n_vector = target_rot_matrix[:, 0] 
    wc = target_pos - D6 * n_vector

    q1 = np.arctan2(wc[1], wc[0])
    r = np.sqrt(wc[0]**2 + wc[1]**2)
    h = wc[2] - L1
    
    D_sq = r**2 + h**2
    cos_q3 = (D_sq - A2**2 - A3**2) / (2 * A2 * A3)
    cos_q3 = np.clip(cos_q3, -1.0, 1.0)
    
    q3_math = np.arccos(cos_q3) 
    q2_math = np.arctan2(h, r) - np.arctan2(A3 * np.sin(q3_math), A2 + A3 * np.cos(q3_math))
    
    q2_temp = (np.pi / 2) + q2_math
    
    q2_final = -q2_temp 
    q3_final = -q3_math

    q_out = [q1, q2_final, q3_final, 0.0, 0.0, 0.0]
    return [(q + np.pi) % (2 * np.pi) - np.pi for q in q_out]

def forward_kinematics(q):
    """
    Specchio esatto dell'IK per calcolare la posizione reale della racchetta.
    """
    q1, q2, q3 = q[0], q[1], q[2]
    L1, A2, A3, D6 = 1.60, 0.70, 0.70, 0.18

    q2_math = -q2 - (np.pi / 2)
    q3_math = -q3
    
    r = A2 * np.cos(q2_math) + A3 * np.cos(q2_math + q3_math) + D6 * np.cos(q2_math + q3_math)
    z = L1 + A2 * np.sin(q2_math) + A3 * np.sin(q2_math + q3_math) + D6 * np.sin(q2_math + q3_math)

    x = r * np.cos(q1)
    y = r * np.sin(q1)
    
    return np.array([float(x), float(y), float(z)])