import numpy as np
import time
from pp_proj.launch.config import TORSO_LINK_LENGTH as L1, UPPER_ARM_LINK_LENGTH as L2, LOWER_ARM_LINK_LENGTH as L3, HANDLE_LINK_LENGTH as L4

# Esempio di limiti per i 6 giunti in radianti (modifica con i tuoi valori)
JOINT_LIMITS = [
    (-np.pi, np.pi),         # q1 Waist
    (-np.pi/2, np.pi/2),     # q2 Shoulder
    (-np.pi, 0.0),           # q3 Elbow
    (-np.pi, np.pi),         # q4 Wrist X
    (-np.pi/2, np.pi/2),     # q5 Wrist Y
    (-np.pi, np.pi)          # q6 Wrist Z
]

def inverse_kinematics_pingpong(target_pos, target_orientation=None, limits=JOINT_LIMITS, current_q=None):
    """
        args:
            target_pos: list/array [x, y, z] in meters
            target_orientation: list/array [roll, pitch, yaw] in radians
            limits: list of tuples (min, max) for each joint
            current_q: lista dei 6 angoli attuali del robot. Fondamentale per far
                       scegliere all'algoritmo la soluzione che richiede meno movimento.
        returns:
            best_q: list of 6 angles in radians (Gazebo ready) or None if unreachable
            computation_time: float
    """
    computation_start = time.time()

    if target_orientation is None:
        target_rot_matrix = np.eye(3)
    else:
        roll, pitch, yaw = target_orientation
        # NOTA: Questa matrice utilizza una convenzione RPY specifica. 
        # Assicurati che corrisponda al modo in cui definisci roll/pitch/yaw in Gazebo.
        target_rot_matrix = np.array([
            [np.cos(yaw)*np.cos(pitch), np.sin(roll)*np.sin(yaw) + np.cos(roll)*np.cos(yaw)*np.sin(pitch), -np.cos(roll)*np.sin(yaw) + np.sin(roll)*np.cos(yaw)*np.sin(pitch)],
            [-np.sin(yaw)*np.cos(pitch), np.cos(roll)*np.cos(yaw) - np.sin(roll)*np.sin(yaw)*np.sin(pitch), np.sin(roll)*np.sin(yaw) + np.cos(roll)*np.cos(yaw)*np.sin(pitch)],
            [np.sin(pitch), -np.cos(pitch)*np.sin(roll), np.cos(pitch)*np.cos(roll)]
        ])

    n_vector = target_rot_matrix[:, 0] 
    wrist_pos = target_pos - L4 * n_vector

    q1 = np.arctan2(wrist_pos[1], wrist_pos[0])
    r = np.sqrt(wrist_pos[0]**2 + wrist_pos[1]**2)
    h = wrist_pos[2] - L1
    
    D_sq = r**2 + h**2
    cos_q3 = (D_sq - L2**2 - L3**2) / (2 * L2 * L3)
    
    # [BUG FIX 1] Check di raggiungibilità spaziale: invece di usare np.clip, controlliamo.
    # Se cos_q3 > 1 o < -1, il punto è troppo lontano o troppo vicino.
    if cos_q3 < -1.0 or cos_q3 > 1.0:
        return None, (time.time() - computation_start)

    # Elenco dove salveremo tutte le configurazioni valide
    valid_solutions = []

    # Valore base del gomito
    q3_base = np.arccos(cos_q3)

    # ---- CICLO 1: Configurazioni del Gomito (Elbow Up / Elbow Down) ----
    for sign_q3 in [1.0, -1.0]:
        q3_math = sign_q3 * q3_base
        
        # Calcolo la spalla in base al gomito scelto
        q2_math = np.arctan2(h, r) - np.arctan2(L3 * np.sin(q3_math), L2 + L3 * np.cos(q3_math))

        q23 = q2_math + q3_math
        c1, s1 = np.cos(q1), np.sin(q1)
        c23, s23 = np.cos(q23), np.sin(q23)

        R03 = np.array([
            [c1 * c23, -s1, -c1 * s23],
            [s1 * c23,  c1, -s1 * s23],
            [s23,       0,   c23]
        ])

        R_wrist = R03.T @ target_rot_matrix

        # Estrazione angoli base per il polso
        q5_base = np.arcsin(np.clip(R_wrist[0, 2], -1.0, 1.0))

        # [BUG CHECK 2] Il controllo del Gimbal lock era corretto. Mantenuto intatto.
        if np.abs(np.cos(q5_base)) > 1e-6:
            q4_base = np.arctan2(-R_wrist[1, 2], R_wrist[2, 2])
            q6_base = np.arctan2(-R_wrist[0, 1], R_wrist[0, 0])
        else:
            q4_base = np.arctan2(R_wrist[2, 1], R_wrist[1, 1])
            q6_base = 0.0

        # ---- CICLO 2: Configurazioni del Polso (Standard / Flipped) ----
        for wrist_flip in [False, True]:
            if not wrist_flip:
                q4, q5, q6 = q4_base, q5_base, q6_base
            else:
                # Capovolgiamo il polso mantenendo la matrice di rotazione finale identica
                if q5_base >= 0:
                    q5 = np.pi - q5_base
                else:
                    q5 = -np.pi - q5_base
                
                q4 = q4_base + np.pi
                q6 = q6_base + np.pi

            # Mapping Gazebo
            q2_gazebo = -q2_math
            q3_gazebo = -q3_math
            
            q_out = [q1, q2_gazebo, q3_gazebo, q4, q5, q6]

            # Normalizzazione rigorosa tra [-pi, pi]
            q_norm = [(q + np.pi) % (2 * np.pi) - np.pi for q in q_out]

            # ---- VALIDAZIONE LIMITI ----
            is_valid = True
            if limits is not None:
                for i, (q_min, q_max) in enumerate(limits):
                    if not (q_min <= q_norm[i] <= q_max):
                        is_valid = False
                        break
            
            # Se la posa rispetta i limiti fisici, la aggiungiamo alle soluzioni papabili
            if is_valid:
                valid_solutions.append(q_norm)

    # ---- SELEZIONE DELLA SOLUZIONE MIGLIORE ----
    if not valid_solutions:
        # Tutte e 4 le varianti violano i limiti (o il punto è irragiungibile)
        return None, (time.time() - computation_start)

    if current_q is not None:
        # Se sappiamo dove si trova il robot ora, scegliamo la mossa più corta 
        # (minimizza la somma delle distanze quadrate per ogni giunto)
        def distance(q_sol):
            return sum(((a - b + np.pi) % (2*np.pi) - np.pi)**2 for a, b in zip(q_sol, current_q))
        best_q = min(valid_solutions, key=distance)
    else:
        # Se non lo sappiamo, scegliamo la configurazione con gli angoli meno "estremi"
        def magnitude(q_sol):
            return sum(a**2 for a in q_sol)
        best_q = min(valid_solutions, key=magnitude)

    return best_q, (time.time() - computation_start)