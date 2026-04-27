import numpy as np
from dataclasses import dataclass


@dataclass
class RobotParams:
    # Geometria approssimata coerente con il tuo SDF
    L_torso: float = 1.60
    L_upper: float = 0.70
    L_lower: float = 0.70
    L_tool: float = 0.18

    # Limiti articolari coerenti con il tuo SDF
    q_min: np.ndarray = None
    q_max: np.ndarray = None

    # Postura di riposo utile per regolarizzare la IK
    q_rest: np.ndarray = None

    def __post_init__(self):
        if self.q_min is None:
            self.q_min = np.array(
                [-3.14, -3.14, -3.14, -1.6, -1.6, -1.6], dtype=float
            )
        if self.q_max is None:
            self.q_max = np.array(
                [3.14, 3.14, 3.14, 1.6, 1.6, 1.6], dtype=float
            )
        if self.q_rest is None:
            self.q_rest = np.array(
                [0.0, 0.3, -0.6, 0.0, 0.0, 0.0], dtype=float
            )


DEFAULT_PARAMS = RobotParams()

# Elementary transformations for forward kinematics
def Tx(a: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = a
    return T


def Ty(b: float) -> np.ndarray:
    T = np.eye(4)
    T[1, 3] = b
    return T


def Tz(c: float) -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = c
    return T


def Rx(q: float) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [1, 0, 0, 0],
        [0, c, -s, 0],
        [0, s,  c, 0],
        [0, 0, 0, 1]
    ], dtype=float)


def Ry(q: float) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c,  0, s, 0],
        [0,  1, 0, 0],
        [-s, 0, c, 0],
        [0,  0, 0, 1]
    ], dtype=float)


def Rz(q: float) -> np.ndarray:
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, -s, 0, 0],
        [s,  c, 0, 0],
        [0,  0, 1, 0],
        [0,  0, 0, 1]
    ], dtype=float)

def rotation_error(R_des: np.ndarray, R_cur: np.ndarray) -> np.ndarray:
    """
    Errore di orientazione 3D.
    """
    return 0.5 * (
        np.cross(R_cur[:, 0], R_des[:, 0]) +
        np.cross(R_cur[:, 1], R_des[:, 1]) +
        np.cross(R_cur[:, 2], R_des[:, 2])
    )

def forward_kinematics_mainp(
    q: np.ndarray,
    params: RobotParams = DEFAULT_PARAMS
) -> np.ndarray:
    """
    FK approssimata coerente con il robot del tuo SDF.

    Convenzione:
      q[0] = waist_joint      asse z
      q[1] = shoulder_joint   asse -y
      q[2] = elbow_joint      asse -y
      q[3] = x_wrist_joint    asse x
      q[4] = y_wrist_joint    asse y
      q[5] = z_wrist_joint    asse z

    Restituisce la trasformazione omogenea 4x4 del frame racket.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.size != 6:
        raise ValueError("q deve avere 6 elementi.")

    q0, q1, q2, q3, q4, q5 = q

    T = (
        Rz(q0) @
        Tz(params.L_torso) @
        Ry(-q1) @
        Tx(params.L_upper) @
        Ry(-q2) @
        Tx(params.L_lower) @
        Rx(q3) @
        Ry(q4) @
        Rz(q5) @
        Tx(params.L_tool)
    )
    return T


def end_effector_position(
    q: np.ndarray,
    params: RobotParams = DEFAULT_PARAMS
) -> np.ndarray:
    T = forward_kinematics_mainp(q, params)
    return T[:3, 3].copy()


def end_effector_rotation(
    q: np.ndarray,
    params: RobotParams = DEFAULT_PARAMS
) -> np.ndarray:
    T = forward_kinematics_mainp(q, params)
    return T[:3, :3].copy()


# ----------------------------
# Jacobiano numerico
# ----------------------------
def numerical_jacobian(
    q: np.ndarray,
    params: RobotParams = DEFAULT_PARAMS,
    use_orientation: bool = False,
    eps: float = 1e-6
) -> np.ndarray:
    """
    Jacobiano numerico:
    - 3x6 se solo posizione
    - 6x6 se posizione + orientazione
    """
    q = np.asarray(q, dtype=float).reshape(6).copy()

    T0 = forward_kinematics_mainp(q, params)
    p0 = T0[:3, 3]
    R0 = T0[:3, :3]

    rows = 6 if use_orientation else 3
    J = np.zeros((rows, 6), dtype=float)

    for i in range(6):
        q_eps = q.copy()
        q_eps[i] += eps

        T1 = forward_kinematics_mainp(q_eps, params)
        p1 = T1[:3, 3]

        dp = (p1 - p0) / eps
        J[:3, i] = dp

        if use_orientation:
            R1 = T1[:3, :3]
            dtheta = rotation_error(R1, R0) / eps
            J[3:, i] = dtheta

    return J


# ----------------------------
# Inverse kinematics
# ----------------------------
def inverse_kinematics_pingpong(
    target_pos: np.ndarray,
    target_R: np.ndarray | None = None,
    q0: np.ndarray | None = None,
    params: RobotParams = DEFAULT_PARAMS,
    max_iters: int = 200,
    tol_pos: float = 1e-4,
    tol_rot: float = 1e-3,
    damping: float = 1e-2,
    max_step_norm: float = 0.15,
    w_pos: float = 1.0,
    w_rot: float = 0.3,
    posture_gain: float = 0.01
) -> tuple[np.ndarray, bool, dict]:
    """
    IK numerica con Damped Least Squares + bias posturale.

    Restituisce:
      q_sol, success, info
    """
    target_pos = np.asarray(target_pos, dtype=float).reshape(3)

    if target_R is not None:
        target_R = np.asarray(target_R, dtype=float).reshape(3, 3)

    if q0 is None:
        q = params.q_rest.copy()
    else:
        q = np.asarray(q0, dtype=float).reshape(6).copy()

    use_orientation = target_R is not None

    for k in range(max_iters):
        # Evitabile calcolo di FK completo ad ogni iterazione, ma va bene per testare la IK
        T = forward_kinematics_mainp(q, params)
        p = T[:3, 3]
        R = T[:3, :3]

        e_pos = target_pos - p
        pos_norm = np.linalg.norm(e_pos)

        if use_orientation:
            e_rot = rotation_error(target_R, R)
            rot_norm = np.linalg.norm(e_rot)
            e = np.concatenate([w_pos * e_pos, w_rot * e_rot])
        else:
            e_rot = np.zeros(3, dtype=float)
            rot_norm = 0.0
            e = w_pos * e_pos

        if pos_norm < tol_pos and (not use_orientation or rot_norm < tol_rot):
            return q, True, {
                "iterations": k,
                "pos_error": pos_norm,
                "rot_error": rot_norm,
            }

        J = numerical_jacobian(
            q,
            params=params,
            use_orientation=use_orientation
        )

        if use_orientation:
            W = np.diag([w_pos, w_pos, w_pos, w_rot, w_rot, w_rot])
            Jw = W @ J
            ew = W @ np.concatenate([e_pos, e_rot])
        else:
            Jw = w_pos * J
            ew = w_pos * e_pos

        # Damped Least Squares
        A = Jw @ Jw.T + (damping ** 2) * np.eye(Jw.shape[0])
        dq = Jw.T @ np.linalg.solve(A, ew)

        # Bias posturale leggero
        dq += posture_gain * (params.q_rest - q)

        # Limite sulla norma del passo
        dq_norm = np.linalg.norm(dq)
        if dq_norm > max_step_norm:
            dq = dq * (max_step_norm / dq_norm)

        q = q + dq
        q = np.clip(q, params.q_min, params.q_max)

    T = forward_kinematics_mainp(q, params)
    p = T[:3, 3]
    R = T[:3, :3]

    final_pos_err = np.linalg.norm(target_pos - p)
    final_rot_err = (
        np.linalg.norm(rotation_error(target_R, R))
        if use_orientation else 0.0
    )

    return q, False, {
        "iterations": max_iters,
        "pos_error": final_pos_err,
        "rot_error": final_rot_err,
    }
