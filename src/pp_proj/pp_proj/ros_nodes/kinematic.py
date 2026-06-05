import time
import numpy as np
from scipy.spatial.transform import Rotation

from pp_proj.launch.config import (
    TORSO_LINK_LENGTH as L1,
    UPPER_ARM_LINK_LENGTH as L2,
    LOWER_ARM_LINK_LENGTH as L3,
    RACKET_CENTER_OFFSET,
    ROBOT_BASE_X,
    ROBOT_BASE_Y,
    ROBOT_BASE_Z,
    ROBOT_BASE_ROTATION,
)


_BASE_T = np.array([ROBOT_BASE_X, ROBOT_BASE_Y, ROBOT_BASE_Z], dtype=np.float64)
_BASE_R = Rotation.from_matrix(np.asarray(ROBOT_BASE_ROTATION, dtype=np.float64))


def _wrap_pi(q):
    q = np.asarray(q, dtype=np.float64)
    return (q + np.pi) % (2.0 * np.pi) - np.pi


def inverse_kinematics_pingpong(target_pos, target_orientation=None) -> tuple[list, float]:
    """
    IK coerente con il modello SDF Gazebo.

    Input:
        target_pos:
            posizione del centro racchetta in WORLD frame [x, y, z].

        target_orientation:
            orientazione racchetta in WORLD frame, Euler xyz [roll, pitch, yaw].

    Output:
        q_cmd:
            [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]

    Convenzione SDF:
        - il modello robot è incluso nel world con yaw = pi;
        - nel model frame il braccio si estende lungo +x;
        - shoulder/elbow ruotano attorno a +y;
        - con la convenzione right-hand, Ry(q) manda +x verso -z per q positivo;
        - la racchetta è offset dal polso lungo x_racket di RACKET_CENTER_OFFSET.

    Nota importante:
        RACKET_CENTER_OFFSET è l'offset firmato polso -> centro racchetta.
        NON usare HANDLE_LINK_LENGTH per questo offset.
    """
    t0 = time.time()

    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)

    if target_orientation is None:
        R_target_world = Rotation.identity()
    else:
        R_target_world = Rotation.from_euler(
            'xyz',
            np.asarray(target_orientation, dtype=np.float64).reshape(3),
            degrees=False,
        )

    # Centro del polso in WORLD frame.
    # R_target_world.as_matrix()[:, 0] è l'asse +x del frame racchetta nel world.
    # RACKET_CENTER_OFFSET è firmato: nel modello MuJoCo/SDF corretto vale -0.18.
    p_wrist_world = (
        target_pos
        - RACKET_CENTER_OFFSET * R_target_world.as_matrix()[:, 0]
    )

    # WORLD -> MODEL frame.
    p_wrist_model = _BASE_R.inv().as_matrix() @ (p_wrist_world - _BASE_T)
    x_m, y_m, z_m = p_wrist_model

    r_xy = float(np.hypot(x_m, y_m))
    r_eff = max(r_xy, 1e-6)

    # Per Ry(q), q positivo porta +x verso -z.
    # Quindi uso la quota "verso il basso" rispetto alla spalla.
    z_down = L1 - z_m

    q_waist = np.arctan2(y_m, x_m)

    D = np.clip(
        (r_eff**2 + z_down**2 - L2**2 - L3**2) / (2.0 * L2 * L3),
        -1.0,
        1.0,
    )

    # Ramo gomito piegato coerente con la posa HOME usata nel progetto.
    q_elbow = np.arccos(D)

    q_shoulder = (
        np.arctan2(z_down, r_eff)
        - np.arctan2(L3 * np.sin(q_elbow), L2 + L3 * np.cos(q_elbow))
    )

    # Orientazione del braccio in MODEL frame:
    # R_arm = Rz(waist) * Ry(shoulder) * Ry(elbow)
    R_arm_model = (
        Rotation.from_euler('z', q_waist)
        * Rotation.from_euler('y', q_shoulder)
        * Rotation.from_euler('y', q_elbow)
    )

    # WORLD orientation -> MODEL orientation.
    R_target_model = _BASE_R.inv() * R_target_world

    # Wrist residual rotation, con ordine dei joint wrist: x -> y -> z.
    R_wrist = R_arm_model.inv() * R_target_model
    q_x_wrist, q_y_wrist, q_z_wrist = R_wrist.as_euler('XYZ', degrees=False)

    q = _wrap_pi([
        q_waist,
        q_shoulder,
        q_elbow,
        q_x_wrist,
        q_y_wrist,
        q_z_wrist,
    ])

    return q.tolist(), time.time() - t0


def forward_kinematics(q, world_frame=True):
    """
    FK coerente con la IK e con il modello SDF.

    Args:
        q:
            [waist, shoulder, elbow, x_wrist, y_wrist, z_wrist]
        world_frame:
            True  -> ritorna posa racchetta in WORLD frame.
            False -> ritorna posa racchetta in MODEL frame.

    Returns:
        racket_pos, racket_rpy
    """
    q = np.asarray(q, dtype=np.float64).reshape(6)
    q_waist, q_shoulder, q_elbow, q_x_wrist, q_y_wrist, q_z_wrist = q

    Rz_waist = Rotation.from_euler('z', q_waist)
    Ry_shoulder = Rotation.from_euler('y', q_shoulder)
    Ry_elbow = Rotation.from_euler('y', q_elbow)

    R01 = Rz_waist
    R02 = R01 * Ry_shoulder
    R03 = R02 * Ry_elbow

    # Posizione polso in MODEL frame.
    p_shoulder = np.array([0.0, 0.0, L1], dtype=np.float64)
    p_elbow = p_shoulder + R02.as_matrix() @ np.array([L2, 0.0, 0.0], dtype=np.float64)
    p_wrist = p_elbow + R03.as_matrix() @ np.array([L3, 0.0, 0.0], dtype=np.float64)

    R_wrist = (
        Rotation.from_euler('x', q_x_wrist)
        * Rotation.from_euler('y', q_y_wrist)
        * Rotation.from_euler('z', q_z_wrist)
    )

    R_racket_model = R03 * R_wrist

    # Centro racchetta: polso + offset firmato lungo +x del frame racchetta.
    p_racket_model = (
        p_wrist
        + R_racket_model.as_matrix()
        @ np.array([RACKET_CENTER_OFFSET, 0.0, 0.0], dtype=np.float64)
    )

    if world_frame:
        p_racket = _BASE_T + _BASE_R.as_matrix() @ p_racket_model
        R_racket = _BASE_R * R_racket_model
    else:
        p_racket = p_racket_model
        R_racket = R_racket_model

    rpy = R_racket.as_euler('xyz', degrees=False)
    return p_racket.astype(np.float32), rpy.astype(np.float32)


def self_test():
    """
    Test rapido:
        q -> FK -> IK

    Per i casi non singolari deve restituire q circa uguale.
    """
    tests = [
        np.array([0.0, -0.5, 1.0, 0.0, 0.0, 0.0]),
        np.array([0.0, -0.4815, 1.0051, 0.0, 0.0067, 0.0]),
        np.array([0.1, -0.8, 1.8, 0.2, -1.2, 0.1]),
    ]

    for q in tests:
        p, rpy = forward_kinematics(q, world_frame=True)
        q2, _ = inverse_kinematics_pingpong(p, rpy)
        q2 = np.asarray(q2)
        err = _wrap_pi(q2 - q)

        print('q       =', np.round(q, 4))
        print('p_fk    =', np.round(p, 4))
        print('rpy_fk  =', np.round(rpy, 4))
        print('q_ik_fk =', np.round(q2, 4))
        print('err     =', np.round(err, 6), 'max=', np.max(np.abs(err)))
        print()


if __name__ == '__main__':
    self_test()
