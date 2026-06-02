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
                If None, the racket orientation is treated as identity.
        returns:
            q_cmd: list of 6 angles [waist, shoulder, elbow, wrist_x, wrist_y, wrist_z] in radians, to be sent to Gazebo
    """

    computation_start = time.time()
    target_pos = np.asarray(target_pos, dtype=np.float64).reshape(3)

    if target_orientation is None:
        target_rot_world = Rotation.identity()
    else:
        roll, pitch, yaw = target_orientation
        target_rot_world = Rotation.from_euler('xyz', [roll, pitch, yaw])

    racket_offset = 0.18
    wrist_pos_world = target_pos + racket_offset * target_rot_world.as_matrix()[:, 0]

    x_r = -(wrist_pos_world[0] - ROBOT_BASE_X)
    y_r = -wrist_pos_world[1]
    z_r = wrist_pos_world[2]

    r_xy = np.hypot(x_r, y_r)
    z_eff = z_r - L1
    r_eff = max(r_xy, 1e-3)

    # Gazebo: base_link ha orientamento identity nel model frame (il model è piazzato a R_z(π)
    # nel world). Il braccio si estende lungo +x_model a q_waist=0, ovvero verso il tavolo.
    # MuJoCo invece ha R_z(π) baked-in nel base_link, quindi usava arctan2(-y,-x).
    q_waist = np.arctan2(y_r, x_r)

    D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2 * L2 * L3), -1.0, 1.0)
    q_elbow = -np.arccos(D)
    q_shoulder = np.arctan2(z_eff, r_eff) - np.arctan2(L3 * np.sin(q_elbow), L2 + L3 * np.cos(q_elbow))

    R_arm = (
        Rotation.from_euler('z', q_waist)
        * Rotation.from_euler('y', q_shoulder)
        * Rotation.from_euler('y', q_elbow)
    )
    R_des_base = Rotation.from_euler('z', np.pi) * target_rot_world
    q_x_wrist, q_y_wrist, q_z_wrist = (R_arm.inv() * R_des_base).as_euler('XYZ')

    q_out = [
        q_waist,
        q_shoulder,
        q_elbow,
        np.clip(q_x_wrist, -np.pi, np.pi),
        np.clip(q_y_wrist, -np.pi, np.pi),
        np.clip(q_z_wrist, -np.pi, np.pi),
    ]

    computation_time = time.time() - computation_start
    return [(q + np.pi) % (2 * np.pi) - np.pi for q in q_out], computation_time


def forward_kinematics(q, world_frame=False):
    """
    Calcola la posa (posizione + rotazione) della racchetta partendo dagli angoli.
    q: lista/array di 6 angoli [waist, shoulder, elbow, q4, q5, q6] (in radianti Gazebo)
    """

    q_waist = q[0]
    q_shoulder = q[1]
    q_elbow = q[2]
    q_x_wrist, q_y_wrist, q_z_wrist = q[3], q[4], q[5]

    q23 = q_shoulder + q_elbow
    r_wrist = L2 * np.cos(q_shoulder) + L3 * np.cos(q23)
    z_wrist = L1 + L2 * np.sin(q_shoulder) + L3 * np.sin(q23)

    x_wrist = r_wrist * np.cos(q_waist)
    y_wrist = r_wrist * np.sin(q_waist)
    pos_wrist = np.array([x_wrist, y_wrist, z_wrist])

    c1, s1 = np.cos(q_waist), np.sin(q_waist)
    c23, s23 = np.cos(q23), np.sin(q23)

    R03 = np.array([
        [c1 * c23, -s1, -c1 * s23],
        [s1 * c23,  c1, -s1 * s23],
        [s23,       0,   c23]
    ])

    Rx = np.array([[1, 0, 0], [0, np.cos(q_x_wrist), -np.sin(q_x_wrist)], [0, np.sin(q_x_wrist), np.cos(q_x_wrist)]])
    Ry = np.array([[np.cos(q_y_wrist), 0, np.sin(q_y_wrist)], [0, 1, 0], [-np.sin(q_y_wrist), 0, np.cos(q_y_wrist)]])
    Rz = np.array([[np.cos(q_z_wrist), -np.sin(q_z_wrist), 0], [np.sin(q_z_wrist), np.cos(q_z_wrist), 0], [0, 0, 1]])

    R06 = R03 @ (Rx @ Ry @ Rz)

    x_axis = R06[:, 0]
    racket_pose = pos_wrist + 0.18 * x_axis

    if world_frame:
        # Transform from model frame to world frame: R_z(π) rotation + model origin offset.
        # x_world = ROBOT_BASE_X - x_model (not +) because R_z(π)[0,0] = -1.
        racket_pose = np.array([
            ROBOT_BASE_X - racket_pose[0],
            ROBOT_BASE_Y - racket_pose[1],
            ROBOT_BASE_Z + racket_pose[2],
        ])
        R06 = ROBOT_BASE_ROTATION @ R06

    racket_orientation = Rotation.from_matrix(R06).as_euler('xyz', degrees=False).astype(np.float32)

    return racket_pose, racket_orientation
