from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import numpy as np

import pp_proj.ros_nodes.kinematic as kin
from pp_proj.launch.config import JOINT_LIMITS, JOINT_NAMES
from pp_proj.rl_agent.main import (
    ACTION_DIM,
    POSE_HIGH,
    POSE_LOW,
    _apply_delta_to_target,
    _action_to_delta,
    _fmt,
    _tracking_error,
    _wrap_pi,
)


# Home compatibile con la distribuzione MuJoCo della policy SAC cartesian:
# FK ~= [x=1.14, y=0.0, z=1.15, roll=0.0, pitch=-0.815, yaw=-0.15].
HOME_QPOS = np.array(
    [0.0545, -0.4763, 2.4643, 0.3768, -1.1574, -2.9352],
    dtype=np.float64,
)
JOINT_DELTA_MAX = 0.2


_FIELD_RE = re.compile(r"(?P<name>[a-zA-Z_]+)=\[(?P<values>[^\]]*)\]")
_STEP_RE = re.compile(r"\[ep=(?P<ep>\d+)\s+step=(?P<step>\d+)\]")
_FLAG_RE = re.compile(
    r"target_updated=(?P<target_updated>[01]).*?tracking_ok=(?P<tracking_ok>[01])"
)


def _parse_vec(text: str) -> np.ndarray:
    return np.asarray([float(x.strip()) for x in text.split(",") if x.strip()], dtype=np.float64)


def _clip_joints(q: np.ndarray) -> np.ndarray:
    q_min = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES], dtype=np.float64)
    q_max = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES], dtype=np.float64)
    return np.clip(np.asarray(q, dtype=np.float64), q_min, q_max)


def _closest_equivalent_joints(q: np.ndarray, ref: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).copy()
    ref = np.asarray(ref, dtype=np.float64).copy()

    q_min = np.array([JOINT_LIMITS[name][0] for name in JOINT_NAMES], dtype=np.float64)
    q_max = np.array([JOINT_LIMITS[name][1] for name in JOINT_NAMES], dtype=np.float64)

    for i in range(len(JOINT_NAMES)):
        if q_max[i] - q_min[i] < (2.0 * np.pi - 0.05):
            continue

        candidate = ref[i] + ((q[i] - ref[i] + np.pi) % (2.0 * np.pi) - np.pi)
        if q_min[i] - 1e-6 <= candidate <= q_max[i] + 1e-6:
            q[i] = candidate

    return q


def _rate_limited_joint_command(target_pose: np.ndarray, ref_joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ik_joints, _ = kin.inverse_kinematics_pingpong(target_pose[:3], target_pose[3:])
    ik_joints = np.asarray(ik_joints, dtype=np.float64).reshape(len(JOINT_NAMES))

    ref_joints = np.asarray(ref_joints, dtype=np.float64).reshape(len(JOINT_NAMES))
    ik_joints = _closest_equivalent_joints(ik_joints, ref_joints)
    delta = np.clip(ik_joints - ref_joints, -JOINT_DELTA_MAX, JOINT_DELTA_MAX)
    q_cmd = _clip_joints(ref_joints + delta)
    return ik_joints, q_cmd


def _default_actions() -> list[np.ndarray]:
    return [
        np.array([+1, 0, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, +1, 0, 0, 0, 0], dtype=np.float64),
        np.array([0, 0, +1, 0, 0, 0], dtype=np.float64),
        np.array([-1, -1, +1, 0, 0, 0], dtype=np.float64),
        np.array([+1, -1, +1, +1, -1, +1], dtype=np.float64),
    ]


def _run_synthetic(args) -> int:
    q_ref = np.asarray(args.start_joints, dtype=np.float64)
    target_pose = np.concatenate(kin.forward_kinematics(q_ref, world_frame=True)).astype(np.float64)
    target_pose[3:6] = _wrap_pi(target_pose[3:6])
    target_pose = np.clip(target_pose, POSE_LOW, POSE_HIGH)

    if args.action:
        actions = [np.asarray(args.action, dtype=np.float64)]
    else:
        actions = _default_actions()

    print("# synthetic action-chain diagnostic")
    print(f"# action_scale={args.action_scale:.5f} preserve_orientation={int(args.preserve_orientation)}")
    print(f"# start_joints={_fmt(q_ref)}")
    print(f"# start_target={_fmt(target_pose)}")
    print()

    for i, action in enumerate(actions, start=1):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
        prev_target = target_pose.copy()
        target_pose = _apply_delta_to_target(
            target_pose,
            action,
            args.action_scale,
            preserve_orientation=args.preserve_orientation,
        ).astype(np.float64)

        ik_joints, q_cmd = _rate_limited_joint_command(target_pose, q_ref)
        fk_pos, fk_rpy = kin.forward_kinematics(q_cmd, world_frame=True)
        fk_pose = np.concatenate([fk_pos, _wrap_pi(fk_rpy)]).astype(np.float64)
        pos_err, rot_err, pose_err = _tracking_error(fk_pose, target_pose)

        print(f"[case={i:02d}]")
        print(f"  action_raw={_fmt(action)}")
        print(f"  target_prev={_fmt(prev_target)}")
        print(f"  target_cmd ={_fmt(target_pose)}")
        print(f"  ik_joints  ={_fmt(ik_joints)}")
        print(f"  sent_j     ={_fmt(q_cmd)}")
        print(f"  fk(sent_j) ={_fmt(fk_pose)}")
        print(f"  fk-target  ={_fmt(pose_err)} | pos_err={pos_err:.5f} rot_err={rot_err:.5f}")
        print(f"  joint_step ={_fmt(_wrap_pi(q_cmd - q_ref))}")
        print()

        q_ref = q_cmd

    return 0


def _project_root() -> Path:
    start = Path(__file__).resolve()
    for candidate in [start, *start.parents]:
        if (candidate / "src").is_dir() and (candidate / "logs").is_dir():
            return candidate
        if (candidate / "models_mujoco").is_dir() and (candidate / "ping_pong_mujoco").is_dir():
            return candidate
    return start.parents[4]


def _action_sequence(name: str) -> list[np.ndarray]:
    if name == "axes":
        return [
            np.array([+1, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([-1, 0, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, +1, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, -1, 0, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, +1, 0, 0, 0], dtype=np.float64),
            np.array([0, 0, -1, 0, 0, 0], dtype=np.float64),
        ]

    if name == "box":
        return [
            np.array([+1, +1, 0, 0, 0, 0], dtype=np.float64),
            np.array([+1, -1, 0, 0, 0, 0], dtype=np.float64),
            np.array([-1, -1, 0, 0, 0, 0], dtype=np.float64),
            np.array([-1, +1, 0, 0, 0, 0], dtype=np.float64),
        ]

    if name == "orientation":
        return [
            np.array([0, 0, 0, +1, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, -1, 0, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, +1, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, -1, 0], dtype=np.float64),
            np.array([0, 0, 0, 0, 0, +1], dtype=np.float64),
            np.array([0, 0, 0, 0, 0, -1], dtype=np.float64),
        ]

    return _default_actions()


def _pose_from_state(raw_state: np.ndarray) -> np.ndarray:
    pose = np.asarray(raw_state[6:12], dtype=np.float64).copy()
    pose[3:6] = _wrap_pi(pose[3:6])
    return pose


def _wait_realtime(ros, control_dt: float, n_steps: int):
    """
    Lascia evolvere Gazebo in real-time senza aspettare StepInfo.

    La diagnostica action-chain non ha bisogno di reward/done; usare
    RosInterface.step_simulation() qui rende il test dipendente dalla fase ACTIVE
    del SimulationManager e produce timeout quando StepInfo non viene pubblicato.
    """
    if hasattr(ros, "_unpause_world"):
        ros._unpause_world()
    time.sleep(max(0.0, float(control_dt) * max(1, int(n_steps))))


def _publish_joint_hold(ros, q_cmd: np.ndarray, control_dt: float, n_steps: int):
    q_cmd = np.asarray(q_cmd, dtype=np.float64).reshape(len(JOINT_NAMES))
    if hasattr(ros, "_unpause_world"):
        ros._unpause_world()

    for _ in range(max(1, int(n_steps))):
        if hasattr(ros, "_publish_joint_command"):
            ros._publish_joint_command(q_cmd)
        time.sleep(max(0.0, float(control_dt)))


def _publish_joint_command_and_update_ref(ros, q_cmd: np.ndarray):
    q_cmd = _clip_joints(np.asarray(q_cmd, dtype=np.float64).reshape(len(JOINT_NAMES)))

    if hasattr(ros, "_lock"):
        with ros._lock:
            if hasattr(ros, "_cmd_joints"):
                ros._cmd_joints = q_cmd.copy()
            if hasattr(ros, "_last_sent_joints"):
                ros._last_sent_joints = q_cmd.astype(np.float32)

    if hasattr(ros, "_publish_joint_command"):
        ros._publish_joint_command(q_cmd)


def _joint_step_sequence(args) -> list[float]:
    delta = float(args.joint_delta)
    if args.joint_cumulative:
        return [delta for _ in range(max(1, int(args.repeat)))]

    values = []
    for i in range(max(1, int(args.repeat))):
        values.append(delta if i % 2 == 0 else -delta)
    return values


def _run_joint_online(args) -> int:
    from pp_proj.rl_agent.ros_manager import RosManager

    project_root = _project_root()
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    out_path = Path(args.output) if args.output else log_dir / "joint_chain_live.log"

    joint_name = args.joint_test
    joint_idx = JOINT_NAMES.index(joint_name)

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        ros.get_logger().info("Attendo SimulationManager per diagnostica joint-chain...")
        ros.wait_for_simulation_manager(timeout=30.0)
        ros.reset_episode()
        _wait_realtime(ros, args.control_dt, args.initial_settle_steps)

        q_start, ok = ros.get_actual_joints()
        if not ok:
            q_start = HOME_QPOS.astype(np.float64).copy()
        q_ref = _clip_joints(np.asarray(q_start, dtype=np.float64))
        ep_start_sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")

        with out_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(
                "# Live joint-chain diagnostic: direct joint command -> Gazebo PID -> joint/pose feedback.\n"
            )
            log.write(
                "# [step] | sim_time t_diag | joint delta | q_ref sent_j act_j joint_err "
                "| fk_sent pose_after fk_actual fk_actual_err\n\n"
            )

            print("# online joint-chain diagnostic")
            print(f"# log={out_path}")
            print(f"# joint={joint_name} idx={joint_idx} start={_fmt(q_ref)}")
            print(f"# joint_delta={args.joint_delta:+.5f} cumulative={int(args.joint_cumulative)}")
            print()

            for step, delta in enumerate(_joint_step_sequence(args), start=1):
                q_cmd = q_ref.copy()
                q_cmd[joint_idx] += float(delta)
                q_cmd = _clip_joints(q_cmd)

                _publish_joint_hold(ros, q_cmd, args.control_dt, args.settle_steps)

                raw_after = ros.get_full_state()
                pose_after = _pose_from_state(raw_after)
                actual_joints, joints_ok = ros.get_actual_joints()
                if not joints_ok:
                    actual_joints = np.full(6, np.nan, dtype=np.float64)
                actual_joints = np.asarray(actual_joints, dtype=np.float64)

                joint_err = (
                    _wrap_pi(actual_joints - q_cmd)
                    if np.all(np.isfinite(actual_joints))
                    else np.full(6, np.nan, dtype=np.float64)
                )

                fk_sent_pos, fk_sent_rpy = kin.forward_kinematics(q_cmd, world_frame=True)
                fk_sent = np.concatenate([fk_sent_pos, _wrap_pi(fk_sent_rpy)]).astype(np.float64)

                if np.all(np.isfinite(actual_joints)):
                    fk_actual_pos, fk_actual_rpy = kin.forward_kinematics(actual_joints, world_frame=True)
                    fk_actual = np.concatenate([fk_actual_pos, _wrap_pi(fk_actual_rpy)]).astype(np.float64)
                    _, _, fk_actual_err = _tracking_error(fk_actual, pose_after)
                else:
                    fk_actual = np.full(6, np.nan, dtype=np.float64)
                    fk_actual_err = np.full(6, np.nan, dtype=np.float64)

                sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")
                t_diag = sim_time - ep_start_sim_time if np.isfinite(sim_time) and np.isfinite(ep_start_sim_time) else float("nan")

                line = (
                    f"[step={step:03d}]"
                    f" | sim_time={sim_time:.5f} t_diag={t_diag:.5f}"
                    f" | joint={joint_name} delta={delta:+.5f}"
                    f" | q_ref={_fmt(q_ref)} sent_j={_fmt(q_cmd)} act_j={_fmt(actual_joints)}"
                    f" joint_err={_fmt(joint_err)}"
                    f" | fk_sent={_fmt(fk_sent)} pose_after={_fmt(pose_after)}"
                    f" fk_actual={_fmt(fk_actual)} fk_actual_err={_fmt(fk_actual_err)}"
                    "\n"
                )
                log.write(line)

                print(
                    f"[{step:03d}] joint={joint_name} delta={delta:+.4f} "
                    f"sent={q_cmd[joint_idx]:+.4f} act={actual_joints[joint_idx]:+.4f} "
                    f"err={joint_err[joint_idx]:+.4f}"
                )

                if args.joint_cumulative:
                    q_ref = q_cmd
                else:
                    q_ref = actual_joints.copy() if np.all(np.isfinite(actual_joints)) else q_cmd

        print()
        print(f"# salvato: {out_path}")
        return 0
    finally:
        ros_manager.close()


def _run_online(args) -> int:
    if args.disable_freeze:
        import pp_proj.ros_nodes.ros_interface as ros_interface_module
        ros_interface_module.FREEZE_AFTER_RACKET_HIT = False

    from pp_proj.rl_agent.ros_manager import RosManager

    project_root = _project_root()
    log_dir = project_root / "logs"
    log_dir.mkdir(exist_ok=True)
    out_path = Path(args.output) if args.output else log_dir / "action_chain_live.log"

    if args.action:
        actions = [np.asarray(args.action, dtype=np.float64)]
    else:
        actions = _action_sequence(args.sequence)
    actions = actions * max(1, int(args.repeat))

    ros_manager = RosManager()
    ros = ros_manager.get_node()

    try:
        ros.get_logger().info("Attendo SimulationManager per diagnostica action-chain...")
        ros.wait_for_simulation_manager(timeout=30.0)
        ros.reset_episode()
        _wait_realtime(ros, args.control_dt, args.initial_settle_steps)

        raw_state = ros.get_full_state()
        current_pose = _pose_from_state(raw_state)
        target_pose_cmd = current_pose.copy()
        if args.preserve_orientation:
            target_pose_cmd[:3] = np.clip(target_pose_cmd[:3], POSE_LOW[:3], POSE_HIGH[:3])
        else:
            target_pose_cmd = np.clip(target_pose_cmd, POSE_LOW, POSE_HIGH)

        filtered_action = np.zeros(ACTION_DIM, dtype=np.float64)
        ep_start_sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")

        with out_path.open("w", encoding="utf-8", buffering=1) as log:
            log.write(
                "# Live action-chain diagnostic: synthetic action -> cartesian delta "
                "-> target pose -> IK -> rate-limited joint command -> Gazebo PID -> feedback.\n"
            )
            log.write(
                "# [step] | sim_time t_diag | tracking | action_raw action_delta action_cmd "
                "| target_prev target_cmd | ik_j sent_j act_j joint_err "
                "| pose_before pose_after pose_err | fk_sent fk_sent_err | fk_actual fk_actual_err\n\n"
            )

            print(f"# online action-chain diagnostic")
            print(f"# log={out_path}")
            print(f"# start_pose={_fmt(target_pose_cmd)}")
            print(f"# action_scale={args.action_scale:.5f} action_alpha={args.action_alpha:.5f}")
            print(f"# preserve_orientation={int(args.preserve_orientation)} tracking_gate={int(args.tracking_gate)}")
            print(f"# direct_joint_command={int(args.direct_joint_command)}")
            print(f"# disable_freeze={int(args.disable_freeze)}")
            print()

            for step, action_raw in enumerate(actions, start=1):
                raw_state = ros.get_full_state()
                pose_before = _pose_from_state(raw_state)
                track_pos_err, track_rot_err, _ = _tracking_error(
                    pose_before,
                    target_pose_cmd,
                )
                if args.preserve_orientation:
                    tracking_ok = track_pos_err <= args.track_pos_tol
                else:
                    tracking_ok = (
                        track_pos_err <= args.track_pos_tol
                        and track_rot_err <= args.track_rot_tol
                    )

                target_prev = target_pose_cmd.copy()
                action_raw = np.clip(np.asarray(action_raw, dtype=np.float64).reshape(ACTION_DIM), -1.0, 1.0)
                alpha = float(np.clip(args.action_alpha, 0.0, 1.0))
                filtered_action = (1.0 - alpha) * filtered_action + alpha * action_raw
                action_cmd = filtered_action.copy()
                if args.preserve_orientation:
                    action_cmd[3:] = 0.0

                target_updated = (not args.tracking_gate) or tracking_ok
                if target_updated:
                    target_pose_cmd = _apply_delta_to_target(
                        target_pose_cmd,
                        action_cmd,
                        args.action_scale,
                        preserve_orientation=args.preserve_orientation,
                    ).astype(np.float64)
                else:
                    action_cmd = np.zeros(ACTION_DIM, dtype=np.float64)
                    filtered_action *= 0.5

                actual_before, joints_ok_before = ros.get_actual_joints()
                ref_for_predict = (
                    ros.get_last_sent_joints().astype(np.float64)
                    if joints_ok_before
                    else HOME_QPOS.copy()
                )
                ik_joints, expected_sent = _rate_limited_joint_command(target_pose_cmd, ref_for_predict)

                if args.direct_joint_command:
                    _publish_joint_command_and_update_ref(ros, expected_sent)
                    sent_joints = expected_sent.astype(np.float64)
                else:
                    ros.send_command(target_pose_cmd)
                    sent_joints = ros.get_last_sent_joints().astype(np.float64)
                _wait_realtime(ros, args.control_dt, args.settle_steps)

                raw_after = ros.get_full_state()
                pose_after = _pose_from_state(raw_after)
                actual_joints, joints_ok = ros.get_actual_joints()
                if not joints_ok:
                    actual_joints = np.full(6, np.nan, dtype=np.float64)
                actual_joints = np.asarray(actual_joints, dtype=np.float64)

                joint_err = (
                    _wrap_pi(actual_joints - sent_joints)
                    if np.all(np.isfinite(actual_joints))
                    else np.full(6, np.nan, dtype=np.float64)
                )
                _, _, pose_err = _tracking_error(pose_after, target_pose_cmd)
                fk_pos, fk_rpy = kin.forward_kinematics(sent_joints, world_frame=True)
                fk_sent = np.concatenate([fk_pos, _wrap_pi(fk_rpy)]).astype(np.float64)
                _, _, fk_sent_err = _tracking_error(fk_sent, target_pose_cmd)

                if np.all(np.isfinite(actual_joints)):
                    fk_actual_pos, fk_actual_rpy = kin.forward_kinematics(actual_joints, world_frame=True)
                    fk_actual = np.concatenate([fk_actual_pos, _wrap_pi(fk_actual_rpy)]).astype(np.float64)
                    _, _, fk_actual_err = _tracking_error(fk_actual, pose_after)
                else:
                    fk_actual = np.full(6, np.nan, dtype=np.float64)
                    fk_actual_err = np.full(6, np.nan, dtype=np.float64)

                sim_time = ros.get_sim_time() if hasattr(ros, "get_sim_time") else float("nan")
                t_diag = sim_time - ep_start_sim_time if np.isfinite(sim_time) and np.isfinite(ep_start_sim_time) else float("nan")
                action_delta = _action_to_delta(action_cmd, args.action_scale)

                line = (
                    f"[step={step:03d}]"
                    f" | sim_time={sim_time:.5f} t_diag={t_diag:.5f}"
                    f" | target_updated={int(target_updated)} tracking_ok={int(tracking_ok)}"
                    f" track_pos_err={track_pos_err:.5f} track_rot_err={track_rot_err:.5f}"
                    f" | action_raw={_fmt(action_raw)} action_delta={_fmt(action_delta)} action_cmd={_fmt(action_cmd)}"
                    f" | target_prev={_fmt(target_prev)} target_cmd={_fmt(target_pose_cmd)}"
                    f" | ik_j={_fmt(ik_joints)} expected_sent={_fmt(expected_sent)} sent_j={_fmt(sent_joints)}"
                    f" act_j={_fmt(actual_joints)} joint_err={_fmt(joint_err)}"
                    f" | pose_before={_fmt(pose_before)} pose_after={_fmt(pose_after)} pose_err={_fmt(pose_err)}"
                    f" | fk_sent={_fmt(fk_sent)} fk_sent_err={_fmt(fk_sent_err)}"
                    f" | fk_actual={_fmt(fk_actual)} fk_actual_err={_fmt(fk_actual_err)}"
                    "\n"
                )
                log.write(line)

                print(
                    f"[{step:03d}] upd={int(target_updated)} ok={int(tracking_ok)} "
                    f"target={_fmt(target_pose_cmd)} sent={_fmt(sent_joints)} "
                    f"act={_fmt(actual_joints)} joint_err={_fmt(joint_err)}"
                )

                if args.pause > 0.0:
                    time.sleep(args.pause)

        print()
        print(f"# salvato: {out_path}")
        return 0
    finally:
        ros_manager.close()


def _iter_diag_rows(path: Path, limit: int | None):
    count = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.startswith("[ep="):
                continue

            step_match = _STEP_RE.search(line)
            flag_match = _FLAG_RE.search(line)
            fields = {m.group("name"): _parse_vec(m.group("values")) for m in _FIELD_RE.finditer(line)}

            required = {"action_cmd", "target_cmd", "sent_j"}
            if step_match is None or flag_match is None or not required.issubset(fields):
                continue

            yield {
                "ep": int(step_match.group("ep")),
                "step": int(step_match.group("step")),
                "target_updated": bool(int(flag_match.group("target_updated"))),
                "tracking_ok": bool(int(flag_match.group("tracking_ok"))),
                "action_cmd": fields["action_cmd"],
                "target_cmd": fields["target_cmd"],
                "sent_j": fields["sent_j"],
            }

            count += 1
            if limit is not None and count >= limit:
                return


def _run_from_log(args) -> int:
    path = Path(args.from_log)
    if not path.exists():
        raise FileNotFoundError(path)

    q_ref = None
    max_abs_sent_err = 0.0
    rows = 0

    print("# diag_obs_actions replay")
    print(f"# log={path}")
    print("# Note: the first replayed command is seeded from the first logged sent_j.")
    print()

    for row in _iter_diag_rows(path, args.limit):
        logged_sent = row["sent_j"].astype(np.float64)

        if q_ref is None:
            q_ref = logged_sent.copy()
            print(
                f"[ep={row['ep']:03d} step={row['step']:03d}] seed sent_j={_fmt(logged_sent)}"
            )
            continue

        ik_joints, q_cmd = _rate_limited_joint_command(row["target_cmd"], q_ref)
        fk_pos, fk_rpy = kin.forward_kinematics(q_cmd, world_frame=True)
        fk_pose = np.concatenate([fk_pos, _wrap_pi(fk_rpy)]).astype(np.float64)
        pos_err, rot_err, _ = _tracking_error(fk_pose, row["target_cmd"])
        sent_err = _wrap_pi(q_cmd - logged_sent)
        max_abs_sent_err = max(max_abs_sent_err, float(np.max(np.abs(sent_err))))
        rows += 1

        print(
            f"[ep={row['ep']:03d} step={row['step']:03d}] "
            f"upd={int(row['target_updated'])} ok={int(row['tracking_ok'])} "
            f"sent_replay={_fmt(q_cmd)} logged={_fmt(logged_sent)} "
            f"sent_err={_fmt(sent_err)} fk_pos_err={pos_err:.5f} fk_rot_err={rot_err:.5f}"
        )

        if args.verbose:
            print(f"  target_cmd={_fmt(row['target_cmd'])}")
            print(f"  ik_joints ={_fmt(ik_joints)}")

        q_ref = q_cmd

    print()
    print(f"# replayed_rows={rows} max_abs_sent_err={max_abs_sent_err:.6f}")
    return 0


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Diagnostica della catena action -> target cartesiano -> IK -> joint command -> PID Gazebo."
    )
    parser.add_argument(
        "--online",
        action="store_true",
        help="Esegue la diagnostica live su Gazebo partendo da reset_episode.",
    )
    parser.add_argument(
        "--joint-test",
        choices=JOINT_NAMES,
        help="Diagnostica live diretta di un joint: bypassa target cartesiano e IK.",
    )
    parser.add_argument(
        "--joint-delta",
        type=float,
        default=0.1,
        help="Delta radiante applicato al joint selezionato da --joint-test.",
    )
    parser.add_argument(
        "--joint-cumulative",
        action="store_true",
        help="Con --repeat accumula il delta nella stessa direzione invece di alternare +/-.",
    )
    parser.add_argument("--action-scale", type=float, default=0.05)
    parser.add_argument("--action-alpha", type=float, default=1.0)
    parser.add_argument("--control-dt", type=float, default=0.02)
    parser.add_argument(
        "--allow-orientation-actions",
        action="store_true",
        help="Replica il runner con orientazione libera. Di default conserva roll/pitch/yaw.",
    )
    parser.add_argument(
        "--tracking-gate",
        action="store_true",
        help="Replica anche il tracking gate del runner: il target si aggiorna solo se il robot sta inseguendo bene.",
    )
    parser.add_argument(
        "--direct-joint-command",
        action="store_true",
        help=(
            "In --online calcola comunque target/IK/rate-limit, ma pubblica direttamente "
            "i joint invece di passare da RosInterface.send_command(). Utile per evitare "
            "il freeze post-hit nei test diagnostici."
        ),
    )
    parser.add_argument(
        "--disable-freeze",
        action="store_true",
        help=(
            "Solo in --online diagnostico: disabilita il freeze post-racket_hit di "
            "RosInterface.send_command(), per confrontare send_command con il comando diretto."
        ),
    )
    parser.add_argument("--track-pos-tol", type=float, default=0.06)
    parser.add_argument("--track-rot-tol", type=float, default=0.08)
    parser.add_argument(
        "--action",
        type=float,
        nargs=6,
        help="Azione singola normalizzata [x y z roll pitch yaw]. Se assente usa casi sintetici.",
    )
    parser.add_argument(
        "--sequence",
        choices=["default", "axes", "box", "orientation"],
        default="axes",
        help="Sequenza sintetica usata in --online quando --action non e' specificata.",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--initial-settle-steps", type=int, default=5)
    parser.add_argument(
        "--settle-steps",
        type=int,
        default=6,
        help="Step simulazione dopo ogni comando prima di leggere il feedback.",
    )
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--output", help="Percorso log live. Default: logs/action_chain_live.log")
    parser.add_argument(
        "--start-joints",
        type=float,
        nargs=6,
        default=HOME_QPOS.tolist(),
        help="Joint iniziali usati come riferimento del rate limiter.",
    )
    parser.add_argument(
        "--from-log",
        help="Rilegge un diag_obs_actions.log e ricostruisce target_cmd -> sent_j.",
    )
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--verbose", action="store_true")

    args = parser.parse_args()
    args.preserve_orientation = not args.allow_orientation_actions
    return args


def main() -> int:
    args = _parse_args()
    if args.joint_test:
        return _run_joint_online(args)
    if args.online:
        return _run_online(args)
    if args.from_log:
        return _run_from_log(args)
    return _run_synthetic(args)


if __name__ == "__main__":
    raise SystemExit(main())
