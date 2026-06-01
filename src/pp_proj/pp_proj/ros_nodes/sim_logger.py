import os
from pathlib import Path
import numpy as np
from pp_proj.launch.config import (
    START_POSE_DIST_WARN,
    BOUNCE_DIST_WARN,
    OBS_BALL_DIST_WARN,
    OBS_RACKET_DIST_WARN,
)

_HEADER = '# format: [shot=N] | exp=[x,y,z] act=[x,y,z] delta=[dx,dy,dz] dist=Dm\n\n'


class SimLogger:
    """Single logger for all simulation accuracy events.

    Files (all overwritten at each run):
      start_pose.log    — first ball pose vs expected p0
      bounce.log        — bounce point vs expected target
      obs_comparison.log — per-step: ball and racket pose seen by env vs ros_interface snapshot
    """

    def __init__(self, logger, log_dir: str = None):
        if log_dir is None:
            log_dir = Path(__file__).resolve().parents[4] / 'logs'
        else:
            log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self._logger = logger

        self._f_start = open(os.path.join(log_dir, 'start_pose.log'), 'w', buffering=1)
        self._f_start.write('# Ball start pose accuracy\n' + _HEADER)

        self._f_bounce = open(os.path.join(log_dir, 'bounce.log'), 'w', buffering=1)
        self._f_bounce.write('# Ball bounce accuracy\n' + _HEADER)

        self._f_obs = open(os.path.join(log_dir, 'obs_comparison.log'), 'w', buffering=1)
        self._f_obs.write(
            '# Obs comparison: env (get_state) vs ros_interface snapshot (post step_sim)\n'
            '# format: [ep=N step=M] | ball: env=[x,y,z] ros=[x,y,z] dist=Dm'
            ' | rack_pos: env=[x,y,z] ros=[x,y,z] dist=Dm'
            ' | rack_rpy: env=[r,p,y] ros=[r,p,y] dist=Drad\n\n'
        )

        self._f_reward = open(os.path.join(log_dir, 'reward.log'), 'w', buffering=1)
        self._f_reward.write(
            '# Per-step reward breakdown\n'
            '# format: [shot=N step=M] total=X done=B'
            ' | hit=X shape=X appr=X vx=X z=X term=X\n\n'
        )

        self._f_contacts = open(os.path.join(log_dir, 'contacts.log'), 'w', buffering=1)
        self._f_contacts.write(
            '# Contact events per episode\n'
            '# format: [shot=N step=M] <object>  [DONE: reason]\n\n'
        )

    # ------------------------------------------------------------------ #

    def log_start_pose(self, shot: int, expected: np.ndarray, actual: np.ndarray):
        delta = actual - expected
        dist = np.linalg.norm(delta)
        self._f_start.write(
            f'[shot={shot:4d}] | '
            f'exp={np.round(expected, 3).tolist()} '
            f'act={np.round(actual, 3).tolist()} '
            f'delta=[{delta[0]:+.3f}, {delta[1]:+.3f}, {delta[2]:+.3f}] '
            f'dist={dist:.3f}m\n'
        )
        if dist > START_POSE_DIST_WARN:
            self._logger.warning(
                f'[start_pose shot={shot}] distanza elevata: {dist:.3f}m > {START_POSE_DIST_WARN}m'
            )

    def log_bounce(self, shot: int, expected: np.ndarray, actual: np.ndarray):
        delta = actual - expected
        dist = np.linalg.norm(delta)
        self._f_bounce.write(
            f'[shot={shot:4d}] | '
            f'exp={np.round(expected, 3).tolist()} '
            f'act={np.round(actual, 3).tolist()} '
            f'delta=[{delta[0]:+.3f}, {delta[1]:+.3f}, {delta[2]:+.3f}] '
            f'dist={dist:.3f}m\n'
        )
        if dist > BOUNCE_DIST_WARN:
            self._logger.warning(
                f'[bounce shot={shot}] distanza elevata: {dist:.3f}m > {BOUNCE_DIST_WARN}m'
            )

    def log_obs(
        self,
        ep: int,
        step: int,
        ball_env: np.ndarray,
        ball_ros: np.ndarray,
        rack_pos_env: np.ndarray,
        rack_pos_ros: np.ndarray,
        rack_rpy_env: np.ndarray,
        rack_rpy_ros: np.ndarray,
    ):
        ball_dist = np.linalg.norm(ball_env - ball_ros)
        rack_pos_dist = np.linalg.norm(rack_pos_env - rack_pos_ros)
        rack_rpy_dist = np.linalg.norm(rack_rpy_env - rack_rpy_ros)

        self._f_obs.write(
            f'[ep={ep:4d} step={step:3d}] | '
            f'ball: env={np.round(ball_env, 3).tolist()} ros={np.round(ball_ros, 3).tolist()} dist={ball_dist:.4f}m | '
            f'rack_pos: env={np.round(rack_pos_env, 3).tolist()} ros={np.round(rack_pos_ros, 3).tolist()} dist={rack_pos_dist:.4f}m | '
            f'rack_rpy: env={np.round(rack_rpy_env, 3).tolist()} ros={np.round(rack_rpy_ros, 3).tolist()} dist={rack_rpy_dist:.4f}rad\n'
        )
        if ball_dist > OBS_BALL_DIST_WARN:
            self._logger.warning(
                f'[obs ep={ep} step={step}] ball env≠ros: {ball_dist:.4f}m > {OBS_BALL_DIST_WARN}m'
            )
        if rack_pos_dist > OBS_RACKET_DIST_WARN:
            self._logger.warning(
                f'[obs ep={ep} step={step}] racket_pos env≠ros: {rack_pos_dist:.4f}m > {OBS_RACKET_DIST_WARN}m'
            )

    def log_contact(self, shot: int, ep_step: int, obj: str, done: bool, reason: str = ''):
        suffix = f'  DONE: {reason}' if done else ''
        self._f_contacts.write(
            f'[shot={shot:4d} step={ep_step:3d}] {obj:<12}{suffix}\n'
        )

    def log_reward(self, shot: int, ep_step: int, bd: dict,
                   steps_executed: int = None, n_steps: int = None):
        if not bd:
            return
        sub = f' sub={steps_executed}/{n_steps}' if steps_executed is not None else ''
        total = float(bd.get('total', 0.0))
        done = bool(bd.get('done', False))
        hit_bonus = float(bd.get('hit_bonus', 0.0))
        dist_shaping = float(bd.get('dist_shaping', 0.0))
        approach = float(bd.get('approach', 0.0))
        vx_toward = float(bd.get('vx_toward', 0.0))
        z_safe = float(bd.get('z_safe', 0.0))
        terminal = float(bd.get('terminal', 0.0))
        self._f_reward.write(
            f'[shot={shot:4d} step={ep_step:3d}]{sub} '
            f'total={total:+.4f} done={done} | '
            f'hit={hit_bonus:+.4f} '
            f'shape={dist_shaping:+.4f} '
            f'appr={approach:+.4f} '
            f'vx={vx_toward:+.4f} '
            f'z={z_safe:+.4f} '
            f'term={terminal:+.4f}\n'
        )

    # ------------------------------------------------------------------ #

    def close(self):
        for f in (self._f_start, self._f_bounce, self._f_obs, self._f_reward, self._f_contacts):
            if f and not f.closed:
                f.close()

    def __del__(self):
        self.close()
