from __future__ import annotations

from pathlib import Path
import numpy as np


class SimLogger:
    """Small file logger used by SimulationManager and Referee.

    It writes only structured files. Runtime warnings are intentionally avoided:
    if a value is wrong enough to matter, the caller should raise.
    """

    def __init__(self, logger=None, log_dir: str | Path | None = None):
        del logger
        self._dir = Path(log_dir) if log_dir is not None else Path(__file__).resolve().parents[4] / 'logs'
        self._dir.mkdir(parents=True, exist_ok=True)

        self._start = self._open('start_pose.log', '# [shot] expected actual delta dist_m\n')
        self._bounce = self._open('bounce.log', '# [shot] expected actual delta dist_m\n')
        self._obs = self._open('obs_comparison.log', '# [ep step] ball_dist_m racket_pos_dist_m racket_rpy_dist_rad\n')
        self._reward = self._open('reward.log', '# [shot step] total done reward_terms\n')
        self._contacts = self._open('contacts.log', '# [shot step] object done reason\n')

    def log_start_pose(self, shot: int, expected: np.ndarray, actual: np.ndarray):
        self._log_vector_distance(self._start, shot, expected, actual)

    def log_bounce(self, shot: int, expected: np.ndarray, actual: np.ndarray):
        self._log_vector_distance(self._bounce, shot, expected, actual)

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
        ball_dist = float(np.linalg.norm(np.asarray(ball_env) - np.asarray(ball_ros)))
        pos_dist = float(np.linalg.norm(np.asarray(rack_pos_env) - np.asarray(rack_pos_ros)))
        rpy_dist = float(np.linalg.norm(np.asarray(rack_rpy_env) - np.asarray(rack_rpy_ros)))
        self._obs.write(f'[{ep:4d} {step:4d}] {ball_dist:.6f} {pos_dist:.6f} {rpy_dist:.6f}\n')

    def log_contact(self, shot: int, ep_step: int, obj: str, done: bool, reason: str = ''):
        self._contacts.write(f'[{shot:4d} {ep_step:4d}] {obj} {bool(done)} {reason}\n')

    def log_reward(self, shot: int, ep_step: int, bd: dict, steps_executed: int | None = None, n_steps: int | None = None):
        del steps_executed, n_steps
        if not bd:
            return
        total = float(bd.get('total', 0.0))
        done = bool(bd.get('done', False))
        terms = ' '.join(f'{key}={float(value):+.4f}' for key, value in sorted(bd.items()) if key not in {'total', 'done'})
        self._reward.write(f'[{shot:4d} {ep_step:4d}] total={total:+.4f} done={done} {terms}\n')

    def close(self):
        for handle in (self._start, self._bounce, self._obs, self._reward, self._contacts):
            if not handle.closed:
                handle.close()

    def __del__(self):
        self.close()

    def _open(self, name: str, header: str):
        handle = open(self._dir / name, 'w', buffering=1)
        handle.write(header)
        return handle

    @staticmethod
    def _log_vector_distance(handle, shot: int, expected: np.ndarray, actual: np.ndarray):
        expected = np.asarray(expected, dtype=np.float64).reshape(3)
        actual = np.asarray(actual, dtype=np.float64).reshape(3)
        delta = actual - expected
        dist = float(np.linalg.norm(delta))
        handle.write(
            f'[{shot:4d}] '
            f'exp={np.round(expected, 4).tolist()} '
            f'act={np.round(actual, 4).tolist()} '
            f'delta={np.round(delta, 4).tolist()} '
            f'dist={dist:.6f}\n'
        )