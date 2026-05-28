from collections import deque
import time
from stable_baselines3.common.callbacks import BaseCallback


class RollingFPSCallback(BaseCallback):
    """Reports training throughput (env-steps/sec) over a rolling time window.

    Uses a fixed time window instead of an episode count so eval pauses
    don't distort the measurement: _on_step is never called during evaluation,
    so the window naturally contains only real training time.
    """

    def __init__(self, window_seconds: float = 60.0, verbose: int = 0):
        super().__init__(verbose)
        self.window_seconds = window_seconds
        self._events: deque = deque()  # (timestamp, n_steps)

    def _on_training_start(self) -> None:
        self._events.clear()

    def _on_step(self) -> bool:
        now = time.perf_counter()
        n_steps = len(self.locals.get("infos", [])) or 1
        self._events.append((now, n_steps))

        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

        if len(self._events) >= 2:
            span = self._events[-1][0] - self._events[0][0]
            fps = sum(s for _, s in self._events) / span if span > 0 else 0.0
        else:
            fps = 0.0

        self.logger.record("rollout/rolling_fps", fps)
        return True
