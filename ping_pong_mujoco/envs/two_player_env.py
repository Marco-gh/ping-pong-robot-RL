"""
TwoPlayerPingPongEnv — rally-based two-player wrapper around ping_pong_two_player.xml.

The same RL policy alternates between robot A (x>0) and robot B (x<0).
The rally continues across valid returns and ends on a fault or out-of-bounds
ball.

Observation / action space: identical to PingPongEnv (18-D cartesian).
Robot B receives a mirrored copy of the observation so the same trained weights
can be used for both sides.

Sensor layout (ping_pong_two_player.xml):
  0-1   ball_pos / ball_vel          (shared)
  2-12  robot A  (racket_pos, quat, joints, contact, vel, angvel)
  13-23 robot B  (same structure, _b suffix)
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import NamedTuple, Optional

import mujoco
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from scipy.spatial.transform import Rotation as _Rotation

from ping_pong_mujoco.envs.ping_pong_env import (
    _quat_to_rpy,
    TABLE_Z, NET_Z,
    OOB_X, OOB_Y, OOB_Z,
    RACKET_X, RACKET_Y, RACKET_Z,
    RACKET_ROLL, RACKET_PITCH, RACKET_YAW,
    JOINT_LOW, JOINT_HIGH,
    CART_DELTA_POS, CART_DELTA_ROT,
    JOINTS_DELTA_BOUND,
    HOME_QPOS,
    W_APPROACH, W_PROXIMITY, PROXIMITY_SCALE,
    W_CONTACT, W_BALL_VEL_X,
    W_NET_CROSS, W_OPP_APPROACH, OPP_APPROACH_SCALE,
    W_LANDING, W_ALIVE,
    PENALTY_OOB, PENALTY_FLOOR, PENALTY_ARM_HIT,
    PENALTY_DOUBLE_BOUNCE, PENALTY_DOUBLE_HIT,
    PENALTY_RACKET_TABLE, PENALTY_RACKET_TORSO,
    EDGE_FOUL_THRESHOLD,
    _SPAWN_X, _SPAWN_Y, _SPAWN_Z, _LAND_X, _LAND_Y, _T_FLIGHT,
    LAUNCH_SPIN, _G,
    _OBS_DIM_BASE,
)

# ── Robot B sensor indices (in ping_pong_two_player.xml) ───────────────────
_SENS_B_RACKET_POS    = 13
_SENS_B_RACKET_QUAT   = 14
_SENS_B_Q_WAIST       = 15
_SENS_B_Q_Z_WRIST     = 20
_SENS_B_CONTACT       = 21
_SENS_B_RACKET_VEL    = 22
_SENS_B_RACKET_ANGVEL = 23

# Returning to home in the same physics tick as a racket contact can create a
# second, artificial hit.  The robot is deactivated immediately, then starts
# the home motion only after the ball has cleared the racket.
HOME_RETURN_CLEARANCE = 0.25  # m
SUCCESS_LANDING_COUNT = 2     # one complete table-to-table exchange

# Visual self-play stabilizer.  The one-player policy was trained for one
# return, so repeated real contacts can accumulate spin and lateral velocity
# well outside its training distribution.  A gently assisted outgoing arc
# keeps the demonstration in that distribution and on the opponent table.
RALLY_TARGET_X = (0.35, 1.05)
RALLY_TARGET_Y = (-0.45, 0.45)
RALLY_FLIGHT_TIME = (0.48, 0.60)

class _TwoPlayerCR(NamedTuple):
    """Contact events over one control period, for both robots."""
    racket_a:       bool
    arm_a:          bool
    racket_table_a: bool
    racket_torso_a: bool
    racket_b:       bool
    arm_b:          bool
    racket_table_b: bool
    racket_torso_b: bool
    floor:          bool
    table_a:        bool   # ball touched A's table (x>0)
    table_b:        bool   # ball touched B's table (x<0)
    normal_a:       Optional[np.ndarray]   # first racket-A contact normal this step
    normal_b:       Optional[np.ndarray]   # first racket-B contact normal this step


class TwoPlayerPingPongEnv(gym.Env):
    """
    Two-player visual environment using one policy in each robot's local frame.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        model_path: Optional[str] = None,
        max_episode_steps: int = 1000,
        control_freq_hz: int = 50,
        sim_freq_hz: int = 1000,
        render_mode: Optional[str] = None,
        seed: Optional[int] = None,
        realtime_factor: float = 0.0,
        difficulty: float = 1.0,
        terminate_on_faults: bool = False,
        rally_assist: bool = False,
    ):
        super().__init__()

        if model_path is None:
            model_path = str(
                Path(__file__).resolve().parents[1] / "models" / "ping_pong_two_player.xml"
            )

        self.model = mujoco.MjModel.from_xml_path(model_path)
        self.data  = mujoco.MjData(self.model)

        def _gid(name: str) -> int:
            return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, name)

        # Geom IDs
        self._ball_geom_id        = _gid("ball")
        self._racket_a_geom_id    = _gid("racket_geom")
        self._racket_b_geom_id    = _gid("racket_geom_b")
        self._floor_geom_id       = _gid("floor")
        self._table_a_geom_id     = _gid("table_own")
        self._table_b_geom_id     = _gid("table_opp")
        self._arm_a_geom_ids      = frozenset(
            _gid(n) for n in ("torso_col", "upper_arm_geom", "lower_arm_geom", "handle_geom")
        )
        self._arm_b_geom_ids      = frozenset(
            _gid(n) for n in ("torso_col_b", "upper_arm_geom_b", "lower_arm_geom_b", "handle_geom_b")
        )
        self._torso_a_geom_id     = _gid("torso_col")
        self._torso_b_geom_id     = _gid("torso_col_b")

        # Sensor slices — robot A (reuse original sensor indices 0-12)
        _m = self.model
        self._sl_ball_pos       = slice(_m.sensor_adr[0],  _m.sensor_adr[0]  + 3)
        self._sl_ball_vel       = slice(_m.sensor_adr[1],  _m.sensor_adr[1]  + 3)
        self._sl_racket_pos_a   = slice(_m.sensor_adr[2],  _m.sensor_adr[2]  + 3)
        self._sl_racket_quat_a  = slice(_m.sensor_adr[3],  _m.sensor_adr[3]  + 4)
        self._sl_racket_vel_a   = slice(_m.sensor_adr[11], _m.sensor_adr[11] + 3)
        self._sl_racket_angvel_a= slice(_m.sensor_adr[12], _m.sensor_adr[12] + 3)

        # Sensor slices — robot B (sensor indices 13-23)
        self._sl_racket_pos_b   = slice(_m.sensor_adr[13], _m.sensor_adr[13] + 3)
        self._sl_racket_quat_b  = slice(_m.sensor_adr[14], _m.sensor_adr[14] + 4)
        self._sl_racket_vel_b   = slice(_m.sensor_adr[22], _m.sensor_adr[22] + 3)
        self._sl_racket_angvel_b= slice(_m.sensor_adr[23], _m.sensor_adr[23] + 3)

        # Timing
        self.max_episode_steps    = max_episode_steps
        self._sim_steps_per_ctrl  = int(sim_freq_hz / control_freq_hz)
        self._ctrl_dt             = 1.0 / control_freq_hz
        self._realtime_factor     = realtime_factor
        self._difficulty: float   = float(np.clip(difficulty, 0.0, 2.0))
        # The single-player policy was not trained to avoid a second robot.
        # In visual rally mode, keep incidental arm/table contacts visible but
        # do not reset the exchange before the other robot can reply.
        self._terminate_on_faults = terminate_on_faults
        self._rally_assist = rally_assist
        self._rng                 = np.random.default_rng(seed)

        # Action scaling (cartesian only)
        self._act_low  = np.array([-CART_DELTA_POS]*3 + [-CART_DELTA_ROT]*3, dtype=np.float32)
        self._act_high = np.array([ CART_DELTA_POS]*3 + [ CART_DELTA_ROT]*3, dtype=np.float32)

        # Spaces
        self.action_space      = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf,
                                            shape=(_OBS_DIM_BASE,), dtype=np.float32)

        # Rendering
        self.render_mode    = render_mode
        self._renderer      = None
        self._last_render_t = 0.0
        self._render_dt     = 1.0 / 30
        if render_mode == "human":
            self._init_renderer()

        # Episode state (initialised in reset)
        self._step_count = 0
        self._pending_home: Optional[str] = None
        self._prev_ball_x: float = 0.0

    # ════════════════════════════════════════════════════════════════════════
    # Public API
    # ════════════════════════════════════════════════════════════════════════

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        mujoco.mj_resetData(self.model, self.data)

        # Both arms start from the same learned HOME_QPOS.  For B this pose is
        # automatically mirrored by the base transform in the XML.
        self.data.qpos[7:13]  = HOME_QPOS
        self.data.qpos[13:19] = HOME_QPOS
        self.data.ctrl[0:6]   = HOME_QPOS
        self.data.ctrl[6:12]  = HOME_QPOS

        # Spawn ball on A's side (same trajectory as single-player)
        bx, by, bz, vx, vy, vz, spin_lim, _ = self._sample_trajectory()
        self.data.qpos[0:3] = [bx, by, bz]
        self.data.qpos[3:7] = [1, 0, 0, 0]
        self.data.qvel[0:3] = [vx, vy, vz]
        wx = self._rng.uniform(-spin_lim, spin_lim)
        wy = self._rng.uniform(-spin_lim, spin_lim)
        wz = self._rng.uniform(-spin_lim * 0.5, spin_lim * 0.5)
        self.data.qvel[3:6] = [wx, wy, wz]

        mujoco.mj_forward(self.model, self.data)

        # ── Episode bookkeeping ──────────────────────────────────────────
        self._step_count = 0
        self._pending_home = None
        self._episode_landings = 0

        # Robot A per-rally state
        self._a_had_contact          = False
        self._a_edge_hit             = False
        self._a_racket_hit_count     = 0
        self._a_prev_racket_contact  = False
        self._a_own_bounce_count     = 0
        self._a_prev_table_a         = False
        self._a_net_crossed          = False
        self._a_arm_hit              = False
        self._a_racket_table_hit     = False
        self._a_racket_torso_hit     = False
        self._a_first_normal: Optional[np.ndarray] = None
        # Tracks which fault penalties have already been applied this turn.
        # Without this, a fault flag that stays True across many steps (e.g.
        # _b_arm_hit persisting through A's entire subsequent turn) would
        # charge the penalty every step instead of once.
        self._a_penalized: set = set()

        # Robot B per-rally state
        self._b_had_contact          = False
        self._b_edge_hit             = False
        self._b_racket_hit_count     = 0
        self._b_prev_racket_contact  = False
        self._b_own_bounce_count     = 0
        self._b_prev_table_b         = False
        self._b_net_crossed          = False
        self._b_arm_hit              = False
        self._b_racket_table_hit     = False
        self._b_racket_torso_hit     = False
        self._b_first_normal: Optional[np.ndarray] = None
        self._b_penalized: set = set()

        self._active = 'a'   # ball spawns going to A; A plays first

        sd = self.data.sensordata
        ball_pos   = sd[self._sl_ball_pos]
        racket_pos = sd[self._sl_racket_pos_a]
        self._prev_dist_a = float(np.linalg.norm(ball_pos - racket_pos))
        self._prev_dist_b = float(np.linalg.norm(ball_pos - sd[self._sl_racket_pos_b]))
        self._prev_ball_x = float(ball_pos[0])

        return self._get_obs(), {}

    def step(self, action: np.ndarray):
        _t0 = time.monotonic()

        self._return_cleared_robot_home()

        # ── Only the active robot receives policy actions ────────────────
        if self._active == 'a':
            self._apply_action_a(action)
        else:
            self._apply_action_b(action)

        # ── Simulate ─────────────────────────────────────────────────────
        cr = self._simulate_two_player()
        self._step_count += 1

        # ── Fault tracking (always, for both robots) ─────────────────────
        if cr.arm_a:          self._a_arm_hit          = True
        if cr.racket_table_a: self._a_racket_table_hit = True
        if cr.racket_torso_a: self._a_racket_torso_hit = True
        if cr.arm_b:          self._b_arm_hit          = True
        if cr.racket_table_b: self._b_racket_table_hit = True
        if cr.racket_torso_b: self._b_racket_torso_hit = True

        # ── Contact detection & turn switching ───────────────────────────
        first_contact_a = False
        first_contact_b = False

        if self._active == 'a':
            edge_a = cr.racket_a and not self._a_prev_racket_contact
            self._a_prev_racket_contact = cr.racket_a
            if edge_a:
                self._a_racket_hit_count += 1
            if edge_a and self._a_racket_hit_count == 1:
                first_contact_a = True
                self._a_had_contact  = True
                self._a_first_normal = cr.normal_a
                self._stabilize_return('a')
                # A is immediately deactivated.  Its safe home return begins
                # as soon as the ball has left the racket clearance volume.
                self._pending_home = 'a'

                # Switch to B — reset B's per-rally state for a fresh turn.
                # Do NOT clear _a_penalized here: A's fault flags (_a_arm_hit etc.)
                # remain True during B's subsequent turn, so leaving _a_penalized intact
                # prevents those faults from being re-charged at the start of B's turn.
                # _a_penalized is cleared only in the B→A switch where A's fault flags
                # are also reset to False.
                self._active = 'b'
                self._b_had_contact         = False
                self._b_edge_hit            = False
                self._b_arm_hit             = False
                self._b_racket_table_hit    = False
                self._b_racket_torso_hit    = False
                self._b_racket_hit_count    = 0
                self._b_prev_racket_contact = False
                self._b_own_bounce_count    = 0
                self._b_prev_table_b        = False
                self._b_net_crossed         = False
                self._b_penalized.clear()   # fresh turn for B
                self._b_first_normal        = None
                sd2 = self.data.sensordata
                self._prev_dist_b = float(np.linalg.norm(
                    sd2[self._sl_ball_pos] - sd2[self._sl_racket_pos_b]
                ))
        else:
            edge_b = cr.racket_b and not self._b_prev_racket_contact
            self._b_prev_racket_contact = cr.racket_b
            if edge_b:
                self._b_racket_hit_count += 1
            if edge_b and self._b_racket_hit_count == 1:
                first_contact_b = True
                self._b_had_contact  = True
                self._b_first_normal = cr.normal_b
                self._stabilize_return('b')
                # Symmetric safe home return for B.
                self._pending_home = 'b'

                # Switch to A — reset A's per-rally state for a fresh turn.
                # Do NOT clear _b_penalized here: B's fault flags (_b_arm_hit etc.)
                # remain True during A's subsequent turn, so leaving _b_penalized intact
                # prevents those faults from being re-charged at the start of A's turn.
                # _b_penalized is cleared only in the A→B switch where B's fault flags
                # are also reset to False.
                self._active = 'a'
                self._a_had_contact         = False
                self._a_edge_hit            = False
                self._a_arm_hit             = False
                self._a_racket_table_hit    = False
                self._a_racket_torso_hit    = False
                self._a_racket_hit_count    = 0
                self._a_prev_racket_contact = False
                self._a_own_bounce_count    = 0
                self._a_prev_table_a        = False
                self._a_net_crossed         = False
                self._a_penalized.clear()   # fresh turn for A
                self._a_first_normal        = None
                sd2 = self.data.sensordata
                self._prev_dist_a = float(np.linalg.norm(
                    sd2[self._sl_ball_pos] - sd2[self._sl_racket_pos_a]
                ))

        # ── Read ball state ──────────────────────────────────────────────
        sd          = self.data.sensordata
        ball_pos    = sd[self._sl_ball_pos].copy()
        ball_vel    = sd[self._sl_ball_vel].copy()
        racket_pos  = sd[self._sl_racket_pos_a].copy()
        racket_quat = sd[self._sl_racket_quat_a].copy()

        ball_x       = float(ball_pos[0])
        a_to_b_cross = self._prev_ball_x > 0.0 and ball_x <= 0.0
        b_to_a_cross = self._prev_ball_x < 0.0 and ball_x >= 0.0

        # ── Bounce counts ────────────────────────────────────────────────
        table_a_rising = cr.table_a and not self._a_prev_table_a
        table_b_rising = cr.table_b and not self._b_prev_table_b
        if table_a_rising:
            self._a_own_bounce_count += 1
        self._a_prev_table_a = cr.table_a

        if table_b_rising:
            self._b_own_bounce_count += 1
        self._b_prev_table_b = cr.table_b

        # ── Reward ───────────────────────────────────────────────────────
        reward, info = self._compute_reward(
            ball_pos, ball_vel, racket_pos, racket_quat,
            first_contact_a, first_contact_b,
            table_b_rising, table_a_rising,
            a_to_b_cross, b_to_a_cross,
        )
        self._prev_ball_x = ball_x

        # ── Termination ──────────────────────────────────────────────────
        terminated, truncated = self._check_done(ball_pos, cr.table_a, cr.table_b)
        if terminated or truncated:
            info["termination_reason"] = self._termination_reason(ball_pos, truncated)
            info["rally_landings"] = self._episode_landings
            info["success"] = self._episode_landings >= SUCCESS_LANDING_COUNT
        obs = self._get_obs()

        if self.render_mode == "human":
            self.render()
            if self._realtime_factor > 0.0:
                target = self._ctrl_dt / self._realtime_factor
                time.sleep(max(0.0, target - (time.monotonic() - _t0)))

        return obs, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "human":
            if self._renderer is None:
                self._init_renderer()
            if self._renderer is not None:
                now = time.monotonic()
                if now - self._last_render_t >= self._render_dt:
                    self._renderer.sync()
                    self._last_render_t = now
        elif self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data)
            return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def set_difficulty(self, difficulty: float) -> None:
        self._difficulty = float(np.clip(difficulty, 0.0, 2.0))

    # ════════════════════════════════════════════════════════════════════════
    # Observations
    # ════════════════════════════════════════════════════════════════════════

    def _get_obs(self) -> np.ndarray:
        """Return observation from the active robot's local frame."""
        return self._get_obs_a() if self._active == 'a' else self._get_obs_b()

    def _get_obs_a(self) -> np.ndarray:
        sd = self.data.sensordata
        return np.concatenate([
            sd[self._sl_ball_pos],
            sd[self._sl_ball_vel],
            sd[self._sl_racket_pos_a],
            _quat_to_rpy(sd[self._sl_racket_quat_a]),
            sd[self._sl_racket_vel_a],
            sd[self._sl_racket_angvel_a],
        ]).astype(np.float32)

    def _get_obs_b(self) -> np.ndarray:
        """
        Express B's state in its own base frame.

        B is physically a 180° rotation around Z of A, not an x-only
        reflection.  Applying that same proper rotation to positions,
        velocities and orientation makes B's HOME_QPOS observation identical
        to A's, so the single-robot policy sees its trained coordinate system.
        """
        sd = self.data.sensordata
        bp  = sd[self._sl_ball_pos]
        bv  = sd[self._sl_ball_vel]
        rp  = sd[self._sl_racket_pos_b]
        r_world = _Rotation.from_quat(
            [sd[self._sl_racket_quat_b][1], sd[self._sl_racket_quat_b][2],
             sd[self._sl_racket_quat_b][3], sd[self._sl_racket_quat_b][0]]
        )
        rpy = (_Rotation.from_euler('z', -np.pi) * r_world).as_euler('xyz')
        rv  = sd[self._sl_racket_vel_b]
        ra  = sd[self._sl_racket_angvel_b]

        return np.array([
            -bp[0], -bp[1],  bp[2],
            -bv[0], -bv[1],  bv[2],
            -rp[0], -rp[1],  rp[2],
             rpy[0], rpy[1], rpy[2],
            -rv[0], -rv[1],  rv[2],
            -ra[0], -ra[1],  ra[2],
        ], dtype=np.float32)

    # ════════════════════════════════════════════════════════════════════════
    # Actions
    # ════════════════════════════════════════════════════════════════════════

    def _seek_home_a(self) -> None:
        self.data.ctrl[0:6] = HOME_QPOS

    def _seek_home_b(self) -> None:
        self.data.ctrl[6:12] = HOME_QPOS

    def _return_cleared_robot_home(self) -> None:
        """Start the pending home return once it cannot strike the ball again."""
        if self._pending_home is None:
            return

        sd = self.data.sensordata
        racket_slice = (
            self._sl_racket_pos_a if self._pending_home == 'a'
            else self._sl_racket_pos_b
        )
        separation = float(np.linalg.norm(sd[self._sl_ball_pos] - sd[racket_slice]))
        if separation < HOME_RETURN_CLEARANCE:
            return

        if self._pending_home == 'a':
            self._seek_home_a()
        else:
            self._seek_home_b()
        self._pending_home = None

    def _stabilize_return(self, hitter: str) -> None:
        """Keep an otherwise valid visual rally inside the policy's training envelope."""
        if not self._rally_assist:
            return

        ball_pos = self.data.sensordata[self._sl_ball_pos].copy()
        side = -1.0 if hitter == 'a' else 1.0
        target_x = side * self._rng.uniform(*RALLY_TARGET_X)
        target_y = self._rng.uniform(*RALLY_TARGET_Y)
        flight_t = self._rng.uniform(*RALLY_FLIGHT_TIME)
        velocity = np.array([
            (target_x - ball_pos[0]) / flight_t,
            (target_y - ball_pos[1]) / flight_t,
            (TABLE_Z - ball_pos[2]) / flight_t + 0.5 * _G * flight_t,
        ])

        # The intended landing must also clear the net; raising the vertical
        # component is sufficient and preserves the lateral target.
        if hitter == 'a':
            t_net = -ball_pos[0] / velocity[0]
        else:
            t_net = -ball_pos[0] / velocity[0]
        if t_net > 0.0:
            z_net = ball_pos[2] + velocity[2] * t_net - 0.5 * _G * t_net**2
            if z_net < NET_Z + 0.06:
                velocity[2] += (NET_Z + 0.06 - z_net) / t_net

        self.data.qvel[0:3] = velocity
        self.data.qvel[3:6] *= 0.15

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        t = (np.clip(action, -1.0, 1.0) + 1.0) / 2.0
        return self._act_low + t * (self._act_high - self._act_low)

    def _apply_action_a(self, action: np.ndarray) -> None:
        denorm = self._denormalize_action(action)
        sd = self.data.sensordata
        pose = np.concatenate([sd[self._sl_racket_pos_a], _quat_to_rpy(sd[self._sl_racket_quat_a])]) + denorm
        pose[0] = np.clip(pose[0], *RACKET_X)
        pose[1] = np.clip(pose[1], *RACKET_Y)
        pose[2] = np.clip(pose[2], *RACKET_Z)
        pose[3] = np.clip(pose[3], *RACKET_ROLL)
        pose[4] = np.clip(pose[4], *RACKET_PITCH)
        pose[5] = np.clip(pose[5], *RACKET_YAW)
        self.data.ctrl[0:6] = self._cartesian_to_joints(pose, base_x=1.60, elbow_up=False)

    def _apply_action_b(self, action_mirrored: np.ndarray) -> None:
        """
        Apply an action produced in B's local (A-equivalent) base frame.
        """
        denorm = self._denormalize_action(action_mirrored)
        sd = self.data.sensordata
        pos_world = sd[self._sl_racket_pos_b]
        quat_world = sd[self._sl_racket_quat_b]
        r_world = _Rotation.from_quat(
            [quat_world[1], quat_world[2], quat_world[3], quat_world[0]]
        )
        r_local = _Rotation.from_euler('z', -np.pi) * r_world
        pose_local = np.concatenate([
            [-pos_world[0], -pos_world[1], pos_world[2]],
            r_local.as_euler('xyz'),
        ]) + denorm
        pose_local[0] = np.clip(pose_local[0], *RACKET_X)
        pose_local[1] = np.clip(pose_local[1], *RACKET_Y)
        pose_local[2] = np.clip(pose_local[2], *RACKET_Z)
        pose_local[3] = np.clip(pose_local[3], *RACKET_ROLL)
        pose_local[4] = np.clip(pose_local[4], *RACKET_PITCH)
        pose_local[5] = np.clip(pose_local[5], *RACKET_YAW)

        r_target_world = _Rotation.from_euler('z', np.pi) * _Rotation.from_euler(
            'xyz', pose_local[3:]
        )
        q = r_target_world.as_quat()  # scipy order: [x, y, z, w]
        pose_world = np.concatenate([
            [-pose_local[0], -pose_local[1], pose_local[2]],
            _quat_to_rpy(np.array([q[3], q[0], q[1], q[2]])),
        ])
        self.data.ctrl[6:12] = self._cartesian_to_joints(
            pose_world, base_x=-1.60, elbow_up=False
        )

    def _cartesian_to_joints(
        self, cart: np.ndarray, base_x: float, elbow_up: bool = True
    ) -> np.ndarray:
        """
        Analytic IK for either robot.  base_x = +1.60 (robot A) or -1.60 (robot B).
        Robot A uses the same yaw=0 base frame as ``PingPongEnv``; robot B is
        rotated by π so it faces the table from the opposite side.
        """
        x_w, y_w, z_w, roll, pitch, yaw = cart

        R_des_world = _Rotation.from_euler('xyz', [roll, pitch, yaw])

        L_handle = 0.18
        wrist_x_world = R_des_world.as_matrix()[:, 0]
        p_wrist = np.array([x_w, y_w, z_w]) + L_handle * wrist_x_world

        if base_x > 0.0:  # robot A: same world-aligned base as PingPongEnv
            x_r = p_wrist[0] - base_x
            y_r = p_wrist[1]
            R_des_base = R_des_world
        else:             # robot B: base frame is rotated π around Z
            x_r = -(p_wrist[0] - base_x)
            y_r = -p_wrist[1]
            R_des_base = _Rotation.from_euler('z', np.pi) * R_des_world
        z_r =  p_wrist[2]

        L1, L2, L3 = 1.60, 0.70, 0.70

        r_xy  = np.hypot(x_r, y_r)
        z_eff = z_r - L1
        r_eff = max(r_xy, 1e-3)

        q_waist = np.arctan2(-y_r, -x_r)

        D = np.clip((r_eff**2 + z_eff**2 - L2**2 - L3**2) / (2*L2*L3), -1.0, 1.0)
        q_elbow    = np.arccos(D) if elbow_up else -np.arccos(D)
        q_shoulder = (np.arctan2(z_eff, r_eff)
                      - np.arctan2(L3*np.sin(q_elbow), L2 + L3*np.cos(q_elbow)))

        R_arm = (_Rotation.from_euler('z', q_waist) *
                 _Rotation.from_euler('y', q_shoulder) *
                 _Rotation.from_euler('y', q_elbow))
        R_wrist = R_arm.inv() * R_des_base
        q_x, q_y, q_z = R_wrist.as_euler('XYZ')

        joints = np.array([
            q_waist, q_shoulder, q_elbow,
            np.clip(q_x, *RACKET_ROLL),
            np.clip(q_y, *RACKET_PITCH),
            np.clip(q_z, *RACKET_YAW),
        ], dtype=np.float32)
        return np.clip(joints, JOINT_LOW, JOINT_HIGH)

    # ════════════════════════════════════════════════════════════════════════
    # Physics
    # ════════════════════════════════════════════════════════════════════════

    def _simulate_two_player(self) -> _TwoPlayerCR:
        cr_ra = cr_arm_a = cr_rt_a = cr_rto_a = False
        cr_rb = cr_arm_b = cr_rt_b = cr_rto_b = False
        cr_floor = cr_ta = cr_tb = False
        normal_a: Optional[np.ndarray] = None
        normal_b: Optional[np.ndarray] = None

        ball   = self._ball_geom_id
        ra     = self._racket_a_geom_id
        rb     = self._racket_b_geom_id
        floor  = self._floor_geom_id
        ta     = self._table_a_geom_id
        tb     = self._table_b_geom_id
        arm_a  = self._arm_a_geom_ids
        arm_b  = self._arm_b_geom_ids
        tor_a  = self._torso_a_geom_id
        tor_b  = self._torso_b_geom_id
        _m     = self.model
        _d     = self.data

        for _ in range(self._sim_steps_per_ctrl):
            mujoco.mj_step(_m, _d)
            for i in range(_d.ncon):
                c  = _d.contact[i]
                g1 = c.geom1
                g2 = c.geom2

                if g1 == ball or g2 == ball:
                    other = g2 if g1 == ball else g1
                    if other == ra:
                        if normal_a is None and not cr_ra and not self._a_prev_racket_contact:
                            normal_a = c.frame[:3].copy()
                        cr_ra = True
                    elif other == rb:
                        if normal_b is None and not cr_rb and not self._b_prev_racket_contact:
                            normal_b = c.frame[:3].copy()
                        cr_rb = True
                    elif other in arm_a:  cr_arm_a = True
                    elif other in arm_b:  cr_arm_b = True
                    elif other == ta:     cr_ta    = True
                    elif other == tb:     cr_tb    = True
                    elif other == floor:  cr_floor = True
                elif g1 == ra or g2 == ra:
                    other = g2 if g1 == ra else g1
                    if other in (ta, tb):    cr_rt_a  = True
                    elif other == tor_a:     cr_rto_a = True
                elif g1 == rb or g2 == rb:
                    other = g2 if g1 == rb else g1
                    if other in (ta, tb):    cr_rt_b  = True
                    elif other == tor_b:     cr_rto_b = True

        return _TwoPlayerCR(
            racket_a=cr_ra, arm_a=cr_arm_a,
            racket_table_a=cr_rt_a, racket_torso_a=cr_rto_a,
            racket_b=cr_rb, arm_b=cr_arm_b,
            racket_table_b=cr_rt_b, racket_torso_b=cr_rto_b,
            floor=cr_floor, table_a=cr_ta, table_b=cr_tb,
            normal_a=normal_a, normal_b=normal_b,
        )

    # ════════════════════════════════════════════════════════════════════════
    # Reward
    # ════════════════════════════════════════════════════════════════════════

    def _is_edge_hit(self, racket_quat: np.ndarray,
                     normal: Optional[np.ndarray]) -> bool:
        if normal is None:
            return False
        w, x, y, z = racket_quat
        y_cyl = np.array([2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)])
        return abs(float(np.dot(normal, y_cyl))) < EDGE_FOUL_THRESHOLD

    def _compute_reward(
        self,
        ball_pos:        np.ndarray,
        ball_vel:        np.ndarray,
        racket_pos:      np.ndarray,
        racket_quat:     np.ndarray,
        first_contact_a: bool,
        first_contact_b: bool,
        contact_table_b: bool,
        contact_table_a: bool,
        a_to_b_cross:    bool,
        b_to_a_cross:    bool,
    ) -> tuple[float, dict]:
        reward = 0.0
        info: dict = {}

        # ── Approach / proximity — only for the currently active robot ──────
        # Mixing the inactive robot's distance into the active robot's reward
        # corrupts the Q-value: the SAC update would attribute opponent-side
        # shaping to the current action, producing inconsistent gradients.
        if self._active == 'a' and not self._a_had_contact:
            dist = float(np.linalg.norm(ball_pos - racket_pos))
            r_approach = W_APPROACH * max(self._prev_dist_a - dist, 0.0)
            self._prev_dist_a = dist
            reward += r_approach
            info["r_approach_a"] = r_approach

            r_prox = W_PROXIMITY * float(np.exp(-dist / PROXIMITY_SCALE))
            reward += r_prox
            info["r_proximity_a"] = r_prox

        elif self._active == 'b' and not self._b_had_contact:
            racket_pos_b = self.data.sensordata[self._sl_racket_pos_b].copy()
            dist_b = float(np.linalg.norm(ball_pos - racket_pos_b))
            r_approach_b = W_APPROACH * max(self._prev_dist_b - dist_b, 0.0)
            self._prev_dist_b = dist_b
            reward += r_approach_b
            info["r_approach_b"] = r_approach_b

            r_prox_b = W_PROXIMITY * float(np.exp(-dist_b / PROXIMITY_SCALE))
            reward += r_prox_b
            info["r_proximity_b"] = r_prox_b

        # ── A's first contact bonus ──────────────────────────────────────
        if first_contact_a:
            self._a_edge_hit = self._is_edge_hit(racket_quat, self._a_first_normal)
            info["edge_hit_a"] = self._a_edge_hit
            if not self._a_edge_hit:
                reward += W_CONTACT
                info["r_contact"] = W_CONTACT
                vel_opp = float(max(0.0, -ball_vel[0]))
                if vel_opp > 0.0:
                    r_bv = W_BALL_VEL_X * vel_opp
                    reward += r_bv
                    info["r_ball_vel"] = r_bv

        # ── B's first contact bonus (same cooperative objective) ─────────
        if first_contact_b:
            quat_b = self.data.sensordata[self._sl_racket_quat_b].copy()
            self._b_edge_hit = self._is_edge_hit(quat_b, self._b_first_normal)
            info["edge_hit_b"] = self._b_edge_hit
            if not self._b_edge_hit:
                reward += W_CONTACT
                info["r_contact_b"] = W_CONTACT
                vel_opp = float(max(0.0, ball_vel[0]))
                if vel_opp > 0.0:
                    r_bv = W_BALL_VEL_X * vel_opp
                    reward += r_bv
                    info["r_ball_vel_b"] = r_bv

        # ── Net cross — one-shot bonus when ball clears the net after each hit ──
        if self._a_had_contact and not self._a_net_crossed and not self._a_edge_hit:
            if a_to_b_cross:
                self._a_net_crossed = True
                reward += W_NET_CROSS
                info["r_net_cross_a"] = W_NET_CROSS

        if self._b_had_contact and not self._b_net_crossed and not self._b_edge_hit:
            if b_to_a_cross:
                self._b_net_crossed = True
                reward += W_NET_CROSS
                info["r_net_cross_b"] = W_NET_CROSS

        # ── Dense shaping: guide ball toward the opponent table ─────────────
        if self._a_had_contact and not self._a_edge_hit and ball_pos[0] < 0.0:
            dx = float(max(0.0, -1.37 - ball_pos[0], ball_pos[0] - 0.0))
            dy = float(max(0.0, -0.7625 - ball_pos[1], ball_pos[1] - 0.7625))
            dist_to_tb = float(np.sqrt(dx*dx + dy*dy))
            r_opp = W_OPP_APPROACH * float(np.exp(-dist_to_tb / OPP_APPROACH_SCALE))
            reward += r_opp
            info["r_opp_approach_a"] = r_opp

        # Symmetric shaping after B's hit: guide ball toward A's table (x > 0)
        if self._b_had_contact and not self._b_edge_hit and ball_pos[0] > 0.0:
            dx = float(max(0.0, 0.0 - ball_pos[0], ball_pos[0] - 1.37))
            dy = float(max(0.0, -0.7625 - ball_pos[1], ball_pos[1] - 0.7625))
            dist_to_ta = float(np.sqrt(dx*dx + dy*dy))
            r_opp_b = W_OPP_APPROACH * float(np.exp(-dist_to_ta / OPP_APPROACH_SCALE))
            reward += r_opp_b
            info["r_opp_approach_b"] = r_opp_b

        # ── A scores: ball lands on B's table ───────────────────────────
        if self._a_had_contact and contact_table_b and not self._a_edge_hit:
            if self._b_own_bounce_count == 1:  # first bounce on B's side this rally
                reward += W_LANDING
                info["r_landing_a"] = W_LANDING
                self._episode_landings += 1

        # ── B's valid return lands on A's table ──────────────────────────
        if self._b_had_contact and contact_table_a and not self._b_edge_hit:
            if self._a_own_bounce_count == 1:  # first bounce back on A's side this rally
                reward += W_LANDING
                info["r_landing_b"] = W_LANDING
                self._episode_landings += 1

        # ── Failure penalties — both robots, applied once per fault event ────
        # Fault flags (e.g. _b_arm_hit) remain True across many steps while the
        # inactive robot waits for its next turn.  Without one-shot tracking the
        # penalty would compound every step, making recoverable faults catastrophic.
        oob = (
            ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
            ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
            ball_pos[2] < OOB_Z[0] or ball_pos[2] > OOB_Z[1]
        )
        if oob:
            reward += PENALTY_OOB
            info["penalty_oob"] = PENALTY_OOB

        def _once_a(key: str, pen: float, label: str) -> None:
            if key not in self._a_penalized:
                self._a_penalized.add(key)
                nonlocal reward
                reward += pen
                info[label] = pen

        def _once_b(key: str, pen: float, label: str) -> None:
            if key not in self._b_penalized:
                self._b_penalized.add(key)
                nonlocal reward
                reward += pen
                info[label] = pen

        if self._a_arm_hit:               _once_a('arm',    PENALTY_ARM_HIT,      "penalty_arm_a")
        if self._a_racket_table_hit:      _once_a('rt',     PENALTY_RACKET_TABLE, "penalty_racket_table_a")
        if self._a_racket_torso_hit:      _once_a('rto',    PENALTY_RACKET_TORSO, "penalty_racket_torso_a")
        if self._a_own_bounce_count >= 2: _once_a('bounce', PENALTY_DOUBLE_BOUNCE,"penalty_bounce_a")
        if self._a_racket_hit_count  >= 2: _once_a('dblhit',PENALTY_DOUBLE_HIT,   "penalty_dblhit_a")
        if self._a_edge_hit and first_contact_a: info["penalty_edge_a"] = 0.0

        if self._b_arm_hit:               _once_b('arm',    PENALTY_ARM_HIT,      "penalty_arm_b")
        if self._b_racket_table_hit:      _once_b('rt',     PENALTY_RACKET_TABLE, "penalty_racket_table_b")
        if self._b_racket_torso_hit:      _once_b('rto',    PENALTY_RACKET_TORSO, "penalty_racket_torso_b")
        if self._b_own_bounce_count >= 2: _once_b('bounce', PENALTY_DOUBLE_BOUNCE,"penalty_bounce_b")
        if self._b_racket_hit_count  >= 2: _once_b('dblhit',PENALTY_DOUBLE_HIT,   "penalty_dblhit_b")
        if self._b_edge_hit and first_contact_b: info["penalty_edge_b"] = 0.0

        # Step penalty
        reward += W_ALIVE
        info["r_alive"] = W_ALIVE

        return float(reward), info

    # ════════════════════════════════════════════════════════════════════════
    # Termination
    # ════════════════════════════════════════════════════════════════════════

    def _check_done(self, ball_pos: np.ndarray,
                    contact_table_a: bool, contact_table_b: bool
                    ) -> tuple[bool, bool]:
        # A complete exchange is the task objective.  Ending here gives the
        # success metric an unambiguous meaning and prevents long, assisted
        # rallies from accumulating arbitrary additional reward.
        if self._episode_landings >= SUCCESS_LANDING_COUNT:
            return True, False

        # OOB
        if (ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
                ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
                ball_pos[2] < OOB_Z[0] or ball_pos[2] > OOB_Z[1]):
            return True, False

        if self._terminate_on_faults:
            # Strict ping-pong rules, useful when evaluating a dedicated
            # two-player policy rather than demonstrating a shared policy.
            if self._a_arm_hit:            return True, False
            if self._a_racket_table_hit:   return True, False
            if self._a_racket_torso_hit:   return True, False
            if self._a_own_bounce_count >= 2: return True, False
            if self._a_racket_hit_count  >= 2: return True, False
            if self._b_arm_hit:            return True, False
            if self._b_racket_table_hit:   return True, False
            if self._b_racket_torso_hit:   return True, False
            if self._b_own_bounce_count >= 2: return True, False
            if self._b_racket_hit_count  >= 2: return True, False

        # Max steps
        if self._step_count >= self.max_episode_steps:
            return False, True

        return False, False

    def _termination_reason(self, ball_pos: np.ndarray, truncated: bool) -> str:
        if truncated:
            return "max_steps"
        if self._episode_landings >= SUCCESS_LANDING_COUNT:
            return "successful_exchange"
        if (ball_pos[0] < OOB_X[0] or ball_pos[0] > OOB_X[1] or
                ball_pos[1] < OOB_Y[0] or ball_pos[1] > OOB_Y[1] or
                ball_pos[2] < OOB_Z[0] or ball_pos[2] > OOB_Z[1]):
            return "ball_out_of_bounds"
        if self._a_arm_hit: return "robot_a_arm_contact"
        if self._a_racket_table_hit: return "robot_a_racket_table_contact"
        if self._a_racket_torso_hit: return "robot_a_racket_torso_contact"
        if self._a_own_bounce_count >= 2: return "robot_a_double_bounce"
        if self._a_racket_hit_count >= 2: return "robot_a_double_hit"
        if self._b_arm_hit: return "robot_b_arm_contact"
        if self._b_racket_table_hit: return "robot_b_racket_table_contact"
        if self._b_racket_torso_hit: return "robot_b_racket_torso_contact"
        if self._b_own_bounce_count >= 2: return "robot_b_double_bounce"
        if self._b_racket_hit_count >= 2: return "robot_b_double_hit"
        return "unknown"

    # ════════════════════════════════════════════════════════════════════════
    # Helpers
    # ════════════════════════════════════════════════════════════════════════

    def _sample_trajectory(self) -> tuple:
        """Same ball spawn as PingPongEnv (opponent half → robot A's half)."""
        d1    = min(self._difficulty, 1.0)
        t_min = 0.55 - d1 * (0.55 - _T_FLIGHT[0])
        spin_lim = 5.0 + d1 * (LAUNCH_SPIN - 5.0)
        t_max = (_T_FLIGHT[1] - max(self._difficulty - 1.0, 0.0) * (_T_FLIGHT[1] - 0.45))
        rng   = self._rng

        for _ in range(300):
            x0 = rng.uniform(*_SPAWN_X)
            y0 = rng.uniform(*_SPAWN_Y)
            z0 = rng.uniform(*_SPAWN_Z)
            xT = rng.uniform(*_LAND_X)
            yT = rng.uniform(*_LAND_Y)
            t  = rng.uniform(t_min, t_max)
            vx = (xT - x0) / t
            vy = (yT - y0) / t
            vz = (TABLE_Z - z0) / t + 0.5 * _G * t
            if not (0.4 <= vx <= 7.0):
                continue
            if np.sqrt(vx**2 + vy**2 + vz**2) > 9.0:
                continue
            t_net = -x0 / vx
            z_net = z0 + vz*t_net - 0.5*_G*t_net**2
            if z_net < NET_Z + 0.05:
                continue
            return x0, y0, z0, vx, vy, vz, spin_lim, t

        x0, y0, z0 = -0.60, 0.0, TABLE_Z + 0.40
        xT, yT, t  =  0.50, 0.0, 0.55
        vx = (xT - x0) / t
        vz = (TABLE_Z - z0) / t + 0.5 * _G * t
        return x0, y0, z0, vx, 0.0, vz, spin_lim, t

    def _init_renderer(self):
        try:
            import mujoco.viewer
            self._renderer = mujoco.viewer.launch_passive(self.model, self.data)
            self._renderer.cam.type      = mujoco.mjtCamera.mjCAMERA_FREE
            self._renderer.cam.distance  = 7.0
            self._renderer.cam.azimuth   = 180.0
            self._renderer.cam.elevation = -20.0
            self._renderer.cam.lookat[:] = [0.0, 0.0, 0.85]
        except Exception as e:
            print(f"[TwoPlayerEnv] Viewer unavailable: {e}")
            self._renderer = None
