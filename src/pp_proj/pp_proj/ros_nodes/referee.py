import numpy as np
from pp_proj.launch.config import (
    MIN_BALL_X, MAX_BALL_X,
    MIN_BALL_Y, MAX_BALL_Y,
    MIN_BALL_Z, MAX_BALL_Z,
    TABLETOP_HEIGHT, NET_HEIGHT, BALL_RADIUS, RACKET_LINK_RADIUS,
)

# Reward values
RACKET_HIT_REWARD = 25.0
POINT_SCORED_REWARD = 100.0
POINT_LOST_REWARD = -10.0
FAULT_REWARD = -5.0

FALLBACK_RACKET_HIT_DIST = RACKET_LINK_RADIUS + BALL_RADIUS + 0.04
FALLBACK_TABLE_TOUCH_Z = TABLETOP_HEIGHT + BALL_RADIUS + 0.03

DIST_SHAPING_SCALE = 3.0
APPROACH_REWARD_SCALE = 0.25
BALL_PREDICT_DT = 0.10
BALL_PREDICT_DT_POST = 0.35
BOUNCE_URGENCY = 3.0
POST_HIT_VX_SCALE = 0.5
POST_HIT_Z_REWARD = 0.1

class PingPongReferee:
    def __init__(self, logger, sim_logger=None):

        self._logger = logger
        self._sim_logger = sim_logger
        self.reset()

        self.expected_p_target = None
        self.shot_count = 0
        
    def reset(self):
        self._has_bounced = False
        self._racket_hit = False
        self._hit_bonus_pending = False
        self._prev_dist = None
        self.last_reward_breakdown = {}
        self.termination_reason = ''

        
    def check_out_of_bounds(self, pos: np.ndarray):
        x, y, z = pos
        if x < MIN_BALL_X:
            return True, f'x={x:.2f} < {MIN_BALL_X}'
        if x > MAX_BALL_X:
            return True, f'x={x:.2f} > {MAX_BALL_X}'
        if y < MIN_BALL_Y:
            return True, f'y={y:.2f} < {MIN_BALL_Y}'
        if y > MAX_BALL_Y:
            return True, f'y={y:.2f} > {MAX_BALL_Y}'
        if z < MIN_BALL_Z:
            return True, f'z={z:.2f} < {MIN_BALL_Z}'
        if z > MAX_BALL_Z:
            return True, f'z={z:.2f} > {MAX_BALL_Z}'
        return False, ''

    def process_contacts(self, contacts, ep_step: int = 0) -> tuple[bool, str, float]:

        def _log(obj: str, done: bool, reason: str = ''):
            if done:
                self.termination_reason = reason
            if self._sim_logger is not None:
                self._sim_logger.log_contact(self.shot_count, ep_step, obj, done, reason)

        for contact in contacts:
            c1 = contact.collision1.name
            c2 = contact.collision2.name
            pair = f'{c1} {c2}'

            if 'ground' in pair or 'torso' in pair:
                obj = 'ground' if 'ground' in pair else 'torso'
                if self._has_bounced or self._racket_hit:
                    reason = 'Punto avversario: pallina a terra dopo rimbalzo o colpo.'
                    _log(obj, True, reason)
                    return True, reason, POINT_LOST_REWARD
                else:
                    reason = 'Lancio sbagliato, pallina a terra.'
                    _log(obj, True, reason)
                    return True, reason, 0.0

            if 'table_top_own_collision' in pair:
                if not self._has_bounced:
                    self._has_bounced = True
                    cp = contact.positions[0]
                    actual = np.array([cp.x, cp.y, cp.z])
                    if self._sim_logger is not None and self.expected_p_target is not None:
                        self._sim_logger.log_bounce(self.shot_count, self.expected_p_target, actual)
                    _log('table_own', False)
                    return False, '', 0.0
                else:
                    reason = 'Punto avversario: pallina ha rimbalzato più di una volta.'
                    _log('table_own', True, reason)
                    return True, reason, POINT_LOST_REWARD

            # SDF usa 'table_top_other_collision' per il campo avversario
            if 'table_top_other_collision' in pair or 'table_top_opponent_collision' in pair:
                if self._racket_hit:
                    reason = 'Punto valido: pallina a terra nel campo avversario.'
                    _log('table_opp', True, reason)
                    return True, reason, POINT_SCORED_REWARD
                else:
                    _log('table_opp', False)
                    return False, '', 0.0

            if 'racket_collision' in pair or 'handle_collision' in pair:
                obj = 'racket' if 'racket_collision' in pair else 'handle'
                if not self._has_bounced:
                    reason = 'Fallo: colpo prima del rimbalzo.'
                    _log(obj, True, reason)
                    return True, reason, FAULT_REWARD
                if not self._racket_hit:
                    self._racket_hit = True
                    self._hit_bonus_pending = True
                    _log(obj, False)
                    return False, '', RACKET_HIT_REWARD

            if any(s in pair for s in ('lower_arm_collision', 'upper_arm_collision', 'elbow_collision')):
                reason = 'Fallo: palla sul corpo del robot.'
                _log('arm', True, reason)
                return True, reason, FAULT_REWARD

            if 'net_collision' in pair:
                _log('net', False)
                return False, '', 0.0

            # Contatto con oggetto non rilevante (gambe tavolo, ecc.): ignora senza crashare
            self._logger.debug(f'Contatto ignorato: {pair}')

        return False, '', 0.0

    def get_reward(self, ball_pos, ball_vel, racket_pos, racket_vel) -> tuple[bool, float]:

        bd = dict.fromkeys(
            ('hit_bonus', 'dist_shaping', 'approach', 'vx_toward', 'z_safe', 'terminal'), 0.0
        )

        def _done(total: float, reason: str = '') -> tuple[bool, float]:
            self.last_reward_breakdown = {**bd, 'total': total, 'done': True}
            if reason:
                self.termination_reason = reason
            return True, total

        if ball_pos is None:
            self._logger.warning('ball_pos è None in get_reward.', terminal_reward=0.0)
            return _done(0.0)

        if not np.all(np.isfinite(ball_pos)):
            self._logger.warning('ball_pos non finita in get_reward.', terminal_reward=0.0)
            return _done(0.0)

        if not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)

        reward = 0.0

        if self._hit_bonus_pending:
            bd['hit_bonus'] = RACKET_HIT_REWARD
            reward += RACKET_HIT_REWARD
            self._hit_bonus_pending = False

        is_oob, oob_reason = self.check_out_of_bounds(ball_pos)
        if is_oob:
            terminal = POINT_LOST_REWARD if self._racket_hit else 0.0
            self._logger.warning(f'Pallina fuori dai limiti ({oob_reason}).', terminal_reward=terminal)
            bd['hit_bonus'] = 0.0  # discarded: OOB returns only terminal
            bd['terminal'] = terminal
            return _done(terminal, f'Pallina fuori dai limiti ({oob_reason})')

        # Fallback posizionale: la pallina è scesa sotto il piano del tavolo (0.5m).
        # Termina l'episodio quando il contact bridge non funziona o i contatti non arrivano.
        if ball_pos[2] < 0.5:
            terminal = POINT_LOST_REWARD if self._racket_hit else 0.0
            bd['terminal'] = terminal
            return _done(terminal, f'Pallina caduta (z={ball_pos[2]:.2f} < 0.5)')

        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            self._logger.warning('racket_pos non valida in get_reward.', terminal_reward=0.0)
            return _done(reward)

        if not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        dist_to_racket = float(np.linalg.norm(ball_pos - racket_pos))
        if not self._racket_hit and np.isfinite(dist_to_racket) and dist_to_racket <= FALLBACK_RACKET_HIT_DIST:
            # Fallback when Gazebo contact callbacks are late/missed: recognize the
            # first hit from geometry + approach instead of leaving the episode in shaping-only mode.
            approach_vec = ball_pos - racket_pos
            approach_norm = np.linalg.norm(approach_vec)
            if approach_norm > 1e-6:
                closing_speed = float(np.dot(ball_vel - racket_vel, approach_vec / approach_norm))
                if closing_speed < 0.0:
                    self._racket_hit = True
                    self._hit_bonus_pending = True
                    self._logger.info(
                        f'Fallback racket hit detected (dist={dist_to_racket:.3f}m, closing={closing_speed:.3f}m/s).'
                    )

        if not self._racket_hit:
            if self._has_bounced:
                self._prev_dist = None

            urgency = BOUNCE_URGENCY if self._has_bounced else 1.0
            dt = BALL_PREDICT_DT_POST if self._has_bounced else BALL_PREDICT_DT
            target = np.array([
                ball_pos[0] + ball_vel[0] * dt,
                ball_pos[1] + ball_vel[1] * dt,
                ball_pos[2] + ball_vel[2] * dt - 0.5 * 9.81 * dt * dt,
            ])

            dist = np.linalg.norm(racket_pos - target)

            if np.isfinite(dist):
                if self._prev_dist is not None and np.isfinite(self._prev_dist):
                    shaping = urgency * DIST_SHAPING_SCALE * (self._prev_dist - dist)
                    bd['dist_shaping'] = shaping
                    reward += shaping
                self._prev_dist = dist

            direction = target - racket_pos
            d_norm = np.linalg.norm(direction)
            if np.isfinite(d_norm) and d_norm > 1e-6:
                approach = np.dot(racket_vel, direction / d_norm)
                if np.isfinite(approach):
                    approach_r = urgency * APPROACH_REWARD_SCALE * np.clip(approach, -1.0, 1.0)
                    bd['approach'] = approach_r
                    reward += approach_r

        else:
            vx_toward = -ball_vel[0]
            if np.isfinite(vx_toward):
                vx_r = POST_HIT_VX_SCALE * np.clip(vx_toward / 5.0, 0.0, 1.0)
                bd['vx_toward'] = vx_r
                reward += vx_r

            min_safe_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS
            if ball_pos[2] > min_safe_z:
                bd['z_safe'] = POST_HIT_Z_REWARD
                reward += POST_HIT_Z_REWARD

            if ball_pos[2] <= FALLBACK_TABLE_TOUCH_Z and ball_pos[0] <= 0.0 and ball_vel[2] <= 0.0:
                return _done(POINT_SCORED_REWARD, 'Punto valido: palla a terra nel campo avversario.')

        self.last_reward_breakdown = {**bd, 'total': reward, 'done': False}
        return False, reward