import numpy as np
from pp_proj.launch.config import (
    MIN_BALL_X, MAX_BALL_X,
    MIN_BALL_Y, MAX_BALL_Y,
    MIN_BALL_Z, MAX_BALL_Z,
    TABLETOP_HEIGHT, NET_HEIGHT, BALL_RADIUS, RACKET_LINK_RADIUS,
)

W_APPROACH = 0.3
W_PROXIMITY = 2.0
PROXIMITY_SCALE = 0.4
W_CONTACT = 50.0
W_BALL_VEL_X = 5.0
W_NET_CROSS = 100.0
W_OPP_APPROACH = 5.0
OPP_APPROACH_SCALE = 0.40
W_LANDING = 500.0
W_ALIVE = -0.005
PENALTY_OOB = -5.0
PENALTY_FLOOR = -3.0
PENALTY_ARM_HIT = -5.0
PENALTY_RACKET_TABLE = -5.0
PENALTY_RACKET_TORSO = -5.0
PENALTY_DOUBLE_BOUNCE = -3.0
PENALTY_DOUBLE_HIT = -10.0

TABLE_OPP_X = (-1.37, 0.0)
TABLE_Y = (-0.7625, 0.7625)

FALLBACK_RACKET_HIT_DIST = RACKET_LINK_RADIUS + BALL_RADIUS + 0.04
FALLBACK_TABLE_TOUCH_Z = TABLETOP_HEIGHT + BALL_RADIUS + 0.03


class PingPongReferee:
    def __init__(self, logger, sim_logger=None):
        self._logger = logger
        self._sim_logger = sim_logger
        self.reset()
        self.expected_p_target = None
        self.shot_count = 0

    def reset(self):
        self._has_bounced = False
        self._prev_own_table_contact = False   # rising-edge filter per rimbalzi tavolo
        self._prev_racket_contact = False      # rising-edge filter per contatto racchetta
        self._racket_hit = False
        self._hit_bonus_pending = False
        self._prev_dist = None
        self._prev_ball_x = None
        self._net_crossed = False
        self._own_bounce_count = 0
        self._arm_hit = False
        self._floor_hit = False
        self._racket_torso_hit = False
        self._racket_hit_count = 0
        self.last_reward_breakdown = {}
        self.termination_reason = ''

    def reset_step_contacts(self):
        """Chiamato ogni tick del timer (50 Hz) per reimpostare i filtri rising-edge."""
        self._prev_own_table_contact = False
        self._prev_racket_contact = False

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

            if 'ground' in pair or 'floor' in pair:
                self._floor_hit = True
                reason = 'Fallo: pallina a terra.'
                _log('floor', True, reason)
                return True, reason, PENALTY_FLOOR

            if any(s in pair for s in ('lower_arm_collision', 'upper_arm_collision', 'elbow_collision')):
                self._arm_hit = True
                reason = 'Fallo: palla sul corpo del robot.'
                _log('arm', True, reason)
                return True, reason, PENALTY_ARM_HIT

            if 'torso' in pair:
                self._racket_torso_hit = True
                reason = 'Fallo: racchetta sul torso.'
                _log('torso', True, reason)
                return True, reason, PENALTY_RACKET_TORSO

            if 'table_top_own_collision' in pair:
                # Rising-edge: un rimbalzo fisico genera più Contacts message (500 Hz).
                # Contiamo solo il fronte di salita; reset_step_contacts() reimposta il
                # flag ogni tick del timer di controllo (50 Hz), quindi ogni rimbalzo
                # fisico viene contato al massimo una volta per periodo di controllo.
                if not self._prev_own_table_contact:
                    self._prev_own_table_contact = True
                    self._own_bounce_count += 1
                    if not self._has_bounced:
                        self._has_bounced = True
                        if contact.positions:
                            cp = contact.positions[0]
                            actual = np.array([cp.x, cp.y, cp.z])
                            if self._sim_logger is not None and self.expected_p_target is not None:
                                self._sim_logger.log_bounce(self.shot_count, self.expected_p_target, actual)
                    if self._own_bounce_count >= 2:
                        reason = 'Fallo: doppio rimbalzo sul lato proprio.'
                        _log('table_own', True, reason)
                        return True, reason, PENALTY_DOUBLE_BOUNCE
                    _log('table_own', False)
                continue  # stesso rimbalzo fisico: ignora e processa il prossimo contatto

            if 'table_top_other_collision' in pair or 'table_top_opponent_collision' in pair:
                if self._racket_hit:
                    reason = 'Punto valido: palla a terra nel campo avversario.'
                    _log('table_opp', True, reason)
                    return True, reason, W_LANDING
                _log('table_opp', False)
                return False, '', 0.0

            if 'racket_collision' in pair or 'handle_collision' in pair:
                # Nessun requisito di rimbalzo prima del colpo: il modello MuJoCo
                # può intercettare la pallina in volo (prima del rimbalzo).
                # Rising-edge: stesso contatto fisico genera più Contacts msg a 500 Hz.
                obj = 'racket' if 'racket_collision' in pair else 'handle'
                if not self._prev_racket_contact:
                    self._prev_racket_contact = True
                    self._racket_hit_count += 1
                    if not self._racket_hit:
                        self._racket_hit = True
                        self._hit_bonus_pending = True
                        _log(obj, False)
                        return False, '', 0.0
                    reason = 'Fallo: doppio colpo della racchetta.'
                    _log(obj, True, reason)
                    return True, reason, PENALTY_DOUBLE_HIT
                continue  # stesso contatto fisico: ignora

            if 'net_collision' in pair:
                _log('net', False)
                return False, '', 0.0

            self._logger.debug(f'Contatto ignorato: {pair}')

        return False, '', 0.0

    def get_reward(self, ball_pos, ball_vel, racket_pos, racket_vel) -> tuple[bool, float]:
        bd = dict.fromkeys(
            ('r_approach', 'r_proximity', 'r_contact', 'r_ball_vel', 'r_net_cross',
             'r_opp_approach', 'r_landing', 'r_alive', 'penalty_oob', 'penalty_floor',
             'penalty_arm', 'penalty_racket_torso',
             'penalty_double_bounce', 'penalty_double_hit'),
            0.0,
        )

        def _done(total: float, reason: str = '') -> tuple[bool, float]:
            self.last_reward_breakdown = {**bd, 'total': total, 'done': True}
            if reason:
                self.termination_reason = reason
            return True, total

        if ball_pos is None:
            self._logger.warning('ball_pos è None in get_reward.')
            return _done(0.0)

        if not np.all(np.isfinite(ball_pos)):
            self._logger.warning('ball_pos non finita in get_reward.')
            return _done(0.0)

        if not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)
        if not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        reward = 0.0

        if self._hit_bonus_pending:
            bd['r_contact'] = W_CONTACT
            reward += W_CONTACT
            self._hit_bonus_pending = False

        is_oob, oob_reason = self.check_out_of_bounds(ball_pos)
        if is_oob:
            self._logger.warning(f'Pallina fuori dai limiti ({oob_reason}). reward={PENALTY_OOB}')
            bd['penalty_oob'] = PENALTY_OOB
            reward += PENALTY_OOB
            return _done(reward, f'Pallina fuori dai limiti ({oob_reason})')

        if self._floor_hit:
            bd['penalty_floor'] = PENALTY_FLOOR
            reward += PENALTY_FLOOR
            return _done(reward, 'Fallo: pallina a terra.')

        if self._arm_hit:
            bd['penalty_arm'] = PENALTY_ARM_HIT
            reward += PENALTY_ARM_HIT
            return _done(reward, 'Fallo: palla sul corpo del robot.')

        if self._racket_torso_hit:
            bd['penalty_racket_torso'] = PENALTY_RACKET_TORSO
            reward += PENALTY_RACKET_TORSO
            return _done(reward, 'Fallo: racchetta sul torso.')

        if self._own_bounce_count >= 2:
            bd['penalty_double_bounce'] = PENALTY_DOUBLE_BOUNCE
            reward += PENALTY_DOUBLE_BOUNCE
            return _done(reward, 'Fallo: doppio rimbalzo sul lato proprio.')

        if self._racket_hit_count >= 2:
            bd['penalty_double_hit'] = PENALTY_DOUBLE_HIT
            reward += PENALTY_DOUBLE_HIT
            return _done(reward, 'Fallo: doppio colpo della racchetta.')

        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            self._logger.warning('racket_pos non valida in get_reward.')
            return _done(reward)

        dist_to_racket = float(np.linalg.norm(ball_pos - racket_pos))

        if not self._racket_hit:
            r_approach = 0.0
            if self._prev_dist is not None and np.isfinite(self._prev_dist) and np.isfinite(dist_to_racket):
                r_approach = W_APPROACH * max(self._prev_dist - dist_to_racket, 0.0)
            self._prev_dist = dist_to_racket
            bd['r_approach'] = r_approach
            reward += r_approach

            r_proximity = W_PROXIMITY * float(np.exp(-dist_to_racket / PROXIMITY_SCALE))
            bd['r_proximity'] = r_proximity
            reward += r_proximity
        else:
            if ball_pos[0] < 0.0:
                dx = float(max(0.0, TABLE_OPP_X[0] - ball_pos[0], ball_pos[0] - TABLE_OPP_X[1]))
                dy = float(max(0.0, TABLE_Y[0] - ball_pos[1], ball_pos[1] - TABLE_Y[1]))
                dist_to_opp = float(np.sqrt(dx * dx + dy * dy))
                r_opp_approach = W_OPP_APPROACH * float(np.exp(-dist_to_opp / OPP_APPROACH_SCALE))
                bd['r_opp_approach'] = r_opp_approach
                reward += r_opp_approach

            vx_toward_opp = float(max(0.0, -ball_vel[0]))
            r_ball_vel = W_BALL_VEL_X * vx_toward_opp
            bd['r_ball_vel'] = r_ball_vel
            reward += r_ball_vel

            prev_ball_x = self._prev_ball_x
            if prev_ball_x is not None and not self._net_crossed and prev_ball_x > 0.0 and ball_pos[0] <= 0.0:
                self._net_crossed = True
                bd['r_net_cross'] = W_NET_CROSS
                reward += W_NET_CROSS

            if ball_pos[2] <= FALLBACK_TABLE_TOUCH_Z and ball_pos[0] <= 0.0 and ball_vel[2] <= 0.0:
                bd['r_landing'] = W_LANDING
                reward += W_LANDING
                bd['r_alive'] = W_ALIVE
                reward += W_ALIVE
                self.last_reward_breakdown = {**bd, 'total': reward, 'done': True}
                self._prev_ball_x = float(ball_pos[0])
                return _done(reward, 'Punto valido: palla a terra nel campo avversario.')

        bd['r_alive'] = W_ALIVE
        reward += W_ALIVE
        self.last_reward_breakdown = {**bd, 'total': reward, 'done': False}
        self._prev_ball_x = float(ball_pos[0])
        return False, reward
