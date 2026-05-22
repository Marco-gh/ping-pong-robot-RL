import numpy as np
from pp_proj.launch.config import (
    MIN_BALL_X, MAX_BALL_X,
    MIN_BALL_Y, MAX_BALL_Y,
    MIN_BALL_Z, MAX_BALL_Z,
    TABLETOP_HEIGHT, NET_HEIGHT, BALL_RADIUS,
)

# Reward values
RACKET_HIT_REWARD = 25.0
POINT_SCORED_REWARD = 100.0
POINT_LOST_REWARD = -10.0
FAULT_REWARD = -5.0

DIST_SHAPING_SCALE = 3.0
APPROACH_REWARD_SCALE = 0.25
BALL_PREDICT_DT = 0.10
BALL_PREDICT_DT_POST = 0.35
BOUNCE_URGENCY = 3.0
POST_HIT_VX_SCALE = 0.5
POST_HIT_Z_REWARD = 0.1

class PingPongReferee:
    def __init__(self, logger):
        self._logger = logger
        self.reset()
        
    def reset(self):
        self.has_bounced = False
        self.racket_hit = False
        self.hit_bonus_pending = False
        self.expected_p_target = None
        self._prev_dist = None
        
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

    def process_contacts(self, contacts) -> tuple[bool, str, float]:

        for contact in contacts:
            c1 = contact.collision1.name
            c2 = contact.collision2.name
            pair = f'{c1} {c2}'
            # Terra o torso
            if 'ground' in pair or 'torso' in pair:
                if self.has_bounced or self.racket_hit:
                    return True, 'Punto avversario: pallina a terra dopo rimbalzo o colpo.', POINT_LOST_REWARD
                else:
                    return True, 'Lancio sbagliato, pallina a terra.', 0.0

            if 'table_top_own_collision' in pair:
                # Rimbalzo valido sul campo robot.
                if not self.has_bounced:
                    self.has_bounced = True
                    
                    cp = contact.positions[0]
                    actual = np.array([cp.x, cp.y, cp.z])
                    delta = actual - self.expected_p_target
                    self._logger.info(
                        f'Rimbalzo: actual={np.round(actual, 3).tolist()} '
                        f'target={np.round(self.expected_p_target, 3).tolist()} '
                        f'delta=[dx={delta[0]:+.3f} dy={delta[1]:+.3f} dz={delta[2]:+.3f}] '
                        f'dist={np.linalg.norm(delta):.3f}m'
                    )
                    return False, '', 0.0
                else:
                    return True, 'Punto avversario: pallina ha rimbalzato più di una volta.', POINT_LOST_REWARD
            
            if 'table_top_opponent_collision' in pair:
                # Punto nel campo avversario.
                if self.racket_hit:
                    return True, 'Punto valido: pallina a terra nel campo avversario.', POINT_SCORED_REWARD
                else:
                    return False, '', 0.0

            # Colpo racchetta o handle.
            if 'racket_collision' in pair or 'handle_collision' in pair:
                if not self.has_bounced:
                    return True, 'Fallo: colpo prima del rimbalzo.', FAULT_REWARD

                if not self.racket_hit:
                    self.racket_hit = True
                    self.hit_bonus_pending = True
                    return False, '', RACKET_HIT_REWARD

            # Contatto con corpo del braccio.
            if any(s in pair for s in ('lower_arm_collision', 'upper_arm_collision', 'elbow_collision')):
                return True, 'Fallo: palla sul corpo del robot.', FAULT_REWARD

            if 'net_collision' in pair:
                return False, '', 0.0

        raise RuntimeError(f'Contatto non previsto: {pair}')

    def get_reward(self, ball_pos, ball_vel, racket_pos, racket_vel,
                   phase_active: bool) -> tuple[bool, float]:

        if not phase_active:
            self._logger.warning('get_reward chiamato ma episodio non attivo.')
            return True, 0.0

        if ball_pos is None:
            self._logger.warning('ball_pos è None in get_reward.', terminal_reward=0.0)
            return True, 0.0

        if not np.all(np.isfinite(ball_pos)):
            self._logger.warning('ball_pos non finita in get_reward.', terminal_reward=0.0)
            return True, 0.0

        if not np.all(np.isfinite(ball_vel)):
            ball_vel = np.zeros(3, dtype=np.float64)

        reward = 0.0

        if self.hit_bonus_pending:
            reward += RACKET_HIT_REWARD
            self.hit_bonus_pending = False

        is_oob, oob_reason = self.check_out_of_bounds(ball_pos)
        if is_oob:
            terminal = POINT_LOST_REWARD if self.racket_hit else 0.0
            self._logger.warning(f'Pallina fuori dai limiti ({oob_reason}).', terminal_reward=terminal)
            return True, terminal

        if racket_pos is None or not np.all(np.isfinite(racket_pos)):
            self._logger.warning('racket_pos non valida in get_reward.', terminal_reward=0.0)
            return True, reward

        if not np.all(np.isfinite(racket_vel)):
            racket_vel = np.zeros(3, dtype=np.float64)

        if not self.racket_hit:
            if self.has_bounced:
                self._prev_dist = None

            urgency = BOUNCE_URGENCY if self.has_bounced else 1.0
            dt = BALL_PREDICT_DT_POST if self.has_bounced else BALL_PREDICT_DT
            target = np.array([
                ball_pos[0] + ball_vel[0] * dt,
                ball_pos[1] + ball_vel[1] * dt,
                ball_pos[2] + ball_vel[2] * dt - 0.5 * 9.81 * dt * dt,
            ])

            dist = np.linalg.norm(racket_pos - target)

            if np.isfinite(dist):
                if self._prev_dist is not None and np.isfinite(self._prev_dist):
                    reward += urgency * DIST_SHAPING_SCALE * (self._prev_dist - dist)
                self._prev_dist = dist

            direction = target - racket_pos
            d_norm = np.linalg.norm(direction)
            if np.isfinite(d_norm) and d_norm > 1e-6:
                approach = np.dot(racket_vel, direction / d_norm)
                if np.isfinite(approach):
                    reward += urgency * APPROACH_REWARD_SCALE * np.clip(approach, -1.0, 1.0)

        else:
            vx_toward = -ball_vel[0]
            if np.isfinite(vx_toward):
                reward += POST_HIT_VX_SCALE * np.clip(vx_toward / 5.0, 0.0, 1.0)

            min_safe_z = TABLETOP_HEIGHT + NET_HEIGHT + BALL_RADIUS
            if ball_pos[2] > min_safe_z:
                reward += POST_HIT_Z_REWARD

        return False, reward