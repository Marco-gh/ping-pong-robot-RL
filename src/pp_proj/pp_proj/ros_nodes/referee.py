import numpy as np
from pp_proj.launch.config import (
    MIN_BALL_X, MAX_BALL_X,
    MIN_BALL_Y, MAX_BALL_Y,
    MIN_BALL_Z, MAX_BALL_Z,
)

# Reward values
RACKET_HIT_REWARD = 25.0
POINT_SCORED_REWARD = 100.0
POINT_LOST_REWARD = -10.0
FAULT_REWARD = -5.0

class PingPongReferee:
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.has_bounced = False
        self.racket_hit = False
        self.hit_bonus_pending = False
        self.terminal_reward = 0.0
        self.episode_done = False
        self.reason = ""
        self.expected_p_target = None
        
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

    def terminate(self, reason: str, reward: float):
        if not self.episode_done:
            self.episode_done = True
            self.terminal_reward = float(reward)
            self.reason = reason

    def process_contacts(self, contacts, logger):
        if self.episode_done:
            return
        
        for contact in contacts:
            c1 = contact.collision1.name
            c2 = contact.collision2.name
            pair = f'{c1} {c2}'
            # Terra o torso
            if 'ground' in pair or 'torso' in pair:
                if self.has_bounced or self.racket_hit:
                    self.terminate('Punto avversario: pallina a terra dopo rimbalzo o colpo.', POINT_LOST_REWARD)
                else:
                    self.terminate('Lancio sbagliato, pallina a terra.', 0.0)
                return

            # Rimbalzo valido sul campo robot.
            if 'table_top_own_collision' in pair and not self.has_bounced:
                self.has_bounced = True
                if self.expected_p_target is not None and contact.positions:
                    cp = contact.positions[0]
                    actual = np.array([cp.x, cp.y, cp.z])
                    delta = actual - self.expected_p_target
                    logger.info(
                        f'Rimbalzo: actual={np.round(actual, 3).tolist()} '
                        f'target={np.round(self.expected_p_target, 3).tolist()} '
                        f'delta=[dx={delta[0]:+.3f} dy={delta[1]:+.3f} dz={delta[2]:+.3f}] '
                        f'dist={np.linalg.norm(delta):.3f}m'
                    )
                else:
                    logger.info('Primo rimbalzo valido nel campo robot.')
                return

            # Colpo racchetta o handle.
            if 'racket_collision' in pair or 'handle_collision' in pair:
                if not self.has_bounced:
                    self.terminate('Fallo: colpo prima del rimbalzo.', FAULT_REWARD)
                    return

                if not self.racket_hit:
                    self.racket_hit = True
                    self.hit_bonus_pending = True
                    logger.info('Colpo valido dopo rimbalzo.')

                return

            # Contatto con corpo del braccio.
            if any(s in pair for s in ('lower_arm_collision', 'upper_arm_collision', 'elbow_collision')):
                self.terminate('Fallo: palla sul corpo del robot.', FAULT_REWARD)
                return

            # Punto nel campo avversario.
            if 'table_top_opponent_collision' in pair and self.racket_hit:
                self.terminate('Punto valido nel campo avversario.', POINT_SCORED_REWARD)
                return

            if 'net_collision' in pair:
                logger.info('Contatto con la rete.')
