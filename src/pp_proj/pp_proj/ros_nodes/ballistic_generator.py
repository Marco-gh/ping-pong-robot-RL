import numpy as np
from pp_proj.launch.config import *

def compute_ballistic_velocity(p0, p_target, flight_time):
    """
        Computes the initial velocity needed to travel from p0 to p_target in the given flight_time.
    """
    p0 = np.array(p0, dtype=np.float64)
    p_target = np.array(p_target, dtype=np.float64)
    gravity = np.array([0.0, 0.0, -G], dtype=np.float64)

    return (p_target - p0 - 0.5 * gravity * flight_time**2) / flight_time

def sample_initial_ball_position():
    """
        Samples a random starting position for the ball in the opponent's court.
    """
    return np.array([
        np.random.uniform(MIN_BALL_INIT_X, MAX_BALL_INIT_X),
        np.random.uniform(MIN_BALL_INIT_Y, MAX_BALL_INIT_Y),
        np.random.uniform(MIN_BALL_INIT_Z, MAX_BALL_INIT_Z),
    ], dtype=np.float64)

def sample_target_point_near_robot():
    """
        Samples a random target bounce point on the robot's side of the table.
    """
    return np.array([
        np.random.uniform(MIN_TARGET_X, MAX_TARGET_X),
        np.random.uniform(MIN_TARGET_Y, MAX_TARGET_Y),
        np.random.uniform(MIN_TARGET_Z, MAX_TARGET_Z),
    ], dtype=np.float64)

def sample_flight_time():
    """
        Samples a random flight time for the ball from the sender to the bounce point.
    """
    return np.random.uniform(MIN_FLIGHT_TIME, MAX_FLIGHT_TIME)
