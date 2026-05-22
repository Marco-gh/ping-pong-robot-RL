import numpy as np

def compute_ballistic_velocity(p0, p_target, flight_time, g=9.81):
    """
    Computes the initial velocity needed to travel from p0 to p_target in the given flight_time.
    """
    p0 = np.array(p0, dtype=np.float64)
    p_target = np.array(p_target, dtype=np.float64)
    gravity = np.array([0.0, 0.0, -g], dtype=np.float64)

    return (p_target - p0 - 0.5 * gravity * flight_time**2) / flight_time

def sample_initial_ball_position():
    """
    Samples a random starting position for the ball in the opponent's court.
    """
    return np.array([
        np.random.uniform(-1.20, -0.70),
        np.random.uniform(-0.45, 0.45),
        np.random.uniform(0.95, 1.20),
    ], dtype=np.float64)

def sample_target_point_near_robot():
    """
    Samples a random target bounce point on the robot's side of the table.
    """
    return np.array([
        np.random.uniform(0.55, 1.10),
        np.random.uniform(-0.35, 0.35),
        np.random.uniform(0.85, 1.10),
    ], dtype=np.float64)

def sample_flight_time():
    """
    Samples a random flight time for the ball from the sender to the bounce point.
    """
    return np.random.uniform(0.75, 1.10)
