"""
Generatore di traiettorie balistiche per il Gazebo deployment.

I parametri di default sono modalità "easy": tempo di volo minimo 0.55 s (palline
lente), uguale alla modalità difficulty=0 di MuJoCo. Per riprodurre esattamente
la distribuzione di training completa usare _T_FLIGHT = (0.30, 0.65).
"""
import numpy as np
from pp_proj.launch.config import G, TABLETOP_HEIGHT, NET_HEIGHT

# Modalità easy: palline lente (t_min 0.55 s = easy mode MuJoCo, difficulty=0)
# Training completo: _T_FLIGHT = (0.30, 0.65)
_SPAWN_X  = (-1.30, -0.05)
_SPAWN_Y  = (-0.60,  0.60)
_SPAWN_Z  = (TABLETOP_HEIGHT + 0.02, TABLETOP_HEIGHT + 1.00)  # (0.78, 1.76) m

_LAND_X   = (0.10, 1.20)
_LAND_Y   = (-0.60, 0.60)

_T_FLIGHT = (0.55, 0.65)   # easy: solo palline lente (0.55–0.65 s di volo)

_NET_Z = TABLETOP_HEIGHT + NET_HEIGHT   # 0.9125 m


def sample_trajectory() -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Campiona (p0, p_target, flight_time, v0) con una traiettoria valida:
      - vx ∈ [0.4, 7.0] m/s
      - |v| < 9.0 m/s
      - altezza sulla rete > NET_Z + 5 cm
    Restituisce una traiettoria fallback sicura se non ne trova una in 300 tentativi.
    """
    for _ in range(300):
        x0 = np.random.uniform(*_SPAWN_X)
        y0 = np.random.uniform(*_SPAWN_Y)
        z0 = np.random.uniform(*_SPAWN_Z)
        xT = np.random.uniform(*_LAND_X)
        yT = np.random.uniform(*_LAND_Y)
        t  = np.random.uniform(*_T_FLIGHT)

        vx = (xT - x0) / t
        vy = (yT - y0) / t
        vz = (TABLETOP_HEIGHT - z0) / t + 0.5 * G * t

        if not (0.4 <= vx <= 7.0):
            continue
        if np.sqrt(vx**2 + vy**2 + vz**2) > 9.0:
            continue

        t_net = -x0 / vx
        z_at_net = z0 + vz * t_net - 0.5 * G * t_net**2
        if z_at_net < _NET_Z + 0.05:
            continue

        p0 = np.array([x0, y0, z0], dtype=np.float64)
        pT = np.array([xT, yT, TABLETOP_HEIGHT], dtype=np.float64)
        v0 = np.array([vx, vy, vz], dtype=np.float64)
        return p0, pT, t, v0

    # Fallback: traiettoria centrale garantita valida
    x0, y0, z0 = -0.60, 0.0, TABLETOP_HEIGHT + 0.40
    xT, yT, t  =  0.50, 0.0, 0.55
    vx = (xT - x0) / t
    vz = (TABLETOP_HEIGHT - z0) / t + 0.5 * G * t
    return (
        np.array([x0, y0, z0], dtype=np.float64),
        np.array([xT, yT, TABLETOP_HEIGHT], dtype=np.float64),
        t,
        np.array([vx, 0.0, vz], dtype=np.float64),
    )


def compute_ballistic_velocity(p0, p_target, flight_time):
    """Velocità iniziale per raggiungere p_target da p0 in flight_time."""
    p0 = np.array(p0, dtype=np.float64)
    p_target = np.array(p_target, dtype=np.float64)
    gravity = np.array([0.0, 0.0, -G], dtype=np.float64)
    return (p_target - p0 - 0.5 * gravity * flight_time**2) / flight_time
