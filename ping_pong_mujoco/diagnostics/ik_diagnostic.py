"""
ik_diagnostic.py — verifica precisione della IK analitica.

Metodo: per ogni target Cartesiano,
  1. chiama _cartesian_to_joints()  (IK)
  2. applica i joint angles trovati a qpos
  3. chiama mj_kinematics()         (FK pura, senza step)
  4. legge posizione racchetta effettiva
  5. confronta con il target → errore di posizione e orientamento

Uso:
    cd ping_pong_mujoco
    python -m ping_pong_mujoco.diagnostics.ik_diagnostic
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import mujoco

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv

# ── Setup ────────────────────────────────────────────────────────────────────
env   = PingPongEnv(action_mode="cartesian")
model = env.model
data  = env.data

racket_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "racket_site")
# Indici qpos: ball_freejoint occupa qpos[0:7] (3 pos + 4 quat),
# poi iniziano i 6 joint del braccio a qpos[7:13].
ARM_QPOS_START = 7

SEP = "-" * 100


def fk_ik(x: float, y: float, z: float,
          roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0,
) -> dict:
    """
    Calcola IK, applica i joint a qpos, esegue FK, restituisce errori.

    Returns dict con:
        joints      [6]  — joint angles calcolati dall'IK [rad]
        actual_pos  [3]  — posizione racchetta dal FK [m]
        pos_err     float — norma errore di posizione [m]
        dx, dy, dz  float — errori componente per componente [m]
        clipped     bool  — True se uno o più joint sono stati clippati ai limiti
    """
    cart   = np.array([x, y, z, roll, pitch, yaw], dtype=np.float64)
    joints = env._cartesian_to_joints(cart)   # IK

    # Applica joint a qpos e calcola FK pura (no step, no attuatori)
    mujoco.mj_resetData(model, data)
    data.qpos[ARM_QPOS_START : ARM_QPOS_START + 6] = joints
    mujoco.mj_kinematics(model, data)

    actual = data.site_xpos[racket_site_id].copy()
    target = np.array([x, y, z])
    diff   = actual - target

    # Controlla se qualche joint ha raggiunto il limite (clip avvenuto)
    from ping_pong_mujoco.envs.ping_pong_env import JOINT_LOW, JOINT_HIGH
    clipped = bool(np.any(joints == JOINT_LOW) or np.any(joints == JOINT_HIGH))

    return {
        "joints":     joints,
        "actual_pos": actual,
        "pos_err":    float(np.linalg.norm(diff)),
        "dx": float(diff[0]),
        "dy": float(diff[1]),
        "dz": float(diff[2]),
        "clipped":    clipped,
    }


def print_result(label: str, x: float, y: float, z: float, r: dict) -> None:
    jd = np.degrees(r["joints"])
    clip_tag = " [CLIP]" if r["clipped"] else ""
    print(f"  {label:<28}  target=({x:.2f},{y:+.2f},{z:.2f})"
          f"  actual=({r['actual_pos'][0]:.4f},{r['actual_pos'][1]:+.4f},{r['actual_pos'][2]:.4f})"
          f"  err={r['pos_err']*1000:6.2f} mm  (dx={r['dx']*1000:+.1f} dy={r['dy']*1000:+.1f} dz={r['dz']*1000:+.1f})"
          f"{clip_tag}")
    print(f"  {'':28}  joints [°]: w={jd[0]:+.1f} s={jd[1]:+.1f} e={jd[2]:+.1f}"
          f" wx={jd[3]:+.1f} wy={jd[4]:+.1f} wz={jd[5]:+.1f}")


# ── Test 1: griglia y=0 (piano sagittale) ────────────────────────────────────
print(f"\n{SEP}")
print("TEST 1 — Griglia y=0 (piano sagittale centrale)")
print(SEP)
sagittal = [
    (0.25, 0.00, 0.85, "vicino rete, basso"),
    (0.50, 0.00, 0.85, "metà campo, basso"),
    (0.80, 0.00, 0.85, "fondo campo, basso"),
    (0.25, 0.00, 1.10, "vicino rete, medio"),
    (0.50, 0.00, 1.10, "metà campo, medio"),
    (0.80, 0.00, 1.10, "fondo campo, medio"),
    (0.25, 0.00, 1.40, "vicino rete, alto"),
    (0.50, 0.00, 1.40, "metà campo, alto"),
    (0.80, 0.00, 1.40, "fondo campo, alto"),
]
for x, y, z, lbl in sagittal:
    r = fk_ik(x, y, z)
    print_result(lbl, x, y, z, r)

# ── Test 2: griglia laterale (y ≠ 0) ─────────────────────────────────────────
print(f"\n{SEP}")
print("TEST 2 — Laterale (x=0.60, z=1.00)")
print(SEP)
lateral = [
    (0.60, -0.60, 1.00, "y=-0.60"),
    (0.60, -0.40, 1.00, "y=-0.40"),
    (0.60, -0.20, 1.00, "y=-0.20"),
    (0.60,  0.00, 1.00, "y= 0.00 (centro)"),
    (0.60,  0.20, 1.00, "y=+0.20"),
    (0.60,  0.40, 1.00, "y=+0.40"),
    (0.60,  0.60, 1.00, "y=+0.60"),
]
for x, y, z, lbl in lateral:
    r = fk_ik(x, y, z)
    print_result(lbl, x, y, z, r)

# ── Test 3: orientamento racchetta (roll/pitch/yaw) ───────────────────────────
print(f"\n{SEP}")
print("TEST 3 — Orientamento (x=0.50, y=0.00, z=1.00)")
print(SEP)
orientations = [
    (0.50, 0.00, 1.00, 0.00,          0.00, 0.00,          "default"),
    (0.50, 0.00, 1.00, np.pi/6,       0.00, 0.00,          "roll +30°"),
    (0.50, 0.00, 1.00, -np.pi/6,      0.00, 0.00,          "roll -30°"),
    (0.50, 0.00, 1.00, 0.00,          np.pi/8, 0.00,       "pitch +22.5°"),
    (0.50, 0.00, 1.00, 0.00,          -np.pi/8, 0.00,      "pitch -22.5°"),
    (0.50, 0.00, 1.00, 0.00,          0.00,  np.pi/8,      "yaw +22.5°"),
    (0.50, 0.00, 1.00, 0.00,          0.00, -np.pi/8,      "yaw -22.5°"),
]
for x, y, z, ro, pi_, ya, lbl in orientations:
    r = fk_ik(x, y, z, ro, pi_, ya)
    print_result(lbl, x, y, z, r)

# ── Test 4: sweep automatico — statistiche aggregate ─────────────────────────
print(f"\n{SEP}")
print("TEST 4 — Sweep sistematico: statistiche aggregate sul workspace")
print(SEP)
errors = []
clipped_count = 0
total = 0
for x in np.linspace(0.15, 1.40, 8):
    for y in np.linspace(-0.70, 0.70, 7):
        for z in np.linspace(0.80, 1.60, 6):
            r = fk_ik(x, y, z)
            errors.append(r["pos_err"])
            if r["clipped"]:
                clipped_count += 1
            total += 1

errors = np.array(errors) * 1000   # → millimetri
print(f"  Punti testati : {total}")
print(f"  Err medio     : {errors.mean():.2f} mm")
print(f"  Err mediano   : {np.median(errors):.2f} mm")
print(f"  Err max       : {errors.max():.2f} mm  (95°pct: {np.percentile(errors,95):.2f} mm)")
print(f"  Err std       : {errors.std():.2f} mm")
print(f"  Joint clippati: {clipped_count}/{total} ({100*clipped_count/total:.1f}%)")

print(f"\n{SEP}")
print("RIEPILOGO:")
print("  Errore < 1 mm   -> IK analitica precisa, il residuo e' solo floating point")
print("  Errore 1-10 mm  -> piccola approssimazione (wrist offset o gimbal lock)")
print("  Errore > 10 mm  -> problema nella catena cinematica o nei parametri")
print(SEP)
