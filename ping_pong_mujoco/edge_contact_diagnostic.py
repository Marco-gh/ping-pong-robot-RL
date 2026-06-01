"""
edge_contact_diagnostic.py — identifica il discriminatore geometrico
per colpi sul piatto vs colpi sul bordo della racchetta.

Testa 5 scenari posizionando la palla manualmente e loggando:
  - posizione del contatto relativa al centro racchetta
  - normale di contatto MuJoCo (contact.frame[:3])
  - |n · Y_cylinder|: 0 = faccia curva, 1 = faccia piatta
  - quality corrente (super-gaussiana)

Uso:
    cd ping_pong_mujoco
    python edge_contact_diagnostic.py
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import mujoco

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
XML_PATH = Path(__file__).parent / "ping_pong.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data  = mujoco.MjData(model)

# ── ID lookup ──────────────────────────────────────────────────────────────
def _gid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,  name)
def _sid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,  name)
def _jid(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

ball_geom_id        = _gid("ball")
racket_geom_id      = _gid("racket_geom")
ball_jnt            = _jid("ball_freejoint")
ball_qadr           = model.jnt_qposadr[ball_jnt]
ball_dadr           = model.jnt_dofadr[ball_jnt]
racket_site_id      = _sid("racket_site")
racket_normal_tip_id= _sid("racket_normal_tip")

HOME_QPOS = np.array([0.0, -0.5, 1.0, 0.0, 0.0, 0.0])
RACKET_RADIUS = 0.08   # raggio cilindro [m]
RACKET_HALF_H = 0.03   # half-height cilindro [m]
RACKET_HIT_SCALE = 0.07
RACKET_HIT_POWER = 6

# ── Helpers ────────────────────────────────────────────────────────────────

def reset_scene(ball_pos, ball_vel):
    mujoco.mj_resetData(model, data)
    data.qpos[7:13] = HOME_QPOS
    data.ctrl[:]    = HOME_QPOS
    data.qpos[ball_qadr:ball_qadr+3]   = ball_pos
    data.qpos[ball_qadr+3:ball_qadr+7] = [1, 0, 0, 0]
    data.qvel[ball_dadr:ball_dadr+3]   = ball_vel
    mujoco.mj_forward(model, data)


def get_racket_frame():
    """
    Returns (racket_pos, face_normal, y_cyl) in world frame.
    face_normal = X axis of racket body (from racket_site toward racket_normal_tip).
    y_cyl       = Y axis of racket body (cylinder axis, perpendicular to hitting face).
    """
    rpos = data.site_xpos[racket_site_id].copy()
    tip  = data.site_xpos[racket_normal_tip_id].copy()
    face_normal = (tip - rpos)
    face_normal /= np.linalg.norm(face_normal)

    body_id = model.site_bodyid[racket_site_id]
    xmat    = data.xmat[body_id].reshape(3, 3)  # colonne = assi body in world
    y_cyl   = xmat[:, 1].copy()                  # colonna 1 = Y body = asse cilindro
    return rpos, face_normal, y_cyl


def quality(d_lat):
    return float(np.exp(-((d_lat / RACKET_HIT_SCALE) ** RACKET_HIT_POWER)))


def run_test(label, ball_pos_init, ball_vel_init, max_steps=3000):
    reset_scene(ball_pos_init, ball_vel_init)
    rpos, face_normal, y_cyl = get_racket_frame()

    for _ in range(max_steps):
        mujoco.mj_step(model, data)
        for i in range(data.ncon):
            c = data.contact[i]
            if not ((c.geom1 == ball_geom_id and c.geom2 == racket_geom_id) or
                    (c.geom2 == ball_geom_id and c.geom1 == racket_geom_id)):
                continue

            cp  = c.pos.copy()
            cn  = c.frame[:3].copy()   # normale di contatto (world frame)

            d_3d      = cp - rpos
            d_along   = np.dot(d_3d, face_normal)
            d_lat     = float(np.linalg.norm(d_3d - d_along * face_normal))
            q         = quality(d_lat)
            n_dot_y   = float(np.dot(cn, y_cyl))   # >0 o <0: faccia piatta

            print(f"\n{'-'*64}")
            print(f"  {label}")
            print(f"  pos contatto (world)  : [{cp[0]:+.4f}  {cp[1]:+.4f}  {cp[2]:+.4f}]")
            print(f"  d_3d da centro rack.  : [{d_3d[0]:+.4f}  {d_3d[1]:+.4f}  {d_3d[2]:+.4f}]  |d|={np.linalg.norm(d_3d):.4f} m")
            print(f"  d_laterale (dal piatto): {d_lat:.4f} m   (raggio = {RACKET_RADIUS} m)")
            print(f"  quality (super-gauss) : {q:.4f}")
            print(f"  normale contatto      : [{cn[0]:+.3f}  {cn[1]:+.3f}  {cn[2]:+.3f}]")
            print(f"  n · Y_cilindro        : {n_dot_y:+.4f}   |n·Y| = {abs(n_dot_y):.4f}")
            print(f"       |n·Y| >= 0.7  → faccia piatta circolare (colpo VALIDO)")
            print(f"       |n·Y|  < 0.7  → superficie curva / bordo (FALLO)")
            return

    print(f"\n  {label}: NESSUN CONTATTO rilevato in {max_steps} steps")


# ── Inizializza scena e ricava frame racchetta ─────────────────────────────
mujoco.mj_resetData(model, data)
data.qpos[7:13] = HOME_QPOS
data.ctrl[:]    = HOME_QPOS
mujoco.mj_forward(model, data)

rpos, face_normal, y_cyl = get_racket_frame()
z_cyl = np.cross(face_normal, y_cyl)   # terzo asse: Z body

print("=" * 64)
print("EDGE CONTACT DIAGNOSTIC")
print(f"  Racchetta center : [{rpos[0]:.3f}  {rpos[1]:.3f}  {rpos[2]:.3f}]")
print(f"  Face normal (X)  : [{face_normal[0]:+.3f}  {face_normal[1]:+.3f}  {face_normal[2]:+.3f}]")
print(f"  Cylinder axis (Y): [{y_cyl[0]:+.3f}  {y_cyl[1]:+.3f}  {y_cyl[2]:+.3f}]")
print(f"  Z_body           : [{z_cyl[0]:+.3f}  {z_cyl[1]:+.3f}  {z_cyl[2]:+.3f}]")
print(f"  Raggio: {RACKET_RADIUS} m  Half-height: {RACKET_HALF_H} m")

# ── Test 1: centro della faccia curva (colpo corretto) ─────────────────────
run_test(
    "TEST 1 — Centro faccia curva  [colpo corretto]",
    ball_pos_init = rpos - face_normal * 0.20,
    ball_vel_init = face_normal * 8.0,
)

# ── Test 2: fuori centro, metà raggio (Y spostato) ────────────────────────
run_test(
    "TEST 2 — Faccia curva, spostato Y = raggio/2  [colpo accettabile]",
    ball_pos_init = rpos - face_normal * 0.20 + y_cyl * (RACKET_RADIUS * 0.5),
    ball_vel_init = face_normal * 8.0,
)

# ── Test 3: sul rim (bordo curvo + piatto, spostato Y = half-height) ───────
run_test(
    "TEST 3 — Rim: bordo dove faccia curva incontra faccia piatta  [bordo]",
    ball_pos_init = rpos - face_normal * 0.15 + y_cyl * (RACKET_HALF_H + 0.02),
    ball_vel_init = face_normal * 8.0,
)

# ── Test 4: faccia piatta circolare (palla arriva da Y) ───────────────────
run_test(
    "TEST 4 — Faccia piatta circolare (palla da direzione Y)  [bordo piatto]",
    ball_pos_init = rpos + y_cyl * 0.20,
    ball_vel_init = -y_cyl * 8.0,
)

# ── Test 5: bordo curvo obliquo (palla da direzione Z+X) ──────────────────
run_test(
    "TEST 5 — Bordo curvo obliquo in ZX (angolo ~45°)  [colpo di taglio]",
    ball_pos_init = rpos - face_normal * 0.15 - z_cyl * 0.15,
    ball_vel_init = (face_normal + z_cyl) / np.sqrt(2) * 8.0,
)

print("\n" + "=" * 64)
print("RIEPILOGO DISCRIMINATORI (soglia EDGE_FOUL_THRESHOLD = 0.7)")
print("  |n·Y| >= 0.7  → faccia piatta circolare (gomma) → VALIDO")
print("  |n·Y| ~  0.53 → zona di transizione rim          → FALLO")
print("  |n·Y| ~  0.00 → superficie curva (spessore disco) → FALLO")
print("  Test 1 (centro faccia curva):      atteso ~0.00  → FALLO")
print("  Test 2 (faccia curva Y=R/2):       atteso ~0.00  → FALLO")
print("  Test 3 (rim):                      atteso ~0.53  → FALLO")
print("  Test 4 (faccia piatta da Y):       atteso ~1.00  → VALIDO")
print("  Test 5 (bordo curvo obliquo):      atteso ~0.00  → FALLO")
print("=" * 64)
