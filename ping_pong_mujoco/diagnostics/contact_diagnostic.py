"""
contact_diagnostic.py -- verifica la fisica del contatto palla-racchetta.

La faccia della racchetta punta in -X (verso il tavolo).
La palla deve quindi arrivare dal lato -X con velocita' vx > 0.

Test:
  A) palla frontale senza spin        -> rimbalzo deve invertire vx (e~0.88)
  B) palla diagonale senza spin       -> rimbalzo: vx si inverte, vz quasi invariato
  C) palla frontale con topspin wy>0  -> con condim=3 vz post ~ 0 (spin ignorato)
                                         con condim=6 vz post != 0 (spin influenza)
  D) palla frontale con backspin wy<0 -> opposto di C

Uso:
    cd ping_pong_mujoco
    python -m ping_pong_mujoco.diagnostics.contact_diagnostic
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import mujoco

PROJECT_ROOT = Path(__file__).resolve().parents[2]
XML_PATH     = PROJECT_ROOT / "ping_pong_mujoco" / "models" / "ping_pong.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data  = mujoco.MjData(model)

# ---- ID lookup ---------------------------------------------------------
def body_id(name):  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,  name)
def site_id(name):  return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,  name)
def joint_id(name): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

ball_bid   = body_id("ball")
racket_bid = body_id("racket_link")
ball_jnt   = joint_id("ball_freejoint")
ball_qadr  = model.jnt_qposadr[ball_jnt]
ball_dadr  = model.jnt_dofadr[ball_jnt]


def reset_scene(ball_pos, ball_vel, ball_angvel=(0, 0, 0)):
    mujoco.mj_resetData(model, data)
    # braccio fermo in home (tutto a zero -- e' gia' il default)
    data.qpos[ball_qadr:ball_qadr+3] = ball_pos
    data.qpos[ball_qadr+3:ball_qadr+7] = [1, 0, 0, 0]
    data.qvel[ball_dadr:ball_dadr+3]   = ball_vel
    data.qvel[ball_dadr+3:ball_dadr+6] = ball_angvel
    # Blocca il braccio: azzera velocita' e forze per tutti i joint del braccio
    # (i valori qpos sono gia' 0 = home)
    mujoco.mj_forward(model, data)


def ball_vel():     return data.qvel[ball_dadr:ball_dadr+3].copy()
def ball_angvel_v(): return data.qvel[ball_dadr+3:ball_dadr+6].copy()
def ball_pos():     return data.qpos[ball_qadr:ball_qadr+3].copy()

SEP = "-" * 60


def run_test(name, ball_pos_init, ball_vel_init, ball_angvel_init=(0,0,0)):
    print(f"\n{SEP}")
    print(f"TEST {name}")
    v = ball_vel_init
    w = ball_angvel_init
    print(f"  vel0 : vx={v[0]:+.2f}  vy={v[1]:+.2f}  vz={v[2]:+.2f} m/s")
    if any(wi != 0 for wi in w):
        print(f"  spin0: wx={w[0]:+.1f}  wy={w[1]:+.1f}  wz={w[2]:+.1f} rad/s")

    reset_scene(ball_pos_init, ball_vel_init, ball_angvel_init)

    dt        = model.opt.timestep
    max_steps = int(1.0 / dt)
    contact_step = None
    pre_v = None

    for step in range(max_steps):
        # Controlla contatti prima del passo
        for i in range(data.ncon):
            c  = data.contact[i]
            b1 = model.geom_bodyid[c.geom1]
            b2 = model.geom_bodyid[c.geom2]
            if ball_bid in (b1, b2) and racket_bid in (b1, b2):
                if contact_step is None:
                    pre_v        = ball_vel()
                    contact_step = step
        mujoco.mj_step(model, data)
        if contact_step is not None and step > contact_step + int(0.015 / dt):
            break

    if contact_step is None:
        print("  ATTENZIONE: nessun contatto rilevato!")
        return

    post_v  = ball_vel()
    post_w  = ball_angvel_v()

    print(f"\n  Pre-contatto  : vx={pre_v[0]:+.4f}  vy={pre_v[1]:+.4f}  vz={pre_v[2]:+.4f}")
    print(f"  Post-contatto : vx={post_v[0]:+.4f}  vy={post_v[1]:+.4f}  vz={post_v[2]:+.4f}")
    print(f"  Spin post     : wx={post_w[0]:+.3f}  wy={post_w[1]:+.3f}  wz={post_w[2]:+.3f}")

    # Restituzione lungo X (normale alla faccia)
    if abs(pre_v[0]) > 0.01:
        e = abs(post_v[0] / pre_v[0])
        target = 0.88
        ok = "OK" if abs(e - target) < 0.15 else "PROBLEMA"
        print(f"  Restituzione  : e={e:.3f}  (target ~{target}) [{ok}]")

    # Deriva tangenziale in assenza di spin (test A e B)
    if all(wi == 0 for wi in ball_angvel_init) and abs(ball_vel_init[2]) < 0.01:
        # Palla arriva frontalmente: vz post dovrebbe essere ~0
        drift_z = abs(post_v[2])
        ok = "OK" if drift_z < 0.3 else "POSSIBILE PROBLEMA"
        print(f"  Deriva vz     : {drift_z:.4f} m/s  (ideale ~0) [{ok}]")

    # Test C/D: effetto spin su vz post
    if abs(ball_angvel_init[1]) > 1.0 and abs(ball_vel_init[2]) < 0.01:
        spin_dir = "topspin" if ball_angvel_init[1] > 0 else "backspin"
        print(f"  Effetto {spin_dir} su vz post: {post_v[2]:+.4f} m/s")
        if abs(post_v[2]) < 0.05:
            print("  -> spin IGNORATO (condim=3): vz~0 nonostante spin")
        else:
            print(f"  -> spin CONSIDERATO: vz deviata da spin (condim>=4)")

    print(SEP)


# ---- Trova posizione racchetta in home --------------------------------
mujoco.mj_resetData(model, data)
mujoco.mj_forward(model, data)
rs_id = site_id("racket_site")
rpos  = data.site_xpos[rs_id].copy()
print(f"Racchetta home: x={rpos[0]:.3f}  y={rpos[1]:.3f}  z={rpos[2]:.3f}")
print(f"(La faccia punta in -X: la palla deve arrivare da x < {rpos[0]:.2f} con vx > 0)")

DIST = 0.25   # palla parte 25 cm davanti alla faccia (lato -X)

# TEST A: impatto frontale puro
run_test(
    "A -- frontale puro, nessuno spin",
    ball_pos_init   = [rpos[0] - DIST, rpos[1], rpos[2]],
    ball_vel_init   = [+8.0, 0.0, 0.0],
    ball_angvel_init= [0, 0, 0],
)

# TEST B: impatto con componente vz (palla che sale/scende)
run_test(
    "B -- diagonale (vx=+8, vz=+3), nessuno spin",
    ball_pos_init   = [rpos[0] - DIST, rpos[1], rpos[2] - 0.1],
    ball_vel_init   = [+8.0, 0.0, +3.0],
    ball_angvel_init= [0, 0, 0],
)

# TEST C: frontale con topspin (wy = +30 rad/s)
# Topspin rispetto asse Y: la palla ruota in modo che la parte frontale va verso +Z
# In un rimbalzo reale questo causa deviazione vz > 0 (kick in avanti/su)
run_test(
    "C -- frontale + topspin wy=+30",
    ball_pos_init   = [rpos[0] - DIST, rpos[1], rpos[2]],
    ball_vel_init   = [+8.0, 0.0, 0.0],
    ball_angvel_init= [0, +30.0, 0],
)

# TEST D: frontale con backspin (wy = -30 rad/s)
run_test(
    "D -- frontale + backspin wy=-30",
    ball_pos_init   = [rpos[0] - DIST, rpos[1], rpos[2]],
    ball_vel_init   = [+8.0, 0.0, 0.0],
    ball_angvel_init= [0, -30.0, 0],
)

print("\nRIEPILOGO DIAGNOSI:")
print("  Test A: e~0.88?          -> calibrazione restituzione")
print("  Test B: deriva vz~0?     -> cone=pyramidal causa asimmetria")
print("  Test C vs D: vz_post diverso? -> spin considerato (condim>=4)")
print("               vz_post ~0 in entrambi? -> spin ignorato (condim=3)")
