"""
edge_contact_diagnostic.py — scansione sistematica geometria contatto racchetta.

4 angoli di velocita' x 9 target = 36 test  (gravita' disabilitata).
Angolo misurato dall'asse y_cyl (perp. faccia) verso face_normal:
  0 deg  = perpendicolare alla gomma  (colpo diretto)
  30 deg = 30 gradi dalla perpendicolare
  45 deg = 45 gradi
  90 deg = parallelo alla faccia (arriva da face_normal)

9 target sul piano y_cyl=0 [x_fn, z_cyl] (mm):
  (0,0)  (40,0)  (80,0)  (-40,0)  (-80,0)
  (-50,50)  (0,50)  (50,50)  (0,80)

Output: doc/generated/diagnostics/edge_contact_plots/edge_contact_plot_<speed>_<angle>_<timestep>.png
"""

from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
XML_PATH = PROJECT_ROOT / "ping_pong_mujoco" / "models" / "ping_pong.xml"

model = mujoco.MjModel.from_xml_path(str(XML_PATH))
data  = mujoco.MjData(model)

# Disabilita gravita'
model.opt.gravity[:] = [0, 0, 0]
model.opt.timestep   = 0.001

# ── ID lookup ──────────────────────────────────────────────────────────────
def _gid(n): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM,  n)
def _sid(n): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,  n)
def _jid(n): return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)

ball_geom_id         = _gid("ball")
racket_geom_id       = _gid("racket_geom")
ball_jnt             = _jid("ball_freejoint")
ball_qadr            = model.jnt_qposadr[ball_jnt]
ball_dadr            = model.jnt_dofadr[ball_jnt]
racket_site_id       = _sid("racket_site")
racket_normal_tip_id = _sid("racket_normal_tip")

HOME_QPOS           = np.array([0.0, 0.5, -1.8, 0.0, 0.0, 0.0])
RACKET_RADIUS       = 0.08   # m
RACKET_HALF_H       = 0.01   # m
RACKET_HIT_SCALE    = 0.07
RACKET_HIT_POWER    = 6
EDGE_FOUL_THRESHOLD = 0.7
# min/mean/max della distribuzione di velocita' campionata in training (difficulty=1.0)
BALL_SPEEDS   = [1.0, 9.0, 18.0]   # m/s
SPEED_LABELS  = ["1 m/s", "9 m/s", "18 m/s"]
SPEED_FNAMES  = ["v1", "v9", "v18"]
LAUNCH_DIST   = 0.22   # m  distanza di partenza dal punto target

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
    rpos = data.site_xpos[racket_site_id].copy()
    tip  = data.site_xpos[racket_normal_tip_id].copy()
    fn   = tip - rpos
    fn  /= np.linalg.norm(fn)
    body_id = model.site_bodyid[racket_site_id]
    yc  = data.xmat[body_id].reshape(3, 3)[:, 1].copy()
    return rpos, fn, yc


def run_test(ball_pos_init, ball_vel_init, max_steps=3000):
    v_dir = ball_vel_init / np.linalg.norm(ball_vel_init)
    reset_scene(ball_pos_init, ball_vel_init)
    rpos, face_normal, y_cyl = get_racket_frame()
    for _ in range(max_steps):
        mujoco.mj_step(model, data)
        for i in range(data.ncon):
            c = data.contact[i]
            if not ((c.geom1 == ball_geom_id and c.geom2 == racket_geom_id) or
                    (c.geom2 == ball_geom_id and c.geom1 == racket_geom_id)):
                continue
            cp      = c.pos.copy()
            cn      = c.frame[:3].copy()
            # cn deve puntare dalla racchetta verso la palla (opposto a v_dir)
            if np.dot(cn, v_dir) > 0:
                cn = -cn
            d_3d    = cp - rpos
            d_along = np.dot(d_3d, face_normal)
            d_lat   = float(np.linalg.norm(d_3d - d_along * face_normal))
            n_dot_y = float(np.dot(cn, y_cyl))
            valid   = abs(n_dot_y) >= EDGE_FOUL_THRESHOLD
            return {
                'cp': cp, 'cn': cn, 'd_3d': d_3d,
                'n_dot_y': n_dot_y, 'valid': valid,
                'rpos': rpos, 'face_normal': face_normal, 'y_cyl': y_cyl,
                'v_dir': v_dir,
            }
    return None


# ── Inizializza scena ──────────────────────────────────────────────────────
mujoco.mj_resetData(model, data)
data.qpos[7:13] = HOME_QPOS
data.ctrl[:]    = HOME_QPOS
mujoco.mj_forward(model, data)
rpos, face_normal, y_cyl = get_racket_frame()
z_cyl = np.cross(face_normal, y_cyl)

print("=" * 64)
print("EDGE CONTACT DIAGNOSTIC  (gravita' disabilitata)")
print(f"  center      : [{rpos[0]:.3f}  {rpos[1]:.3f}  {rpos[2]:.3f}]")
print(f"  face_normal : [{face_normal[0]:+.3f}  {face_normal[1]:+.3f}  {face_normal[2]:+.3f}]")
print(f"  y_cyl       : [{y_cyl[0]:+.3f}  {y_cyl[1]:+.3f}  {y_cyl[2]:+.3f}]")
print(f"  z_cyl       : [{z_cyl[0]:+.3f}  {z_cyl[1]:+.3f}  {z_cyl[2]:+.3f}]")

# ── Parametri scansione ────────────────────────────────────────────────────
ANGLES_DEG = [0, 30, 45, 60, 90]
ANGLE_LABELS = [
    "0 deg  — perpendicolare alla faccia  (-y_cyl)",
    "30 deg — 30 gradi da perpendicolare",
    "45 deg — 45 gradi da perpendicolare",
    "60 deg — 60 gradi da perpendicolare",
    "90 deg — parallelo alla faccia  (-face_normal)",
]
ANGLE_FNAMES = ["00deg", "30deg", "45deg", "60deg", "90deg"]

# 9 target  [x_face_normal, z_cyl]  in mm,  piano y_cyl=0
TARGETS_MM = [
    (  0,  0), ( 70,  0), ( 80,  0),
    (-70,  0), (-80,  0),
    (-50, 50), (  0, 50), ( 50, 50),
    (  0, 80),
]
N_T = len(TARGETS_MM)

MARKERS   = ['o', 's', '^', 'D', 'v', 'P', '*', 'X', 'h']
COLOR_OK  = '#2ca02c'
COLOR_BAD = '#d62728'

# ── Esegui 3 velocita' x 5 angoli x 9 target ─────────────────────────────
all_results_by_speed = {}

for sp_idx, BALL_SPEED in enumerate(BALL_SPEEDS):
    print(f"\n{'='*64}")
    print(f"VELOCITA': {SPEED_LABELS[sp_idx]}")
    all_results = {}

    for angle_deg in ANGLES_DEG:
        a_rad = np.radians(angle_deg)
        vd_raw = -(np.cos(a_rad) * y_cyl - np.sin(a_rad) * face_normal)
        vd     = vd_raw / np.linalg.norm(vd_raw)

        print(f"\n=== {angle_deg} deg  vd=[{vd[0]:+.3f} {vd[1]:+.3f} {vd[2]:+.3f}] ===")
        results = []

        for i, (x_fn_mm, z_mm) in enumerate(TARGETS_MM):
            target   = rpos + face_normal * (x_fn_mm / 1000.0) + z_cyl * (z_mm / 1000.0)
            ball_pos = target - vd * LAUNCH_DIST
            ball_vel = vd * BALL_SPEED
            res      = run_test(ball_pos, ball_vel)

            tag = f"P{i+1}({x_fn_mm:+d},{z_mm:+d})"
            if res is not None:
                flag = "VALIDO" if res['valid'] else "FALLO "
                print(f"  {tag}: {flag}  |n.Y|={abs(res['n_dot_y']):.3f}")
            else:
                print(f"  {tag}: NO CONTACT")
            results.append(res)

        all_results[angle_deg] = results

    all_results_by_speed[sp_idx] = all_results

print("\n" + "=" * 64)

# ── Plot — 4 figure separate ───────────────────────────────────────────────
R_MM  = RACKET_RADIUS * 1000
HH_MM = RACKET_HALF_H * 1000

# Legenda marker (comune a tutte le figure)
def make_legend_elements():
    elems = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor=COLOR_OK,
               markersize=9, markeredgecolor='black', label='VALIDO  |n.Y| >= 0.7'),
        Line2D([0],[0], marker='o', color='w', markerfacecolor=COLOR_BAD,
               markersize=9, markeredgecolor='black', label='FALLO   |n.Y| <  0.7'),
    ]
    for i, (x, z) in enumerate(TARGETS_MM):
        elems.append(Line2D([0],[0], marker=MARKERS[i], color='w',
                            markerfacecolor='gray', markersize=8,
                            markeredgecolor='black',
                            label=f"P{i+1}: ({x:+d},{z:+d}) mm"))
    return elems


for sp_idx in range(len(BALL_SPEEDS)):
 for row, angle_deg in enumerate(ANGLES_DEG):
    results = all_results_by_speed[sp_idx][angle_deg]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(
        f"Edge Contact Diagnostic — {ANGLE_LABELS[row]}  [{SPEED_LABELS[sp_idx]}  |  ts={model.opt.timestep*1000:.4g} ms]\n"
        f"(gravita' disabilitata, 9 target sul piano y_cyl=0)",
        fontsize=11, fontweight='bold'
    )

    # ── Pannello 1: profilo laterale  X_body vs Y_body ─────────────────────
    ax1.set_title("Profilo: X body (face_normal) vs Y cilindro\n"
                  "(vista lungo Z body)", fontsize=9)
    ax1.set_xlabel("X body (face_normal) [mm]", fontsize=9)
    ax1.set_ylabel("Y body (y_cyl) [mm]", fontsize=9)

    ax1.fill_between([-R_MM, R_MM], [-HH_MM]*2, [HH_MM]*2,
                     color='#aec7e8', alpha=0.40, zorder=1,
                     label='Bordo curvo (spessore disco)')
    ax1.plot([-R_MM, R_MM], [+HH_MM, +HH_MM], color='#2ca02c', lw=2.2, zorder=3,
             label=f'Faccia piatta (Y = +/-{HH_MM:.0f} mm)')
    ax1.plot([-R_MM, R_MM], [-HH_MM, -HH_MM], color='#2ca02c', lw=2.2, zorder=3)
    ax1.plot([-R_MM, -R_MM], [-HH_MM, +HH_MM], color='#1f77b4', lw=1.8, zorder=3,
             label=f'Bordo curvo (X = +/-{R_MM:.0f} mm)')
    ax1.plot([+R_MM, +R_MM], [-HH_MM, +HH_MM], color='#1f77b4', lw=1.8, zorder=3)
    ax1.axhline(0, color='gray', lw=0.5, ls='--', alpha=0.25)
    ax1.axvline(0, color='gray', lw=0.5, ls='--', alpha=0.25)
    # Bersagli: tutti sul piano y_cyl=0, x = componente face_normal del target
    for x_fn_mm, _ in TARGETS_MM:
        ax1.plot(x_fn_mm, 0, 'o', markersize=4, color='gray',
                 alpha=0.6, zorder=4, markeredgewidth=0)
    xs_p1 = [-R_MM, R_MM]
    ys_p1 = [-HH_MM, HH_MM]
    ax1.grid(True, alpha=0.15)

    # ── Pannello 2: vista frontale lungo y_cyl ─────────────────────────────
    ax2.set_title("Vista frontale (guardando lungo y_cyl)\n"
                  "Cerchio = rim, frecce = direzione arrivo palla", fontsize=9)
    ax2.set_xlabel("X body (face_normal) [m]", fontsize=9)
    ax2.set_ylabel("Z body (z_cyl) [m]", fontsize=9)

    disk = patches.Circle((0, 0), RACKET_RADIUS,
                           facecolor='#aec7e8', alpha=0.30,
                           edgecolor='#1f77b4', lw=2.2, zorder=1,
                           label=f'Rim  R={RACKET_RADIUS} m')
    ax2.add_patch(disk)
    ax2.plot(0, 0, 'k+', markersize=12, markeredgewidth=1.4, zorder=4)
    r = RACKET_RADIUS
    ax2.annotate("", xy=(r*0.28, 0), xytext=(0, 0),
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.9))
    ax2.annotate("", xy=(0, r*0.28), xytext=(0, 0),
                 arrowprops=dict(arrowstyle='->', color='gray', lw=0.9))
    ax2.text(r*0.30, 0.003, "X(fn)", fontsize=7, color='gray')
    ax2.text(0.003, r*0.30, "Z", fontsize=7, color='gray')
    for x_fn_mm, z_mm in TARGETS_MM:
        ax2.plot(x_fn_mm / 1000.0, z_mm / 1000.0, 'o', markersize=4,
                 color='gray', alpha=0.6, zorder=4, markeredgewidth=0)
    ax2.set_xlim(-r*1.7, r*1.7)
    ax2.set_ylim(-r*1.7, r*1.7)
    ax2.set_aspect('equal')
    ax2.grid(True, alpha=0.15)

    # vd dell'angolo corrente (necessario anche per i NO CONTACT)
    a_rad_plot = np.radians(angle_deg)
    vd_plot = -(np.cos(a_rad_plot) * y_cyl + np.sin(a_rad_plot) * face_normal)
    vd_plot /= np.linalg.norm(vd_plot)

    # ── Scatter punti di contatto ──────────────────────────────────────────
    for idx, res in enumerate(results):
        x_tgt_mm = float(TARGETS_MM[idx][0])
        z_tgt_mm = float(TARGETS_MM[idx][1])
        if res is None:
            # NO CONTACT: mostra il bersaglio con X grigia e freccia tratteggiata
            vx_nc = float(np.dot(vd_plot, face_normal))
            vy_nc = float(np.dot(vd_plot, y_cyl))
            SHORT_MM_NC = 40
            ax1.scatter(x_tgt_mm, 0, s=160, marker='x', color='gray',
                        linewidths=1.4, zorder=5)
            ax1.annotate("", xy=(x_tgt_mm, 0),
                         xytext=(x_tgt_mm - vx_nc*SHORT_MM_NC, -vy_nc*SHORT_MM_NC),
                         arrowprops=dict(arrowstyle='->', color='gray', lw=1.0,
                                         alpha=0.60, linestyle='dashed'),
                         zorder=6)
            ax1.text(x_tgt_mm, 12, f"P{idx+1}", fontsize=6.5,
                     color='gray', ha='center', va='bottom', zorder=7)
            vx_p2_nc = float(np.dot(vd_plot, face_normal))
            vz_p2_nc = float(np.dot(vd_plot, z_cyl))
            x_tgt_m = x_tgt_mm / 1000.0; z_tgt_m = z_tgt_mm / 1000.0
            ax2.scatter(x_tgt_m, z_tgt_m, s=160, marker='x', color='gray',
                        linewidths=1.4, zorder=5)
            SHORT_M_NC = 0.040
            if np.hypot(vx_p2_nc, vz_p2_nc) > 0.05:
                ax2.annotate("", xy=(x_tgt_m, z_tgt_m),
                             xytext=(x_tgt_m - vx_p2_nc*SHORT_M_NC,
                                     z_tgt_m - vz_p2_nc*SHORT_M_NC),
                             arrowprops=dict(arrowstyle='->', color='gray', lw=1.0,
                                             alpha=0.60, linestyle='dashed'),
                             zorder=6)
            ax2.text(x_tgt_m + 0.006, z_tgt_m + 0.007, f"P{idx+1}",
                     fontsize=6.5, color='gray', zorder=7)
            xs_p1 += [x_tgt_mm - vx_nc*SHORT_MM_NC]
            ys_p1 += [-vy_nc*SHORT_MM_NC]
            continue
        fn    = res['face_normal']
        yc    = res['y_cyl']
        zc    = np.cross(fn, yc)
        d_3d  = res['d_3d']
        cn    = res['cn']
        vd    = res['v_dir']
        color = COLOR_OK if res['valid'] else COLOR_BAD
        mkr   = MARKERS[idx]

        # ─ Panel 1 ─
        x_mm = float(np.dot(d_3d, fn)) * 1000
        y_mm = float(np.dot(d_3d, yc)) * 1000
        ax1.scatter(x_mm, y_mm, s=180, marker=mkr, color=color,
                    edgecolors='black', lw=0.7, zorder=5)
        # Freccia corta con punta nel punto di mira, coda a SHORT_MM a monte
        vx = float(np.dot(vd, fn)); vy = float(np.dot(vd, yc))
        x_tgt_mm = float(TARGETS_MM[idx][0])
        SHORT_MM = 40
        x_tail_mm = x_tgt_mm - vx * SHORT_MM
        y_tail_mm = 0.0       - vy * SHORT_MM
        ax1.annotate("", xy=(x_tgt_mm, 0),
                     xytext=(x_tail_mm, y_tail_mm),
                     arrowprops=dict(arrowstyle='->', color=color, lw=1.2, alpha=0.80),
                     zorder=6)
        # Circonferenza della palla al momento del contatto
        BALL_R_M = model.geom_size[ball_geom_id][0]
        bc_3d = d_3d + cn * BALL_R_M
        x_bc = float(np.dot(bc_3d, fn)) * 1000
        y_bc = float(np.dot(bc_3d, yc)) * 1000
        ball_circ = patches.Circle((x_bc, y_bc), BALL_R_M * 1000,
                                    facecolor='none', edgecolor=color,
                                    lw=0.5, alpha=0.25, linestyle='--', zorder=4)
        ax1.add_patch(ball_circ)
        xs_p1 += [x_tail_mm, x_bc - BALL_R_M*1000, x_bc + BALL_R_M*1000]
        ys_p1 += [y_tail_mm, y_bc - BALL_R_M*1000, y_bc + BALL_R_M*1000]
        label_y = y_mm + 12 if y_mm >= 0 else y_mm - 15
        ax1.text(x_mm, label_y, f"P{idx+1}", fontsize=6.5,
                 color=color, ha='center', va='bottom', zorder=7)

        # ─ Panel 2 ─
        xf = float(np.dot(d_3d, fn))
        zf = float(np.dot(d_3d, zc))
        ax2.scatter(xf, zf, s=180, marker=mkr, color=color,
                    edgecolors='black', lw=0.7, zorder=5)
        # Componente della velocita' sul piano fn/z_cyl (punta nel punto di mira)
        vx_p2 = float(np.dot(vd, fn))
        vz_p2 = float(np.dot(vd, zc))
        x_tgt_m = float(TARGETS_MM[idx][0]) / 1000.0
        z_tgt_m = float(TARGETS_MM[idx][1]) / 1000.0
        SHORT_M = 0.040
        if np.hypot(vx_p2, vz_p2) > 0.05:
            ax2.annotate("", xy=(x_tgt_m, z_tgt_m),
                         xytext=(x_tgt_m - vx_p2 * SHORT_M, z_tgt_m - vz_p2 * SHORT_M),
                         arrowprops=dict(arrowstyle='->', color=color,
                                         lw=1.2, alpha=0.80),
                         zorder=6)
        ax2.text(xf + 0.006, zf + 0.007, f"P{idx+1}",
                 fontsize=6.5, color=color, zorder=7)

    PAD = 15
    ax1.set_xlim(min(xs_p1) - PAD, max(xs_p1) + PAD)
    ax1.set_ylim(min(ys_p1) - PAD, max(ys_p1) + PAD)
    ax1.set_aspect('equal')

    # legenda pannello 1
    ax1.legend(fontsize=7.5, loc='upper right')

    # legenda pannello 2
    ax2.legend(handles=[disk], fontsize=7.5, loc='upper right')

    # legenda condivisa in basso
    fig.legend(handles=make_legend_elements(),
               loc='lower center', ncol=4,
               fontsize=8, bbox_to_anchor=(0.5, 0.0))

    plt.tight_layout(rect=[0, 0.13, 1, 1])
    ts_tag = f"ts{model.opt.timestep*1000:.4g}ms"
    out_dir = PROJECT_ROOT / "doc" / "generated" / "diagnostics" / "edge_contact_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"edge_contact_plot_{SPEED_FNAMES[sp_idx]}_{ANGLE_FNAMES[row]}_{ts_tag}.png"
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Grafico salvato: {out_path}")
    plt.close()

print("\nDone.")
