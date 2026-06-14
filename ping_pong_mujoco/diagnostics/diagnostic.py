"""
diagnostic.py — Distribuzione visiva degli episodi di evaluation.

4 scatter plot in griglia 2×2:
  ① Spawn  + frecce direzione (lunghezza ∝ 1/flight_time → frecce lunghe = palla veloce)
  ② Primo rimbalzo sul campo robot
  ③ Secondo contatto  (◆verde racchetta valida | ◆arancio bordo | × braccio | ■ 2° rimbalzo tavolo)
  ④ Landing dopo colpo  (○ tavolo avv. | △ OOB | ▽ pavimento | ■ tavolo proprio)

Uso:
    cd ping_pong_mujoco
    python -m ping_pong_mujoco.diagnostics.diagnostic --model models_mujoco/sac_cartesian5/latest_model.zip --episodes 400
    python -m ping_pong_mujoco.diagnostics.diagnostic --model models_mujoco/sac_cartesian5/latest_model.zip --episodes 400 --save diag.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from stable_baselines3 import SAC, DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecFrameStack, VecNormalize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv, TABLE_OWN_X, TABLE_OPP_X, TABLE_Y
from ping_pong_mujoco.envs.ping_pong_env_v2 import PingPongEnvV2

# ── Outcome ───────────────────────────────────────────────────────────────────
OUTCOME_ORDER = ['not_touched', 'arm_foul', 'edge_hit', 'touched', 'net_crossed', 'point']

OUTCOME_COLORS = {
    'not_touched': '#111111',
    'arm_foul':    '#8e44ad',
    'edge_hit':    '#e74c3c',
    'touched':     '#c9960c',
    'net_crossed': '#27ae60',
    'point':       '#2980b9',
}

OUTCOME_LABELS = {
    'not_touched': 'Ball missed',
    'arm_foul':    'Arm/torso foul',
    'edge_hit':    'Edge hit (foul)',
    'touched':     'Valid hit, did not clear the net',
    'net_crossed': 'Crossed the net',
    'point':       'Point',
}

# ── Secondo contatto ──────────────────────────────────────────────────────────
_SC_LABELS  = {'racket': 'Racket', 'arm': 'Arm/torso',
               'table': '2nd table bounce', 'floor': 'Floor', 'oob': 'Out of bounds'}
_SC_MARKERS = {'racket': 'D', 'arm': 'X', 'table': 's', 'floor': 'v', 'oob': '^'}

# ── Landing ───────────────────────────────────────────────────────────────────
_LND_MARKERS = {'opp_table': 'o', 'oob': '^', 'floor': 'v', 'own_table': 's', '': 'o'}
_LND_LABELS  = {'opp_table': 'Opponent table', 'oob': 'Out of bounds',
                'floor': 'Floor', 'own_table': 'Own table', '': '?'}



# ── Classificazione ───────────────────────────────────────────────────────────

def classify(had_contact: bool, arm_hit: bool, edge_hit: bool,
             net_crossed: bool, success: bool) -> str:
    if success:      return 'point'
    if net_crossed:  return 'net_crossed'
    if had_contact:  return 'touched'
    if edge_hit:     return 'edge_hit'
    if arm_hit:      return 'arm_foul'
    return 'not_touched'


# ── Loop di evaluation ────────────────────────────────────────────────────────

def _new_ep_buf() -> dict:
    return dict(
        spawn=None, bounce=None,
        second_contact=None, second_contact_type='',
        landing=None, landing_type='',
        had_contact=False, arm_hit=False, edge_hit=False,
        net_crossed=False, success=False,
        ep_return=0.0, ball_flight_time=None, spawn_spin=None,
    )


def _update_buf(buf: dict, info: dict, reward: float) -> None:
    buf['ep_return'] += reward
    if buf['spawn'] is None and info.get('spawn_pos') is not None:
        buf['spawn'] = np.array(info['spawn_pos'], dtype=float)
    if buf['bounce'] is None and info.get('bounce_pos') is not None:
        buf['bounce'] = np.array(info['bounce_pos'], dtype=float)
    if buf['ball_flight_time'] is None and info.get('ball_flight_time') is not None:
        buf['ball_flight_time'] = float(info['ball_flight_time'])
    if buf['spawn_spin'] is None and info.get('spawn_spin') is not None:
        buf['spawn_spin'] = float(info['spawn_spin'])
    if buf['second_contact'] is None and info.get('second_contact_pos') is not None:
        buf['second_contact']      = np.array(info['second_contact_pos'], dtype=float)
        buf['second_contact_type'] = info.get('second_contact_type', '')
    if info.get('landing_pos') is not None:
        buf['landing']      = np.array(info['landing_pos'], dtype=float)
        buf['landing_type'] = info.get('landing_type', '')
    if 'r_contact' in info:
        buf['had_contact'] = True
    # arm foul: V1 usa 'penalty_arm'; V2 traccia via second_contact_type='arm'
    if 'penalty_arm' in info or info.get('second_contact_type') == 'arm':
        buf['arm_hit'] = True
    if info.get('edge_hit'):
        buf['edge_hit'] = True
    # net_crossed: V1 usa 'r_net_cross'; V2: landing_pos[0]<0 (lato avversario) e non è punto
    if 'r_net_cross' in info:
        buf['net_crossed'] = True
    elif info.get('landing_pos') is not None and float(info['landing_pos'][0]) < 0 and not info.get('success'):
        buf['net_crossed'] = True
    if info.get('success'):
        buf['success'] = True


_SYM = {'point': '✓', 'net_crossed': '↗', 'touched': '~',
        'edge_hit': '◌', 'arm_foul': '✗', 'not_touched': '·'}


def run_episodes(model, vec_env, n_episodes: int) -> list[dict]:
    n_envs  = vec_env.num_envs
    results: list[dict] = []
    bufs    = [_new_ep_buf() for _ in range(n_envs)]
    obs     = vec_env.reset()

    while len(results) < n_episodes:
        actions, _ = model.predict(obs, deterministic=True)
        obs, rewards, dones, infos = vec_env.step(actions)

        for i in range(n_envs):
            _update_buf(bufs[i], infos[i], float(rewards[i]))

            if dones[i]:
                buf = bufs[i]
                buf['outcome'] = classify(
                    buf['had_contact'], buf['arm_hit'], buf['edge_hit'],
                    buf['net_crossed'], buf['success'],
                )
                results.append(buf)
                n = len(results)
                sym = _SYM[buf['outcome']]
                print(f"  ep {n:4d}/{n_episodes}  {sym}  {buf['outcome']:<28s}"
                      f"return={buf['ep_return']:+8.1f}")
                bufs[i] = _new_ep_buf()
                if n >= n_episodes:
                    break

    return results[:n_episodes]


# ── Helpers grafici ───────────────────────────────────────────────────────────

def _jitter(xs: list, ys: list, scale: float,
            rng: np.random.Generator) -> tuple[list, list]:
    return (
        [x + rng.uniform(-scale, scale) for x in xs],
        [y + rng.uniform(-scale, scale) for y in ys],
    )


def _clip_to_border(px: float, py: float,
                    xlim: tuple, ylim: tuple) -> tuple[float, float, bool]:
    """Se (px,py) è fuori dai limiti, lo proietta sul bordo nella direzione corretta.
    Ritorna (x, y, clipped): clipped=True se il punto è stato spostato sul bordo."""
    x0, x1 = xlim
    y0, y1 = ylim
    if x0 <= px <= x1 and y0 <= py <= y1:
        return px, py, False
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = px - cx, py - cy
    ts = []
    if dx > 0:  ts.append((x1 - cx) / dx)
    elif dx < 0: ts.append((x0 - cx) / dx)
    if dy > 0:  ts.append((y1 - cy) / dy)
    elif dy < 0: ts.append((y0 - cy) / dy)
    t = min(ts)
    bx = float(np.clip(cx + t * dx, x0, x1))
    by = float(np.clip(cy + t * dy, y0, y1))
    return bx, by, True


def _draw_table(ax, side: str = 'both') -> None:
    if side in ('both', 'opp'):
        ax.add_patch(mpatches.FancyBboxPatch(
            (TABLE_OPP_X[0], TABLE_Y[0]),
            TABLE_OPP_X[1] - TABLE_OPP_X[0], TABLE_Y[1] - TABLE_Y[0],
            boxstyle='square,pad=0', linewidth=1.5,
            edgecolor='#444', facecolor='#d6eaf8', zorder=1,
        ))
    if side in ('both', 'own'):
        ax.add_patch(mpatches.FancyBboxPatch(
            (TABLE_OWN_X[0], TABLE_Y[0]),
            TABLE_OWN_X[1] - TABLE_OWN_X[0], TABLE_Y[1] - TABLE_Y[0],
            boxstyle='square,pad=0', linewidth=1.5,
            edgecolor='#444', facecolor='#d5f5e3', zorder=1,
        ))
    ax.plot([0, 0], [TABLE_Y[0], TABLE_Y[1]],
            color='#222', linewidth=2.5, zorder=2, solid_capstyle='round')
    ax.add_patch(plt.Circle((1.60, 0), 0.11, color='#5d6d7e', zorder=3))
    ax.text(1.60, 0, 'torso', ha='center', va='center',
            fontsize=6, color='white', fontweight='bold', zorder=4)


def _setup_ax(ax, xlim, ylim, title):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=9)
    ax.set_ylabel('Y (m)', fontsize=9)
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.25, linewidth=0.5)


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(results: list[dict], save_path: Optional[Path] = None,
                 hide_points: bool = True,
                 meta: Optional[dict] = None) -> None:
    skip = {'point'} if hide_points else set()
    by_outcome = {k: [ep for ep in results if ep['outcome'] == k]
                  for k in OUTCOME_ORDER}
    n_total = len(results)

    fig = plt.figure(figsize=(26, 13), layout='constrained')
    gs  = fig.add_gridspec(2, 3, width_ratios=[2.2, 2.2, 1.1])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])
    axb = fig.add_subplot(gs[0, 2])
    axf = fig.add_subplot(gs[1, 2])

    _FULL_XLIM  = (-1.55, 2.05)
    _FULL_YLIM  = (-1.0,  1.0)
    _LAND_XLIM  = (-3.2,  3.2)
    _LAND_YLIM  = (-1.6,  1.6)
    _OWN_XLIM  = (-0.10, 1.80)
    _OWN_YLIM  = (TABLE_Y[0] - 0.12, TABLE_Y[1] + 0.12)

    # ═══════════════════════════════════════════════════════════════════════════
    # ① Spawn + frecce direzione
    # ═══════════════════════════════════════════════════════════════════════════
    _draw_table(ax1, side='both')
    ax1.axvspan(-3.0, TABLE_OPP_X[0], color='#f2f2f2', zorder=0)
    ax1.axvspan(TABLE_OWN_X[1], 2.5,  color='#f2f2f2', zorder=0)

    _REF_T   = 0.30   # tempo di riferimento (palla più veloce)
    _MAX_LEN = 0.42   # lunghezza freccia al tempo di riferimento [m]

    for outcome in OUTCOME_ORDER:
        if outcome in skip:
            continue
        color = OUTCOME_COLORS[outcome]
        valid = [ep for ep in by_outcome[outcome] if ep['spawn'] is not None]
        sx = [ep['spawn'][0] for ep in valid]
        sy = [ep['spawn'][1] for ep in valid]
        ax1.scatter(sx, sy, marker='x', s=26, c=color, alpha=0.55,
                    linewidths=1.2, zorder=5)
        for ep in valid:
            if ep['bounce'] is None or ep['ball_flight_time'] is None:
                continue
            dx = ep['bounce'][0] - ep['spawn'][0]
            dy = ep['bounce'][1] - ep['spawn'][1]
            dist = np.hypot(dx, dy)
            if dist < 1e-3:
                continue
            alen = _MAX_LEN * (_REF_T / ep['ball_flight_time'])
            ux, uy = dx / dist * alen, dy / dist * alen
            ax1.annotate('',
                xy=(ep['spawn'][0] + ux, ep['spawn'][1] + uy),
                xytext=(ep['spawn'][0], ep['spawn'][1]),
                arrowprops=dict(arrowstyle='->', color=color, alpha=0.40, lw=0.8),
                zorder=4)

    _setup_ax(ax1, _FULL_XLIM, _FULL_YLIM,
              '① Spawn  ×  +  arrow = direction / speed')
    ax1.text(-0.68, 0.90, 'Opponent side', ha='center', fontsize=7.5,
             color='#2471a3', style='italic')
    ax1.text( 0.68, 0.90, 'Robot side',    ha='center', fontsize=7.5,
             color='#1e8449', style='italic')
    ax1.legend(handles=[
        Line2D([0],[0], marker='x', color=OUTCOME_COLORS[k], markersize=7,
               linestyle='None', label=f"{OUTCOME_LABELS[k]} ({len(by_outcome[k])})")
        for k in reversed(OUTCOME_ORDER)
    ], loc='upper left', bbox_to_anchor=(0, -0.12),
       ncol=2, fontsize=7.5, framealpha=0.92, edgecolor='#ccc')

    # ═══════════════════════════════════════════════════════════════════════════
    # ② Primo rimbalzo (campo robot)
    # ═══════════════════════════════════════════════════════════════════════════
    _draw_table(ax2, side='own')
    ax2.axvspan(-0.3, TABLE_OWN_X[0], color='#f2f2f2', zorder=0)
    ax2.axvspan(TABLE_OWN_X[1], 2.0,  color='#f2f2f2', zorder=0)

    pre_bounce = [ep for ep in results
                  if ep['bounce'] is None
                  and ep['second_contact'] is not None
                  and ep['second_contact_type'] in ('racket', 'arm')
                  and ep['outcome'] not in skip]

    for outcome in OUTCOME_ORDER:
        if outcome in skip:
            continue
        color   = OUTCOME_COLORS[outcome]
        bounces = [ep['bounce'] for ep in by_outcome[outcome]
                   if ep['bounce'] is not None]
        if bounces:
            s = 18 if outcome == 'point' else 52
            ax2.scatter([p[0] for p in bounces], [p[1] for p in bounces],
                        marker='o', s=s, c=color, alpha=0.80,
                        edgecolors='white', linewidths=0.5, zorder=5)

    if pre_bounce:
        pb_xs, pb_ys, pb_cs = [], [], []
        for ep in pre_bounce:
            px, py = float(ep['second_contact'][0]), float(ep['second_contact'][1])
            bx, by, _ = _clip_to_border(px, py, _OWN_XLIM, _OWN_YLIM)
            pb_xs.append(bx); pb_ys.append(by)
            pb_cs.append(OUTCOME_COLORS[ep['outcome']])
        ax2.scatter(pb_xs, pb_ys, marker='*', s=90, c=pb_cs, alpha=0.90,
                    edgecolors='white', linewidths=0.4, zorder=6)

    _setup_ax(ax2, _OWN_XLIM, _OWN_YLIM, '② First bounce — robot side')
    ax2.text(0.05, TABLE_Y[1] - 0.05, 'Robot side', ha='left', fontsize=7.5,
             color='#1e8449', style='italic')
    legend_handles_ax2 = [
        Line2D([0],[0], marker='o', color='w', markerfacecolor=OUTCOME_COLORS[k],
               markersize=8, label=f"{OUTCOME_LABELS[k]} ({len(by_outcome[k])})")
        for k in reversed(OUTCOME_ORDER)
    ]
    if pre_bounce:
        legend_handles_ax2.append(
            Line2D([0],[0], marker='*', color='#555', markersize=8,
                   linestyle='None', label=f"Pre-bounce contact ({len(pre_bounce)})")
        )
    ax2.legend(handles=legend_handles_ax2,
               loc='upper left', bbox_to_anchor=(0, -0.12),
               ncol=2, fontsize=7.5, framealpha=0.92, edgecolor='#ccc')

    # ═══════════════════════════════════════════════════════════════════════════
    # ③ Secondo contatto  (racchetta | braccio | 2° rimbalzo)
    # ═══════════════════════════════════════════════════════════════════════════
    skip3 = skip | {'net_crossed', 'touched'}
    skip4 = skip - {'point'}

    _draw_table(ax3, side='own')
    ax3.axvspan(-0.3, TABLE_OWN_X[0], color='#f2f2f2', zorder=0)
    ax3.axvspan(TABLE_OWN_X[1], 2.0,  color='#f2f2f2', zorder=0)

    sc_by_ctype: dict[str, list] = {}
    for ep in results:
        if ep['outcome'] in skip3:
            continue
        if (ep['bounce'] is None and ep['second_contact'] is not None
                and ep['second_contact_type'] in ('racket', 'arm')):
            continue  # contatto ante-rimbalzo: mostrato in plot ②
        if ep['second_contact'] is not None:
            sc_by_ctype.setdefault(ep['second_contact_type'], []).append(ep)
        elif ep['outcome'] == 'not_touched':
            if ep['landing'] is not None:
                ltype = ep['landing_type']
                ctype = ltype if ltype in _SC_MARKERS else 'oob'
                proxy = dict(ep, second_contact=ep['landing'], second_contact_type=ctype)
                sc_by_ctype.setdefault(ctype, []).append(proxy)
            elif ep['bounce'] is not None:
                proxy = dict(ep, second_contact=ep['bounce'], second_contact_type='table')
                sc_by_ctype.setdefault('table', []).append(proxy)

    for ctype, eps in sc_by_ctype.items():
        marker = _SC_MARKERS.get(ctype, 'o')
        xs, ys, cs = [], [], []
        for ep in eps:
            px, py = float(ep['second_contact'][0]), float(ep['second_contact'][1])
            bx, by, _ = _clip_to_border(px, py, _OWN_XLIM, _OWN_YLIM)
            xs.append(bx); ys.append(by)
            cs.append(OUTCOME_COLORS[ep['outcome']])
        ax3.scatter(xs, ys, marker=marker, s=50, c=cs, alpha=0.80,
                    edgecolors='white', linewidths=0.5, zorder=5)

    _setup_ax(ax3, _OWN_XLIM, _OWN_YLIM,
              '③ Second contact  (◆=racket  ×=arm  ■=2nd bounce)')

    count_sc3: dict[str, int] = {}
    for eps in sc_by_ctype.values():
        for ep in eps:
            count_sc3[ep['outcome']] = count_sc3.get(ep['outcome'], 0) + 1
    outcome_handles_sc = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=OUTCOME_COLORS[k],
               markersize=7, label=f"{OUTCOME_LABELS[k]} ({count_sc3[k]})")
        for k in OUTCOME_ORDER if k not in skip3 and k in count_sc3
    ]
    shape_handles_sc = [
        Line2D([0], [0], marker=_SC_MARKERS[ct], color='#555', markerfacecolor='#aaa',
               markersize=7, linestyle='None', label=_SC_LABELS[ct])
        for ct in sc_by_ctype if ct in _SC_MARKERS
    ]
    ax3.legend(handles=outcome_handles_sc + shape_handles_sc,
               loc='upper left', bbox_to_anchor=(0, -0.12),
               ncol=3, fontsize=7.5, framealpha=0.92, edgecolor='#ccc')

    # ═══════════════════════════════════════════════════════════════════════════
    # ④ Landing dopo colpo della racchetta
    # ═══════════════════════════════════════════════════════════════════════════
    _draw_table(ax4, side='both')
    ax4.axvspan(-3.2, TABLE_OPP_X[0], color='#f2f2f2', zorder=0)
    ax4.axvspan(TABLE_OWN_X[1], 2.5,  color='#f2f2f2', zorder=0)

    lnd_by_ltype: dict[str, list] = {}
    for ep in results:
        if ep['landing'] is None or ep['outcome'] in skip4:
            continue
        if (ep['bounce'] is None and ep['second_contact'] is not None
                and ep['second_contact_type'] in ('racket', 'arm')):
            continue  # contatto ante-rimbalzo: mostrato in plot ②
        lnd_by_ltype.setdefault(ep['landing_type'], []).append(ep)

    for ltype, eps in lnd_by_ltype.items():
        marker = _LND_MARKERS.get(ltype, 'o')
        xs, ys, cs = [], [], []
        for ep in eps:
            px, py = float(ep['landing'][0]), float(ep['landing'][1])
            bx, by, _ = _clip_to_border(px, py, _LAND_XLIM, _LAND_YLIM)
            xs.append(bx); ys.append(by)
            cs.append(OUTCOME_COLORS[ep['outcome']])
        ax4.scatter(xs, ys, marker=marker, s=50, c=cs, alpha=0.80,
                    edgecolors='white', linewidths=0.5, zorder=5)

    _setup_ax(ax4, _LAND_XLIM, _LAND_YLIM,
              '④ Landing after hit  (○=opp.table  △=OOB  ▽=floor  ■=own.table)')
    ax4.text(-0.68, 1.42, 'Opponent side', ha='center', fontsize=7.5,
             color='#2471a3', style='italic')
    ax4.text( 0.68, 1.42, 'Robot side',    ha='center', fontsize=7.5,
             color='#1e8449', style='italic')
    # OOB boundary lines
    ax4.axvline(-3.0, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.6)
    ax4.axvline( 3.0, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.6)
    ax4.axhline(-1.5, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.6)
    ax4.axhline( 1.5, color='#e74c3c', linewidth=0.8, linestyle=':', alpha=0.6)
    outcome_handles = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=OUTCOME_COLORS[k],
               markersize=7, label=f"{OUTCOME_LABELS[k]} ({len([e for e in results if e['outcome']==k and e['landing'] is not None])})")
        for k in OUTCOME_ORDER if k not in skip4
        and any(e['outcome'] == k and e['landing'] is not None for e in results)
    ]
    shape_handles = [
        Line2D([0], [0], marker=m, color='#555', markerfacecolor='#aaa',
               markersize=7, linestyle='None', label=_LND_LABELS[lt])
        for lt, m in _LND_MARKERS.items() if lt and lt in lnd_by_ltype
    ]
    ax4.legend(handles=outcome_handles + shape_handles,
               loc='upper left', bbox_to_anchor=(0, -0.12),
               ncol=3, fontsize=7.5, framealpha=0.92, edgecolor='#ccc')

    missing_lines = [
        f"{OUTCOME_LABELS[k]}: {sum(1 for e in results if e['outcome']==k and e['landing'] is None)}"
        for k in OUTCOME_ORDER
        if k not in skip4 and any(e['outcome']==k and e['landing'] is None for e in results)
    ]
    if missing_lines:
        ax4.text(0.98, 0.02, "No landing:\n" + "\n".join(missing_lines),
                 transform=ax4.transAxes, fontsize=6.5, va='bottom', ha='right',
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='#fdebd0', alpha=0.85))

    # ═══════════════════════════════════════════════════════════════════════════
    # Bar chart outcome
    # ═══════════════════════════════════════════════════════════════════════════
    counts = [len(by_outcome[k]) for k in OUTCOME_ORDER]
    colors = [OUTCOME_COLORS[k]  for k in OUTCOME_ORDER]
    labels = [OUTCOME_LABELS[k]  for k in OUTCOME_ORDER]
    y_pos  = np.arange(len(OUTCOME_ORDER))

    bars = axb.barh(y_pos, counts, color=colors, edgecolor='white', linewidth=0.6)
    axb.set_yticks(y_pos)
    axb.set_yticklabels(labels, fontsize=8)
    axb.set_xlabel('Episodes', fontsize=9)
    axb.set_title(f'Outcomes  (N = {n_total})', fontsize=10)
    axb.invert_yaxis()
    axb.grid(axis='x', alpha=0.3, linewidth=0.5)
    for bar, count in zip(bars, counts):
        pct = 100.0 * count / n_total if n_total else 0.0
        axb.text(bar.get_width() + 0.4, bar.get_y() + bar.get_height() / 2,
                 f'{pct:.0f}%', va='center', fontsize=8.5)
    axb.set_xlim(0, max(counts, default=1) * 1.35)

    # ═══════════════════════════════════════════════════════════════════════════
    # Flight time vs success rate
    # ═══════════════════════════════════════════════════════════════════════════
    all_ft = [(ep['ball_flight_time'], ep['outcome'] in ('point', 'net_crossed'))
              for ep in results if ep['ball_flight_time'] is not None]

    if all_ft:
        ft_vals = np.array([x[0] for x in all_ft])
        is_good = np.array([x[1] for x in all_ft])
        n_bins  = 8
        edges   = np.linspace(ft_vals.min(), ft_vals.max(), n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bwidth  = edges[1] - edges[0]

        rates, ns = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (ft_vals >= lo) & (ft_vals < hi)
            n    = int(mask.sum())
            rates.append(100.0 * is_good[mask].sum() / n if n > 0 else np.nan)
            ns.append(n)

        bar_cols = ['#27ae60' if (r == r and r >= 50) else '#e74c3c' for r in rates]
        bars_ft  = axf.bar(centers, rates, width=bwidth * 0.85,
                           color=bar_cols, edgecolor='white', linewidth=0.6)
        for bar, n in zip(bars_ft, ns):
            if n > 0 and bar.get_height() > 0:
                axf.text(bar.get_x() + bar.get_width() / 2,
                         bar.get_height() + 1.5, f'n={n}',
                         ha='center', va='bottom', fontsize=6.5, color='#555')

        mean_rate = 100.0 * is_good.mean()
        axf.axhline(mean_rate, color='#333', linestyle='--', linewidth=1.2, alpha=0.7,
                    label=f'mean {mean_rate:.0f}%')
        axf.set_xlim(edges[0] - bwidth * 0.3, edges[-1] + bwidth * 0.3)
        axf.set_ylim(0, 115)
        axf.set_xlabel('Flight time (s)\n← fast    slow →', fontsize=8.5)
        axf.set_ylabel('Net crossed (%)', fontsize=8.5)
        axf.set_title('% Net crossed\nby flight time', fontsize=10)
        axf.legend(fontsize=8, framealpha=0.85)
        axf.grid(axis='y', alpha=0.3, linewidth=0.5)

    success_rate = 100.0 * len(by_outcome['point']) / n_total if n_total else 0.0
    meta = meta or {}
    subtitle_parts = []
    if meta.get('model'):
        subtitle_parts.append(f"model={meta['model']}")
    if meta.get('episodes'):
        subtitle_parts.append(f"ep={meta['episodes']}")
    if meta.get('seed') is not None:
        subtitle_parts.append(f"seed={meta['seed']}")
    if meta.get('dr'):
        subtitle_parts.append(f"DR f={meta.get('dr_factor', 1.0):.2f}")
    subtitle = ('  |  ' + '  |  '.join(subtitle_parts)) if subtitle_parts else ''
    title_color = '#8e44ad' if meta.get('dr') else '#1e8449'
    dr_tag = f"  [DR f={meta.get('dr_factor', 1.0):.2f}]" if meta.get('dr') else ''
    fs_tag = f"  [FS n={meta.get('n_stack', 1)}]" if meta.get('n_stack', 1) > 1 else ''
    fig.suptitle(f'Diagnostic{dr_tag}{fs_tag}  —  Success rate: {success_rate:.1f}%{subtitle}',
                 fontsize=12, fontweight='bold', color=title_color)

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot salvato in: {save_path}")
    plt.show()


# ── Analisi traiettorie "touched" ─────────────────────────────────────────────

def plot_trajectory_analysis(results: list[dict],
                              save_path: Optional[Path] = None) -> None:
    """Istogrammi per tutte le categorie di outcome, stesso schema colori dei grafici scatter."""
    by_outcome = {k: [ep for ep in results if ep['outcome'] == k] for k in OUTCOME_ORDER}

    if not any(by_outcome.values()):
        print("Nessun episodio — analisi traiettorie saltata.")
        return

    # Gruppi per gli istogrammi: not_touched/arm_foul/edge_hit → unico gruppo nero; point omesso
    _HIST_GROUPS  = ['foul', 'touched', 'net_crossed']
    _HIST_COLORS  = {'foul': '#e74c3c', 'touched': OUTCOME_COLORS['touched'],
                     'net_crossed': OUTCOME_COLORS['net_crossed']}
    _HIST_LABELS  = {'foul': 'Missed / arm foul / edge',
                     'touched': OUTCOME_LABELS['touched'],
                     'net_crossed': OUTCOME_LABELS['net_crossed']}
    _MERGE_TO     = {'not_touched': 'foul', 'arm_foul': 'foul', 'edge_hit': 'foul',
                     'touched': 'touched', 'net_crossed': 'net_crossed'}

    def _merge(vals_by_outcome: dict) -> dict:
        merged: dict[str, list] = {g: [] for g in _HIST_GROUPS}
        for outcome, vals in vals_by_outcome.items():
            group = _MERGE_TO.get(outcome)
            if group:
                merged[group].extend(vals)
        return merged

    def _hist(ax, vals_by_outcome, xlabel, title, bins=10):
        merged = _merge(vals_by_outcome)
        active = [g for g in _HIST_GROUPS if merged[g]]
        all_vals = [v for g in active for v in merged[g]]
        if not all_vals:
            return
        edges = np.histogram_bin_edges(all_vals, bins=bins)
        vals_list   = [merged[g] for g in active]
        colors_list = [_HIST_COLORS[g] for g in active]
        labels_list = [f'{_HIST_LABELS[g]}  (N={len(merged[g])})' for g in active]
        ax.hist(vals_list, bins=edges, histtype='barstacked',
                color=colors_list, edgecolor=colors_list,
                linewidth=1.5, label=labels_list)
        for g in active:
            ax.axvline(np.mean(merged[g]), color=_HIST_COLORS[g],
                       linestyle='--', linewidth=1.2, alpha=0.9)
        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_ylabel('Episodes', fontsize=9)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.legend(fontsize=7.5)
        ax.grid(alpha=0.3, linewidth=0.5)

    def _get(outcome, fn):
        return [v for ep in by_outcome[outcome] if (v := fn(ep)) is not None]

    def _vals(fn):
        return {k: _get(k, fn) for k in OUTCOME_ORDER}

    def _vx(ep):
        if ep['spawn'] is None or ep['bounce'] is None or not ep['ball_flight_time']:
            return None
        return (ep['bounce'][0] - ep['spawn'][0]) / ep['ball_flight_time']

    def _vy_abs(ep):
        if ep['spawn'] is None or ep['bounce'] is None or not ep['ball_flight_time']:
            return None
        return abs((ep['bounce'][1] - ep['spawn'][1]) / ep['ball_flight_time'])

    def _xy_angle(ep):
        vx_ = _vx(ep)
        vy_ = _vy_abs(ep)
        if vx_ is None or vy_ is None or vx_ <= 0:
            return None
        return np.degrees(np.arctan2(vy_, vx_))

    n_total = len(results)
    counts  = {k: len(v) for k, v in by_outcome.items()}
    fig, axes = plt.subplots(3, 4, figsize=(24, 14), layout='constrained')
    axes[2, 3].set_visible(False)
    fig.suptitle(
        '  '.join(f'{OUTCOME_LABELS[k]}: {counts[k]} ({100*counts[k]/n_total:.1f}%)'
                  for k in OUTCOME_ORDER if counts[k] > 0),
        fontsize=10, fontweight='bold',
    )

    # ① Flight time
    _hist(axes[0, 0], _vals(lambda ep: ep['ball_flight_time']),
          'Flight time (s)\n← fast         slow →', '① Flight time')

    # ② vx
    _hist(axes[0, 1], _vals(_vx),
          'vx spawn→bounce (m/s)', '② Horizontal ball speed (vx)')

    # ③ |vy|
    _hist(axes[0, 2], _vals(_vy_abs),
          '|vy| spawn→bounce (m/s)', '③ Lateral ball component (|vy|)')

    # ④ Angolo XY
    _hist(axes[0, 3], _vals(_xy_angle),
          'XY angle (°)\n0° = straight, 90° = parallel to Y', '④ Trajectory angle in XY plane')

    # ⑤ Spawn X/Y
    _hist(axes[1, 0], _vals(lambda ep: ep['spawn'][0] if ep['spawn'] is not None else None),
          'Spawn X (m)\n← far         near →', '⑤ Spawn X position')
    _hist(axes[2, 0], _vals(lambda ep: ep['spawn'][1] if ep['spawn'] is not None else None),
          'Spawn Y (m)\n← left         right →', '⑤b Spawn Y position')

    # ⑥ Bounce X/Y
    _hist(axes[1, 1], _vals(lambda ep: ep['bounce'][0] if ep['bounce'] is not None else None),
          'Bounce X (m)\n← net         back →', '⑥ Bounce X on robot side')
    _hist(axes[2, 1], _vals(lambda ep: ep['bounce'][1] if ep['bounce'] is not None else None),
          'Bounce Y (m)\n← left         right →', '⑥b Bounce Y on robot side')

    # ⑦ Contact X/Y
    _hist(axes[1, 2], _vals(lambda ep: ep['second_contact'][0] if ep['second_contact'] is not None else None),
          'Contact X (m)\n← net         back →', '⑦ Racket contact X position')
    _hist(axes[2, 2], _vals(lambda ep: ep['second_contact'][1] if ep['second_contact'] is not None else None),
          'Contact Y (m)\n← left         right →', '⑦b Racket contact Y position')

    # ⑧ Ball spin
    _hist(axes[1, 3], _vals(lambda ep: ep['spawn_spin']),
          'Ball spin |ω| (rad/s)', '⑧ Ball spin at launch')

    if save_path:
        out = save_path.parent / f"{save_path.stem}_trajectory_analysis.png"
        fig.savefig(out, dpi=150, bbox_inches='tight')
        print(f"Analisi traiettorie salvata in: {out}")
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Diagnostic visiva degli episodi (4 scatter plot)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--model',       required=True,
                        help='Percorso al .zip del modello')
    parser.add_argument('--episodes',    type=int, default=400)
    parser.add_argument('--n-envs',      type=int, default=8,
                        help='Numero di env paralleli (SubprocVecEnv se >1)')
    parser.add_argument('--algo',        default='sac', choices=['sac', 'ddpg'])
    parser.add_argument('--action-mode', default='cartesian', choices=['cartesian', 'joints'])
    parser.add_argument('--seed',         type=int, default=None,
                        help='Seme RNG (default: casuale)')
    parser.add_argument('--sim-freq-hz',  type=int, default=1000,
                        help='Frequenza simulazione MuJoCo (deve corrispondere al timestep nel XML)')
    parser.add_argument('--save',         default=None)
    parser.add_argument('--show-points', action='store_true', default=False,
                        help='Mostra anche i successi (punti verdi) negli scatter')
    parser.add_argument('--render',       action='store_true', default=False,
                        help='Apre il viewer MuJoCo (forza n-envs=1)')
    parser.add_argument('--realtime-factor', type=float, default=1.0,
                        help='Fattore velocità rendering: 1.0=real-time, 0.5=metà, 0.0=illimitato')
    parser.add_argument('--env-version', default='v2', choices=['v1', 'v2'],
                        help='Versione env: v1=PingPongEnv (originale), v2=PingPongEnvV2 (reward ridisegnata)')
    parser.add_argument('--dr', action='store_true', default=False,
                        help='Usa PingPongEnvDR (osservazioni ritardate) invece di PingPongEnv')
    parser.add_argument('--dr-factor', type=float, default=1.0,
                        help='Fattore curriculum DR [0,1]: 0=MuJoCo nominale, 1=DR completa (solo con --dr)')
    parser.add_argument('--n-stack', type=int, default=1,
                        help='Frame stacking: numero di osservazioni impilate (deve corrispondere al training)')
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    run_dir    = model_path.parent
    if run_dir.name == 'checkpoints':
        run_dir = run_dir.parent
    vec_normalize_path = run_dir / 'vecnormalize.pkl'

    if args.seed is None:
        args.seed = int(np.random.randint(0, 2**31))
        print(f'Seed generato casualmente: {args.seed}')
    else:
        print(f'Seed: {args.seed}')

    if args.render:
        args.n_envs = 1
        print('Render attivo → forzato n-envs=1')

    if args.dr:
        from ping_pong_mujoco.envs.domain_randomization_v2 import PingPongEnvDR
        EnvClass = PingPongEnvDR
        print(f'DR attivo → PingPongEnvDR (dr_factor={args.dr_factor:.2f})')
    elif args.env_version == 'v2':
        EnvClass = PingPongEnvV2
        print('Env: PingPongEnvV2 (reward ridisegnata)')
    else:
        EnvClass = PingPongEnv

    def _env_factory(rank: int):
        # rank-0 gets the viewer when --render is set; others run headless
        render_mode     = "human" if (args.render and rank == 0) else None
        realtime_factor = args.realtime_factor if args.render else 0.0
        kwargs = dict(seed=args.seed + rank, difficulty=1.0,
                      action_mode=args.action_mode, sim_freq_hz=args.sim_freq_hz,
                      render_mode=render_mode, realtime_factor=realtime_factor)
        if args.dr:
            kwargs['dr_factor'] = args.dr_factor
        return lambda: EnvClass(**kwargs)

    n_envs  = max(1, args.n_envs)
    env_fns = [_env_factory(i) for i in range(n_envs)]
    if n_envs > 1:
        vec_env = SubprocVecEnv(env_fns)
        print(f'SubprocVecEnv con {n_envs} workers')
    else:
        vec_env = DummyVecEnv(env_fns)
        print('DummyVecEnv (1 env)')

    if args.n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=args.n_stack)
        print(f'VecFrameStack: n_stack={args.n_stack}, obs_dim={vec_env.observation_space.shape[0]}')

    if vec_normalize_path.exists():
        vec_env = VecNormalize.load(str(vec_normalize_path), vec_env)
        vec_env.training    = False
        vec_env.norm_reward = False
        print(f'VecNormalize caricato da {vec_normalize_path}')
    else:
        print('VecNormalize non trovato — obs non normalizzate.')

    AlgoCls = SAC if args.algo == 'sac' else DDPG
    model   = AlgoCls.load(str(model_path.with_suffix('')), env=vec_env)
    print(f'Modello:  {model_path.name}  ({args.algo.upper()}, device={model.device})')
    print(f'Episodi:  {args.episodes}  |  env paralleli: {n_envs}\n')

    results = run_episodes(model, vec_env, args.episodes)
    vec_env.close()

    by_outcome = {k: [ep for ep in results if ep['outcome'] == k]
                  for k in OUTCOME_ORDER}
    ep_returns = [ep['ep_return'] for ep in results]
    mean_reward = float(np.mean(ep_returns)) if ep_returns else 0.0
    std_reward  = float(np.std(ep_returns))  if ep_returns else 0.0
    print('\n── Riepilogo ─────────────────────────────────────────')
    for k in reversed(OUTCOME_ORDER):
        n   = len(by_outcome[k])
        pct = 100.0 * n / len(results) if results else 0.0
        print(f'  {OUTCOME_LABELS[k]:<30s} {n:4d}  ({pct:.1f}%)')
    print(f'  Mean return : {mean_reward:.2f} ± {std_reward:.2f}')
    print('─────────────────────────────────────────────────────')

    model_name = run_dir.name  # e.g. "sac_cartesian5"
    meta = {'model': model_name, 'episodes': args.episodes, 'seed': args.seed,
            'dr': args.dr, 'dr_factor': args.dr_factor, 'n_stack': args.n_stack}

    diag_dir = PROJECT_ROOT / "doc" / "generated" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.save:
        save_path = Path(args.save)
        if not save_path.is_absolute():
            save_path = diag_dir / save_path
    else:
        safe_name = model_name.replace(' ', '_')
        dr_suffix = f'_dr{int(round(args.dr_factor * 100))}' if args.dr else ''
        fs_suffix = f'_fs{args.n_stack}' if args.n_stack > 1 else ''
        save_path = diag_dir / f"diag_{safe_name}_ep{args.episodes}_seed{args.seed}{dr_suffix}{fs_suffix}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plot_results(results, save_path, hide_points=not args.show_points, meta=meta)
    plot_trajectory_analysis(results, save_path)


if __name__ == '__main__':
    main()
