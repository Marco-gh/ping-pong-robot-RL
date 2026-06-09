"""
reward_gradient.py — Gradiente di r_landing nel piano XY (vista dall'alto).

Mostra il reward che un colpo produce in funzione del punto di atterraggio,
sovrapposto alla vista top-down del campo. Utile per capire il segnale di
apprendimento che l'agente riceve in ogni regione del campo.

Uso:
    python -m ping_pong_mujoco.diagnostics.reward_gradient
    python -m ping_pong_mujoco.diagnostics.reward_gradient --save gradient.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.envs.ping_pong_env import TABLE_OWN_X, TABLE_OPP_X, TABLE_Y
from ping_pong_mujoco.envs.ping_pong_env_v2 import (
    W_LANDING_V2, W_CONTACT_V2, W_POINT_V2, NET_EXTRA_DIST, LANDING_SIGMA,
)

# ── Griglia ───────────────────────────────────────────────────────────────────
_XLIM = (-2.2,  2.6)
_YLIM = (-1.35, 1.35)
_NX   = 600
_NY   = 400


_R_MAX = W_LANDING_V2 + W_POINT_V2   # reward massima: punto sul tavolo avversario


def _reward_grid(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Calcola r_landing + r_point vettorialmente su una griglia (X, Y)."""
    x_cl = np.clip(X, TABLE_OPP_X[0], TABLE_OPP_X[1])
    y_cl = np.clip(Y, TABLE_Y[0], TABLE_Y[1])
    dist = np.hypot(X - x_cl, Y - y_cl)
    dist = np.where(X > 0.0, dist + NET_EXTRA_DIST, dist)
    r_landing = W_LANDING_V2 * np.exp(-dist / LANDING_SIGMA)
    on_opp_table = (
        (X >= TABLE_OPP_X[0]) & (X <= TABLE_OPP_X[1]) &
        (Y >= TABLE_Y[0])     & (Y <= TABLE_Y[1])
    )
    r_point = np.where(on_opp_table, W_POINT_V2, 0.0)
    return r_landing + r_point


def _draw_field(ax) -> None:
    """Tavolo (contorni), rete e torso — stile coerente con diagnostic.py."""
    # Contorno campo avversario
    ax.add_patch(mpatches.FancyBboxPatch(
        (TABLE_OPP_X[0], TABLE_Y[0]),
        TABLE_OPP_X[1] - TABLE_OPP_X[0], TABLE_Y[1] - TABLE_Y[0],
        boxstyle='square,pad=0', linewidth=2.0,
        edgecolor='#2980b9', facecolor='none', zorder=3,
    ))
    # Contorno campo robot
    ax.add_patch(mpatches.FancyBboxPatch(
        (TABLE_OWN_X[0], TABLE_Y[0]),
        TABLE_OWN_X[1] - TABLE_OWN_X[0], TABLE_Y[1] - TABLE_Y[0],
        boxstyle='square,pad=0', linewidth=2.0,
        edgecolor='#27ae60', facecolor='none', zorder=3,
    ))
    # Rete
    ax.plot([0, 0], [TABLE_Y[0], TABLE_Y[1]],
            color='white', linewidth=3.5, zorder=4, solid_capstyle='round')
    ax.plot([0, 0], [TABLE_Y[0], TABLE_Y[1]],
            color='#222', linewidth=1.5, zorder=5,
            solid_capstyle='round', linestyle='--')
    # Torso
    ax.add_patch(plt.Circle((1.60, 0), 0.11, color='#5d6d7e', zorder=6))
    ax.text(1.60, 0, 'torso', ha='center', va='center',
            fontsize=6.5, color='white', fontweight='bold', zorder=7)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Gradiente r_landing nel piano XY.',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--save', default=None,
                        help='Salva il plot in file (es. gradient.png)')
    args = parser.parse_args()

    xs = np.linspace(*_XLIM, _NX)
    ys = np.linspace(*_YLIM, _NY)
    X, Y = np.meshgrid(xs, ys)
    Z = _reward_grid(X, Y)

    fig, ax = plt.subplots(figsize=(14, 7))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    # ── Heatmap ───────────────────────────────────────────────────────────────
    img = ax.imshow(
        Z,
        origin='lower',
        extent=[_XLIM[0], _XLIM[1], _YLIM[0], _YLIM[1]],
        aspect='equal',
        cmap='plasma',
        vmin=0,
        vmax=_R_MAX,
        zorder=1,
    )

    # ── Isolinee principali ───────────────────────────────────────────────────
    levels_white = [int(W_CONTACT_V2), 200, 400, 600, 800, 1000]
    cs = ax.contour(X, Y, Z, levels=levels_white,
                    colors='white', linewidths=0.8, alpha=0.55, zorder=2)
    ax.clabel(cs, fmt={v: f'{v:.0f}' for v in levels_white},
              fontsize=7.5, colors='white', inline=True)

    # ── Campo e torso ─────────────────────────────────────────────────────────
    _draw_field(ax)

    # ── Etichette zone ────────────────────────────────────────────────────────
    ax.text(-0.685, 1.18, "Opponent's side", ha='center', fontsize=9,
            color='#aed6f1', fontweight='bold', zorder=8)
    ax.text( 0.685, 1.18, "Robot's side", ha='center', fontsize=9,
            color='#a9dfbf', fontweight='bold', zorder=8)
    # ── Assi e layout ─────────────────────────────────────────────────────────
    ax.set_xlim(*_XLIM)
    ax.set_ylim(*_YLIM)
    ax.set_aspect('equal')
    ax.set_xlabel("X (m)   ← opponent's side  |  robot's side →",
                  fontsize=10, color='#ddd')
    ax.set_ylabel('Y (m)', fontsize=10, color='#ddd')
    ax.tick_params(colors='#bbb', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#555')
    ax.grid(True, alpha=0.12, linewidth=0.4, color='white', zorder=0)

    # ── Colorbar ──────────────────────────────────────────────────────────────
    cbar = fig.colorbar(img, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label('Reward', fontsize=10, color='#ddd')
    cbar.ax.yaxis.set_tick_params(color='#bbb')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#bbb', fontsize=8)



    # ── Titolo ────────────────────────────────────────────────────────────────
    fig.tight_layout()

    fig.suptitle(
        'Reward by ball landing position',
        fontsize=13, fontweight='bold', color='#eee',
    )

    diag_dir = PROJECT_ROOT / "doc" / "generated" / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.save:
        out = Path(args.save)
        if not out.is_absolute():
            out = diag_dir / out
    else:
        out = diag_dir / 'reward_gradient.png'
    out.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(out, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    print(f'Salvato in: {out}')
    plt.show()


if __name__ == '__main__':
    main()
