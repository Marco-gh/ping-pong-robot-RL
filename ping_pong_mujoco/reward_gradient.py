"""
reward_gradient.py — Gradiente di r_landing nel piano XY (vista dall'alto).

Mostra il reward che un colpo produce in funzione del punto di atterraggio,
sovrapposto alla vista top-down del campo. Utile per capire il segnale di
apprendimento che l'agente riceve in ogni regione del campo.

Uso:
    cd ping_pong_mujoco
    python reward_gradient.py
    python reward_gradient.py --save gradient.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.ping_pong_env import TABLE_OWN_X, TABLE_OPP_X, TABLE_Y
from ping_pong_mujoco.ping_pong_env_v2 import (
    W_LANDING_V2, W_CONTACT_V2, NET_EXTRA_DIST, LANDING_SIGMA,
)

# ── Griglia ───────────────────────────────────────────────────────────────────
_XLIM = (-2.2,  2.6)
_YLIM = (-1.35, 1.35)
_NX   = 600
_NY   = 400


def _reward_grid(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Calcola r_landing vettorialmente su una griglia (X, Y)."""
    x_cl = np.clip(X, TABLE_OPP_X[0], TABLE_OPP_X[1])
    y_cl = np.clip(Y, TABLE_Y[0], TABLE_Y[1])
    dist = np.hypot(X - x_cl, Y - y_cl)
    dist = np.where(X > 0.0, dist + NET_EXTRA_DIST, dist)
    return W_LANDING_V2 * np.exp(-dist / LANDING_SIGMA)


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
        vmax=W_LANDING_V2,
        zorder=1,
    )

    # ── Isolinee principali ───────────────────────────────────────────────────
    levels_white = [200, 400, 600, 800]
    cs = ax.contour(X, Y, Z, levels=levels_white,
                    colors='white', linewidths=0.8, alpha=0.55, zorder=2)
    ax.clabel(cs, fmt={v: f'{v:.0f}' for v in levels_white},
              fontsize=7.5, colors='white', inline=True)

    # Isolinea W_CONTACT — confine critico: sotto questo valore il landing
    # vale meno del semplice contatto con la palla
    cs_c = ax.contour(X, Y, Z, levels=[W_CONTACT_V2],
                      colors=['#ff6b6b'], linewidths=2.2, zorder=2)
    ax.clabel(cs_c,
              fmt={W_CONTACT_V2: f'r = W_CONTACT ({W_CONTACT_V2:.0f})'},
              fontsize=8.5, colors='#ff6b6b', inline=True)

    # ── Campo e torso ─────────────────────────────────────────────────────────
    _draw_field(ax)

    # ── Etichette zone ────────────────────────────────────────────────────────
    ax.text(-0.685, 1.18, 'Campo avversario', ha='center', fontsize=9,
            color='#aed6f1', fontweight='bold', zorder=8)
    ax.text( 0.685, 1.18, 'Campo robot', ha='center', fontsize=9,
            color='#a9dfbf', fontweight='bold', zorder=8)
    ax.text(0.0, TABLE_Y[0] - 0.08, 'rete', ha='center', fontsize=7,
            color='#ccc', style='italic', zorder=8)
    ax.text(TABLE_OWN_X[1] + 0.06, 0, 'baseline\nrobot', ha='left',
            fontsize=6.5, color='#a9dfbf', va='center', zorder=8)

    # Linea verticale alla baseline del robot (confine W_CONTACT)
    ax.axvline(TABLE_OWN_X[1], color='#ff6b6b', linewidth=1.0,
               linestyle=':', alpha=0.6, zorder=2)

    # ── Assi e layout ─────────────────────────────────────────────────────────
    ax.set_xlim(*_XLIM)
    ax.set_ylim(*_YLIM)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)   ← campo avversario  |  campo robot →',
                  fontsize=10, color='#ddd')
    ax.set_ylabel('Y (m)', fontsize=10, color='#ddd')
    ax.tick_params(colors='#bbb', labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#555')
    ax.grid(True, alpha=0.12, linewidth=0.4, color='white', zorder=0)

    # ── Colorbar ──────────────────────────────────────────────────────────────
    cbar = fig.colorbar(img, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label('r_landing', fontsize=10, color='#ddd')
    cbar.ax.yaxis.set_tick_params(color='#bbb')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='#bbb', fontsize=8)

    # Segna W_CONTACT sulla colorbar
    cbar.ax.axhline(y=W_CONTACT_V2 / W_LANDING_V2,
                    color='#ff6b6b', linewidth=1.8, linestyle='--')
    cbar.ax.text(1.08, W_CONTACT_V2 / W_LANDING_V2,
                 f'W_CONTACT\n({W_CONTACT_V2:.0f})',
                 transform=cbar.ax.transAxes, fontsize=7, color='#ff6b6b',
                 va='center')

    # ── Titolo ────────────────────────────────────────────────────────────────
    fig.suptitle(
        f'Gradiente r_landing = W_LANDING × exp(−miss_dist / σ)\n'
        f'W_LANDING = {W_LANDING_V2:.0f}    '
        f'σ = {LANDING_SIGMA:.3f} m    '
        f'NET_EXTRA_DIST = {NET_EXTRA_DIST:.4f} m    '
        f'W_CONTACT = {W_CONTACT_V2:.0f}',
        fontsize=10.5, fontweight='bold', color='#eee', y=1.01,
    )

    fig.tight_layout()

    if args.save:
        out = Path(args.save)
        fig.savefig(out, dpi=150, bbox_inches='tight',
                    facecolor=fig.get_facecolor())
        print(f'Salvato in: {out}')
    else:
        plt.show()


if __name__ == '__main__':
    main()
