"""
diagnostic.py — Distribuzione visiva degli episodi di evaluation.

Lancia N episodi e genera un campo da ping pong visto dall'alto con:
  × = posizione di spawn (campo avversario)
  ● = punto di primo rimbalzo (campo robot)
  frecce = traiettoria spawn → rimbalzo
  colore = categoria di esito

Uso:
    cd ping_pong_mujoco
    python diagnostic.py --model ../models_mujoco/sac_cartesian5/latest_model.zip --episodes 200
    python diagnostic.py --model ../models_mujoco/sac_cartesian5/latest_model.zip --episodes 200 --save diag.png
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
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.ping_pong_env import PingPongEnv, TABLE_OWN_X, TABLE_OPP_X, TABLE_Y

# ── Categorie di esito (ordinate dal peggio al meglio) ────────────────────────
OUTCOME_ORDER = ['not_touched', 'arm_foul', 'touched', 'net_crossed', 'point']

OUTCOME_COLORS = {
    'not_touched': '#555555',   # grigio scuro
    'arm_foul':    '#8e44ad',   # viola
    'touched':     '#e74c3c',   # rosso
    'net_crossed': '#f1c40f',   # giallo
    'point':       '#27ae60',   # verde
}

OUTCOME_LABELS = {
    'not_touched': 'Non toccata',
    'arm_foul':    'Fallo braccio/torso',
    'touched':     'Toccata, non passa la rete',
    'net_crossed': 'Passa la rete',
    'point':       'Punto',
}


# ── Logica di classificazione ─────────────────────────────────────────────────

def classify(had_contact: bool, arm_hit: bool, net_crossed: bool, success: bool) -> str:
    if success:      return 'point'
    if net_crossed:  return 'net_crossed'
    if had_contact:  return 'touched'
    if arm_hit:      return 'arm_foul'
    return 'not_touched'


# ── Loop di evaluation ────────────────────────────────────────────────────────

def run_episodes(model, vec_env, n_episodes: int) -> list[dict]:
    results = []
    for ep in range(n_episodes):
        obs = vec_env.reset()

        ep_data: dict = dict(
            spawn=None, bounce=None,
            had_contact=False, arm_hit=False, net_crossed=False, success=False,
            ep_return=0.0, ball_flight_time=None,
        )
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, dones, infos = vec_env.step(action)
            done   = bool(dones[0])
            info   = infos[0]
            ep_data['ep_return'] += float(reward[0])

            if ep_data['spawn'] is None and info.get('spawn_pos') is not None:
                ep_data['spawn'] = np.array(info['spawn_pos'], dtype=float)
            if ep_data['bounce'] is None and info.get('bounce_pos') is not None:
                ep_data['bounce'] = np.array(info['bounce_pos'], dtype=float)
            if ep_data['ball_flight_time'] is None and info.get('ball_flight_time') is not None:
                ep_data['ball_flight_time'] = float(info['ball_flight_time'])

            if 'r_contact'   in info: ep_data['had_contact'] = True
            if 'penalty_arm' in info: ep_data['arm_hit']     = True
            if 'r_net_cross' in info: ep_data['net_crossed'] = True
            if info.get('success'):   ep_data['success']     = True

        ep_data['outcome'] = classify(
            ep_data['had_contact'], ep_data['arm_hit'],
            ep_data['net_crossed'], ep_data['success'],
        )
        results.append(ep_data)

        symbol = {'point': '✓', 'net_crossed': '↗', 'touched': '~',
                  'arm_foul': '✗', 'not_touched': '·'}[ep_data['outcome']]
        print(f"  ep {ep+1:4d}/{n_episodes}  {symbol}  {ep_data['outcome']:<28s}"
              f"return={ep_data['ep_return']:+8.1f}")

    return results


# ── Plot ──────────────────────────────────────────────────────────────────────

def _draw_table(ax, include_opponent: bool = True) -> None:
    """Disegna sfondo, tavolo, rete e torso su un asse."""
    ax.axvspan(-2.0,           TABLE_OPP_X[0], color='#e8e8e8', zorder=0)
    ax.axvspan(TABLE_OWN_X[1], 2.2,            color='#e8e8e8', zorder=0)
    if include_opponent:
        ax.add_patch(mpatches.FancyBboxPatch(
            (TABLE_OPP_X[0], TABLE_Y[0]),
            TABLE_OPP_X[1] - TABLE_OPP_X[0], TABLE_Y[1] - TABLE_Y[0],
            boxstyle="square,pad=0", linewidth=1.5,
            edgecolor='#444', facecolor='#d6eaf8', zorder=1,
        ))
    ax.add_patch(mpatches.FancyBboxPatch(
        (TABLE_OWN_X[0], TABLE_Y[0]),
        TABLE_OWN_X[1] - TABLE_OWN_X[0], TABLE_Y[1] - TABLE_Y[0],
        boxstyle="square,pad=0", linewidth=1.5,
        edgecolor='#444', facecolor='#d5f5e3', zorder=1,
    ))
    ax.plot([0, 0], [TABLE_Y[0], TABLE_Y[1]],
            color='#222', linewidth=3, zorder=2, solid_capstyle='round')
    ax.plot([TABLE_OWN_X[1], TABLE_OWN_X[1]], [TABLE_Y[0], TABLE_Y[1]],
            color='#444', linewidth=1.5, linestyle='--', zorder=2, alpha=0.6)
    ax.add_patch(plt.Circle((1.60, 0), 0.11, color='#5d6d7e', zorder=3))
    ax.text(1.60, 0, 'torso', ha='center', va='center',
            fontsize=7, color='white', fontweight='bold', zorder=4)


def plot_results(results: list[dict], save_path: Optional[Path] = None) -> None:
    by_outcome = {k: [ep for ep in results if ep['outcome'] == k]
                  for k in OUTCOME_ORDER}
    n_total = len(results)

    fig = plt.figure(figsize=(24, 7), layout='constrained')
    gs  = fig.add_gridspec(1, 4, width_ratios=[3, 2, 1, 1.5])
    ax      = fig.add_subplot(gs[0])   # campo completo
    ax_zoom = fig.add_subplot(gs[1])   # zoom campo robot
    axb     = fig.add_subplot(gs[2])   # bar chart
    ax_spd  = fig.add_subplot(gs[3])   # distribuzione velocità iniziale

    # ── Pannello 1: campo completo ────────────────────────────────────────────
    _draw_table(ax, include_opponent=True)

    for outcome in OUTCOME_ORDER:
        color = OUTCOME_COLORS[outcome]
        eps   = by_outcome[outcome]
        if not eps:
            continue
        spawns  = [ep['spawn']  for ep in eps if ep['spawn']  is not None]
        bounces = [ep['bounce'] for ep in eps if ep['bounce'] is not None]

        for ep in eps:
            if ep['spawn'] is not None and ep['bounce'] is not None:
                ax.annotate('',
                    xy=(ep['bounce'][0], ep['bounce'][1]),
                    xytext=(ep['spawn'][0], ep['spawn'][1]),
                    arrowprops=dict(arrowstyle='->', color=color, alpha=0.18, lw=0.7),
                    zorder=2,
                )
        if spawns:
            ax.scatter([p[0] for p in spawns], [p[1] for p in spawns],
                       marker='x', s=30, c=color, alpha=0.55, linewidths=1.2, zorder=5)
        if bounces:
            s = 18 if outcome == 'point' else 55
            ax.scatter([p[0] for p in bounces], [p[1] for p in bounces],
                       marker='o', s=s, c=color, alpha=0.85,
                       edgecolors='white', linewidths=0.5, zorder=6)

    ax.set_xlim(-1.55, 2.05)
    ax.set_ylim(-1.0,  1.0)
    ax.set_aspect('equal')
    ax.set_xlabel('X — asse longitudinale (m)', fontsize=10)
    ax.set_ylabel('Y — asse laterale (m)', fontsize=10)
    ax.set_title("Vista dall'alto — spawn (×) e primo rimbalzo (●)", fontsize=11)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.text(-0.685, 0.88, 'Campo avversario', ha='center',
            fontsize=8, color='#2471a3', style='italic')
    ax.text( 0.685, 0.88, 'Campo robot', ha='center',
            fontsize=8, color='#1e8449', style='italic')

    legend_items = [
        Line2D([0], [0], marker='o', color='w',
               markerfacecolor=OUTCOME_COLORS[k], markersize=9,
               label=f"{OUTCOME_LABELS[k]}  ({len(by_outcome[k])})")
        for k in reversed(OUTCOME_ORDER)
    ]
    ax.legend(handles=legend_items, loc='lower left', fontsize=8.5,
              framealpha=0.92, edgecolor='#ccc')

    # ── Pannello 2: zoom campo robot ──────────────────────────────────────────
    _draw_table(ax_zoom, include_opponent=False)

    for outcome in OUTCOME_ORDER:
        color   = OUTCOME_COLORS[outcome]
        bounces = [ep['bounce'] for ep in by_outcome[outcome] if ep['bounce'] is not None]
        if bounces:
            s = 22 if outcome == 'point' else 80
            ax_zoom.scatter([p[0] for p in bounces], [p[1] for p in bounces],
                            marker='o', s=s, c=color, alpha=0.85,
                            edgecolors='white', linewidths=0.6, zorder=5)

    ax_zoom.set_xlim(-0.05, 1.85)
    ax_zoom.set_ylim(TABLE_Y[0] - 0.1, TABLE_Y[1] + 0.1)
    ax_zoom.set_aspect('equal')
    ax_zoom.set_xlabel('X (m)', fontsize=10)
    ax_zoom.set_ylabel('Y (m)', fontsize=10)
    ax_zoom.set_title('Zoom campo robot\n● = punto di primo rimbalzo', fontsize=11)
    ax_zoom.grid(True, alpha=0.3, linewidth=0.5)
    ax_zoom.axhline(0, color='#aaa', linewidth=0.8, linestyle=':', zorder=1)
    ax_zoom.text(0.05, TABLE_Y[1] - 0.05, 'Campo robot', ha='left',
                 fontsize=8, color='#1e8449', style='italic')

    # ── Pannello 3: bar chart ─────────────────────────────────────────────────
    counts = [len(by_outcome[k]) for k in OUTCOME_ORDER]
    colors = [OUTCOME_COLORS[k]  for k in OUTCOME_ORDER]
    labels = [OUTCOME_LABELS[k]  for k in OUTCOME_ORDER]
    y_pos  = np.arange(len(OUTCOME_ORDER))

    bars = axb.barh(y_pos, counts, color=colors, edgecolor='white', linewidth=0.6)
    axb.set_yticks(y_pos)
    axb.set_yticklabels(labels, fontsize=8.5)
    axb.set_xlabel('Episodi', fontsize=9)
    axb.set_title(f'Esiti  (N = {n_total})', fontsize=10)
    axb.invert_yaxis()
    axb.grid(axis='x', alpha=0.3, linewidth=0.5)
    for bar, count in zip(bars, counts):
        pct = 100.0 * count / n_total if n_total else 0.0
        axb.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{pct:.0f}%', va='center', fontsize=8.5)
    axb.set_xlim(0, max(counts, default=1) * 1.3)

    # ── Pannello 4: success rate per bin di tempo di volo ───────────────────────
    # Ogni barra = % di episodi in quel range di tempo che hanno fatto punto.
    # Tempo breve = palla veloce: se le barre a sinistra sono più basse, l'ipotesi è confermata.
    all_ft_eps = [(ep['ball_flight_time'], ep['outcome'] in ('point', 'net_crossed'))
                  for ep in results if ep['ball_flight_time'] is not None]

    if all_ft_eps:
        ft_vals   = np.array([x[0] for x in all_ft_eps])
        is_point  = np.array([x[1] for x in all_ft_eps])  # point o net_crossed
        n_bins    = 8
        bin_edges = np.linspace(ft_vals.min(), ft_vals.max(), n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        bin_width   = bin_edges[1] - bin_edges[0]

        rates, counts = [], []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask  = (ft_vals >= lo) & (ft_vals < hi)
            n     = mask.sum()
            rates.append(100.0 * is_point[mask].sum() / n if n > 0 else np.nan)
            counts.append(int(n))

        bar_colors = ['#27ae60' if (r is not np.nan and r >= 50) else '#e74c3c'
                      for r in rates]
        bars = ax_spd.bar(bin_centers, rates, width=bin_width * 0.85,
                          color=bar_colors, edgecolor='white', linewidth=0.6)

        # Annota il numero di episodi in ogni barra
        for bar, n in zip(bars, counts):
            if n > 0:
                ax_spd.text(bar.get_x() + bar.get_width() / 2,
                            bar.get_height() + 1.5, f'n={n}',
                            ha='center', va='bottom', fontsize=7, color='#555')

        ax_spd.axhline(100.0 * is_point.mean(), color='#333',
                       linestyle='--', linewidth=1.2, alpha=0.6,
                       label=f'media {100.0 * is_point.mean():.0f}%')
        ax_spd.set_xlim(bin_edges[0] - bin_width * 0.3, bin_edges[-1] + bin_width * 0.3)
        ax_spd.set_ylim(0, 115)
        ax_spd.set_xlabel('Tempo di volo (s)\n← veloce    lento →', fontsize=9)
        ax_spd.set_ylabel('Rete superata (%)', fontsize=9)
        ax_spd.set_title('% Rete superata\nper tempo di volo', fontsize=10)
        ax_spd.legend(fontsize=8, framealpha=0.85)
        ax_spd.grid(axis='y', alpha=0.3, linewidth=0.5)

    success_rate = 100.0 * len(by_outcome['point']) / n_total if n_total else 0.0
    fig.suptitle(f'Success rate: {success_rate:.1f}%',
                 x=0.99, ha='right', fontsize=10, color='#1e8449', fontweight='bold')

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot salvato in: {save_path}")
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Diagnostic visiva della distribuzione degli episodi',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--model',       required=True,
                        help='Percorso al .zip del modello (es. ../models_mujoco/sac_cartesian5/latest_model.zip)')
    parser.add_argument('--episodes',    type=int, default=200, help='Numero di episodi')
    parser.add_argument('--algo',        default='sac', choices=['sac', 'ddpg'])
    parser.add_argument('--action-mode', default='cartesian', choices=['cartesian', 'joints'])
    parser.add_argument('--save',        default=None,
                        help='Path per salvare il plot (es. diag.png)')
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    run_dir    = model_path.parent
    if run_dir.name == 'checkpoints':
        run_dir = run_dir.parent
    vec_normalize_path = run_dir / 'vecnormalize.pkl'

    action_mode = args.action_mode

    def make_env() -> PingPongEnv:
        return PingPongEnv(seed=None, difficulty=1.0, action_mode=action_mode)

    vec_env: DummyVecEnv | VecNormalize = DummyVecEnv([make_env])
    if vec_normalize_path.exists():
        vec_env = VecNormalize.load(str(vec_normalize_path), vec_env)
        vec_env.training   = False
        vec_env.norm_reward = False
        print(f'VecNormalize caricato da {vec_normalize_path}')
    else:
        print('VecNormalize non trovato — obs non normalizzate.')

    AlgoCls = SAC if args.algo == 'sac' else DDPG
    model   = AlgoCls.load(str(model_path.with_suffix('')), env=vec_env)
    print(f'Modello:  {model_path.name}  ({args.algo.upper()}, device={model.device})')
    print(f'Episodi:  {args.episodes}\n')

    results = run_episodes(model, vec_env, args.episodes)
    vec_env.close()

    by_outcome = {k: [ep for ep in results if ep['outcome'] == k]
                  for k in OUTCOME_ORDER}
    print('\n── Riepilogo ─────────────────────────────────────────')
    for k in reversed(OUTCOME_ORDER):
        n   = len(by_outcome[k])
        pct = 100.0 * n / len(results) if results else 0.0
        print(f'  {OUTCOME_LABELS[k]:<30s} {n:4d}  ({pct:.1f}%)')
    print('─────────────────────────────────────────────────────')

    save_path = Path(args.save) if args.save else None
    plot_results(results, save_path)


if __name__ == '__main__':
    main()
