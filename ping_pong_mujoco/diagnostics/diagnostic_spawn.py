"""
diagnostic_spawn.py — Spawn scatter only, with 3-group colour coding.

  Green  : point
  Yellow : net_crossed, touched
  Red    : not_touched, edge_hit, arm_foul

Usage:
    python -m ping_pong_mujoco.diagnostics.diagnostic_spawn --model models_mujoco/sac_cartesian5/latest_model.zip --episodes 400
    python -m ping_pong_mujoco.diagnostics.diagnostic_spawn --model models_mujoco/sac_cartesian5/latest_model.zip --episodes 400 --save spawn.png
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

# ── Colour groups ─────────────────────────────────────────────────────────────

_GROUPS = ['miss', 'hit', 'point']

_GROUP_COLOR = {
    'miss':  '#e74c3c',   # red
    'hit':   '#f1c40f',   # yellow
    'point': '#27ae60',   # green
}

_GROUP_LABEL = {
    'miss':  'Missed / edge / arm foul',
    'hit':   'Net crossed / valid hit',
    'point': 'Point',
}

_OUTCOME_TO_GROUP = {
    'not_touched': 'miss',
    'edge_hit':    'miss',
    'arm_foul':    'miss',
    'touched':     'hit',
    'net_crossed': 'hit',
    'point':       'point',
}

OUTCOME_ORDER = ['not_touched', 'arm_foul', 'edge_hit', 'touched', 'net_crossed', 'point']


# ── Episode classification (mirrors diagnostic.py) ────────────────────────────

def classify(had_contact, arm_hit, edge_hit, net_crossed, success):
    if success:      return 'point'
    if net_crossed:  return 'net_crossed'
    if had_contact:  return 'touched'
    if edge_hit:     return 'edge_hit'
    if arm_hit:      return 'arm_foul'
    return 'not_touched'


def _new_ep_buf():
    return dict(
        spawn=None, bounce=None,
        had_contact=False, arm_hit=False, edge_hit=False,
        net_crossed=False, success=False,
        ep_return=0.0, ball_flight_time=None,
    )


def _update_buf(buf, info, reward):
    buf['ep_return'] += reward
    if buf['spawn'] is None and info.get('spawn_pos') is not None:
        buf['spawn'] = np.array(info['spawn_pos'], dtype=float)
    if buf['bounce'] is None and info.get('bounce_pos') is not None:
        buf['bounce'] = np.array(info['bounce_pos'], dtype=float)
    if buf['ball_flight_time'] is None and info.get('ball_flight_time') is not None:
        buf['ball_flight_time'] = float(info['ball_flight_time'])
    if 'r_contact' in info:
        buf['had_contact'] = True
    if 'penalty_arm' in info or info.get('second_contact_type') == 'arm':
        buf['arm_hit'] = True
    if info.get('edge_hit'):
        buf['edge_hit'] = True
    if 'r_net_cross' in info:
        buf['net_crossed'] = True
    elif info.get('landing_pos') is not None and float(info['landing_pos'][0]) < 0 and not info.get('success'):
        buf['net_crossed'] = True
    if info.get('success'):
        buf['success'] = True


_SYM = {'point': '✓', 'net_crossed': '↗', 'touched': '~',
        'edge_hit': '◌', 'arm_foul': '✗', 'not_touched': '·'}


def run_episodes(model, vec_env, n_episodes):
    n_envs  = vec_env.num_envs
    results = []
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


# ── Draw helpers ──────────────────────────────────────────────────────────────

def _draw_table(ax):
    ax.add_patch(mpatches.FancyBboxPatch(
        (TABLE_OPP_X[0], TABLE_Y[0]),
        TABLE_OPP_X[1] - TABLE_OPP_X[0], TABLE_Y[1] - TABLE_Y[0],
        boxstyle='square,pad=0', linewidth=1.5,
        edgecolor='#444', facecolor='#d6eaf8', zorder=1,
    ))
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


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_spawn(results, save_path=None, meta=None):
    n_total = len(results)

    by_group = {g: [] for g in _GROUPS}
    for ep in results:
        g = _OUTCOME_TO_GROUP[ep['outcome']]
        by_group[g].append(ep)

    fig, ax = plt.subplots(figsize=(10, 7), layout='constrained')

    _XLIM = (-1.55, 2.05)
    _YLIM = (-1.0,  1.0)
    _REF_T   = 0.30
    _MAX_LEN = 0.42

    _draw_table(ax)
    ax.axvspan(-3.0, TABLE_OPP_X[0], color='#f2f2f2', zorder=0)
    ax.axvspan(TABLE_OWN_X[1], 2.5,  color='#f2f2f2', zorder=0)

    for group in _GROUPS:
        color = _GROUP_COLOR[group]
        eps   = [ep for ep in by_group[group] if ep['spawn'] is not None]
        sx = [ep['spawn'][0] for ep in eps]
        sy = [ep['spawn'][1] for ep in eps]
        ax.scatter(sx, sy, marker='x', s=28, c=color, alpha=0.60,
                   linewidths=1.3, zorder=5)
        for ep in eps:
            if ep['bounce'] is None or ep['ball_flight_time'] is None:
                continue
            dx = ep['bounce'][0] - ep['spawn'][0]
            dy = ep['bounce'][1] - ep['spawn'][1]
            dist = np.hypot(dx, dy)
            if dist < 1e-3:
                continue
            alen = _MAX_LEN * (_REF_T / ep['ball_flight_time'])
            ux, uy = dx / dist * alen, dy / dist * alen
            ax.annotate('',
                xy=(ep['spawn'][0] + ux, ep['spawn'][1] + uy),
                xytext=(ep['spawn'][0], ep['spawn'][1]),
                arrowprops=dict(arrowstyle='->', color=color, alpha=0.35, lw=0.8),
                zorder=4)

    ax.set_xlim(*_XLIM)
    ax.set_ylim(*_YLIM)
    ax.set_aspect('equal')
    ax.set_xlabel('X (m)', fontsize=10)
    ax.set_ylabel('Y (m)', fontsize=10)
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.text(-0.68, 0.90, 'Opponent side', ha='center', fontsize=8,
            color='#2471a3', style='italic')
    ax.text( 0.68, 0.90, 'Robot side',    ha='center', fontsize=8,
            color='#1e8449', style='italic')

    ax.legend(handles=[
        Line2D([0], [0], marker='x', color=_GROUP_COLOR[g], markersize=8,
               linestyle='None',
               label=f"{_GROUP_LABEL[g]}  ({len(by_group[g])},"
                     f" {100*len(by_group[g])/n_total:.0f}%)")
        for g in reversed(_GROUPS)
    ], loc='upper left', fontsize=9, framealpha=0.92, edgecolor='#ccc')

    meta = meta or {}
    parts = []
    if meta.get('model'):   parts.append(f"model={meta['model']}")
    if meta.get('episodes'): parts.append(f"ep={meta['episodes']}")
    if meta.get('seed') is not None: parts.append(f"seed={meta['seed']}")
    if meta.get('dr'):      parts.append(f"DR f={meta.get('dr_factor', 1.0):.2f}")
    subtitle = ('  |  ' + '  |  '.join(parts)) if parts else ''
    success_rate = 100.0 * len(by_group['point']) / n_total if n_total else 0.0
    fig.suptitle(f'Spawn distribution  —  Success rate: {success_rate:.1f}%{subtitle}',
                 fontsize=12, fontweight='bold')

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {save_path}")
    plt.show()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Spawn scatter — 3-colour outcome grouping',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument('--model',       required=True)
    parser.add_argument('--episodes',    type=int, default=400)
    parser.add_argument('--n-envs',      type=int, default=8)
    parser.add_argument('--algo',        default='sac', choices=['sac', 'ddpg'])
    parser.add_argument('--action-mode', default='cartesian', choices=['cartesian', 'joints'])
    parser.add_argument('--seed',        type=int, default=None)
    parser.add_argument('--sim-freq-hz', type=int, default=1000)
    parser.add_argument('--save',        default=None)
    parser.add_argument('--render',      action='store_true', default=False)
    parser.add_argument('--realtime-factor', type=float, default=1.0)
    parser.add_argument('--env-version', default='v2', choices=['v1', 'v2'])
    parser.add_argument('--dr',          action='store_true', default=False)
    parser.add_argument('--dr-factor',   type=float, default=1.0)
    parser.add_argument('--n-stack',     type=int, default=4)
    args = parser.parse_args()

    model_path = Path(args.model).resolve()
    run_dir    = model_path.parent
    if run_dir.name == 'checkpoints':
        run_dir = run_dir.parent
    vec_normalize_path = run_dir / 'vecnormalize.pkl'

    if args.seed is None:
        args.seed = int(np.random.randint(0, 2**31))
        print(f'Random seed: {args.seed}')
    else:
        print(f'Seed: {args.seed}')

    if args.render:
        args.n_envs = 1
        print('Render active → forced n-envs=1')

    if args.dr:
        from ping_pong_mujoco.envs.domain_randomization_v2 import PingPongEnvDR
        EnvClass = PingPongEnvDR
        print(f'DR active → PingPongEnvDR (dr_factor={args.dr_factor:.2f})')
    elif args.env_version == 'v2':
        EnvClass = PingPongEnvV2
    else:
        EnvClass = PingPongEnv

    def _env_factory(rank):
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
        print(f'SubprocVecEnv with {n_envs} workers')
    else:
        vec_env = DummyVecEnv(env_fns)
        print('DummyVecEnv (1 env)')

    if args.n_stack > 1:
        vec_env = VecFrameStack(vec_env, n_stack=args.n_stack)
        print(f'VecFrameStack: n_stack={args.n_stack}')

    if vec_normalize_path.exists():
        vec_env = VecNormalize.load(str(vec_normalize_path), vec_env)
        vec_env.training    = False
        vec_env.norm_reward = False
        print(f'VecNormalize loaded from {vec_normalize_path}')
    else:
        print('VecNormalize not found — obs not normalised.')

    AlgoCls = SAC if args.algo == 'sac' else DDPG
    model   = AlgoCls.load(str(model_path.with_suffix('')), env=vec_env)
    print(f'Model: {model_path.name}  ({args.algo.upper()}, device={model.device})')
    print(f'Episodes: {args.episodes}  |  parallel envs: {n_envs}\n')

    results = run_episodes(model, vec_env, args.episodes)
    vec_env.close()

    by_group = {g: [ep for ep in results if _OUTCOME_TO_GROUP[ep['outcome']] == g]
                for g in _GROUPS}
    print('\n── Summary ───────────────────────────────────────────')
    for g in reversed(_GROUPS):
        n   = len(by_group[g])
        pct = 100.0 * n / len(results) if results else 0.0
        print(f'  {_GROUP_LABEL[g]:<35s} {n:4d}  ({pct:.1f}%)')
    print('──────────────────────────────────────────────────────')

    model_name = run_dir.name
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
        save_path = diag_dir / f"spawn_{safe_name}_ep{args.episodes}_seed{args.seed}{dr_suffix}{fs_suffix}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    plot_spawn(results, save_path, meta=meta)


if __name__ == '__main__':
    main()
