"""
torso_diagnostic.py — Diagnosi episodi con palle dirette verso la zona torso.

Lancia N episodi con landing forzato vicino al torso (x≈1.10-1.37, y≈±0.20),
cattura la posizione di racchetta e giunti al momento degli eventi chiave
(primo contatto, arm hit) e stampa statistiche aggregate.

Uso:
    python -m ping_pong_mujoco.diagnostics.torso_diagnostic
    python -m ping_pong_mujoco.diagnostics.torso_diagnostic --model models_mujoco/joints1 --n-episodes 30 --render
    python -m ping_pong_mujoco.diagnostics.torso_diagnostic --action-mode cartesian --n-episodes 20
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ping_pong_mujoco.envs.ping_pong_env import PingPongEnv, TABLE_Z, NET_Z, _G, _SPAWN_X, _SPAWN_Y, _SPAWN_Z, _T_FLIGHT
from stable_baselines3 import DDPG
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

MODEL_DIR = PROJECT_ROOT / "models_mujoco"

# Zona torso: palle che atterrano vicino alla base del robot (x=1.60, y=0)
_TORSO_LAND_X = (1.10, 1.37)
_TORSO_LAND_Y = (-0.20, 0.20)


# -- Env specializzato ----------------------------------------------------------

class TorsoBallEnv(PingPongEnv):
    """
    PingPongEnv con due estensioni:
    1. _sample_trajectory forza il landing nella zona torso.
    2. step() cacha la posizione di racchetta + giunti al momento degli eventi
       (primo contatto racchetta, arm hit) prima che DummyVecEnv possa resettare.
       I cache NON vengono azzerati in reset() — li gestisce il loop diagnostico.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm_hit_state:  dict | None = None   # stato al momento dell'arm hit
        self.contact_state:  dict | None = None   # stato al primo contatto racchetta

    # -- Traiettoria forzata verso il torso -----------------------------------

    def _sample_trajectory(self):
        rng = self._rng
        for _ in range(500):
            x0 = rng.uniform(*_SPAWN_X)
            y0 = rng.uniform(*_SPAWN_Y)
            z0 = rng.uniform(*_SPAWN_Z)
            xT = rng.uniform(*_TORSO_LAND_X)
            yT = rng.uniform(*_TORSO_LAND_Y)
            t  = rng.uniform(*_T_FLIGHT)
            vx = (xT - x0) / t
            vy = (yT - y0) / t
            vz = (TABLE_Z - z0) / t + 0.5 * _G * t
            if not (0.4 <= vx <= 7.0):
                continue
            if np.sqrt(vx**2 + vy**2 + vz**2) > 9.0:
                continue
            t_net = -x0 / vx
            if z0 + vz * t_net - 0.5 * _G * t_net**2 < NET_Z + 0.05:
                continue
            return x0, y0, z0, vx, vy, vz
        # Fallback garantito verso il torso
        x0, y0, z0 = -0.60, 0.0, TABLE_Z + 0.40
        vx = (1.20 - x0) / 0.55
        vz = (TABLE_Z - z0) / 0.55 + 0.5 * _G * 0.55
        return x0, y0, z0, vx, 0.0, vz

    # -- Caching eventi -------------------------------------------------------

    def _snap(self) -> dict:
        """Snapshot dello stato sensori corrente."""
        sd = self.data.sensordata
        return {
            "ball_pos":   sd[self._sl_ball_pos].copy(),
            "racket_pos": sd[self._sl_racket_pos].copy(),
            "joints":     sd[self._sl_joints].copy(),
        }

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if self.contact_state is None and "r_contact" in info:
            self.contact_state = self._snap()
        if self.arm_hit_state is None and "penalty_arm" in info:
            self.arm_hit_state = self._snap()
        return obs, reward, terminated, truncated, info


# -- Helpers -------------------------------------------------------------------

def _outcome(info: dict, steps: int, max_steps: int) -> str:
    if info.get("success"):                  return "SUCCESS"
    if "penalty_arm" in info:                return "ARM_HIT"
    if "penalty_racket_torso" in info:       return "RKT_TORSO"
    if "penalty_oob" in info:                return "OOB"
    if "penalty_floor" in info:              return "FLOOR"
    if "penalty_double_bounce" in info:      return "DBL_BOUNCE"
    if "penalty_double_hit" in info:         return "DBL_HIT"
    if steps >= max_steps:                   return "TRUNCATED"
    return "UNKNOWN"


def _latest_run(action_mode: str) -> Path | None:
    prefix = "joints" if action_mode == "joints" else "cartesian"
    if not MODEL_DIR.exists():
        return None
    dirs = [
        d for d in MODEL_DIR.iterdir()
        if d.is_dir() and d.name.startswith(prefix) and d.name[len(prefix):].isdigit()
    ]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


# -- Main ----------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    # -- Percorsi --------------------------------------------------------------
    if args.model:
        run_dir = Path(args.model)
        if run_dir.is_file():
            run_dir = run_dir.parent
        if run_dir.name == "checkpoints":
            run_dir = run_dir.parent
        model_path = args.model if Path(args.model).is_file() else str(run_dir / "latest_model")
    else:
        run_dir = _latest_run(args.action_mode)
        if run_dir is None:
            print(f"Nessuna run trovata in {MODEL_DIR}. Usa --model.")
            return
        model_path = str(run_dir / "latest_model")

    print(f"Run dir     : {run_dir}")
    print(f"Model       : {model_path}")
    print(f"Action mode : {args.action_mode}")
    print(f"Episodi     : {args.n_episodes}")
    print(f"Landing zone: x=[{_TORSO_LAND_X[0]},{_TORSO_LAND_X[1]}]  "
          f"y=[{_TORSO_LAND_Y[0]},{_TORSO_LAND_Y[1]}]  (torso @ x=1.60, y=0)")

    # -- Env -------------------------------------------------------------------
    raw_envs: list[TorsoBallEnv] = []

    def _make():
        e = TorsoBallEnv(
            max_episode_steps=args.max_episode_steps,
            control_freq_hz=50,
            sim_freq_hz=1000,
            render_mode="human" if args.render else None,
            realtime_factor=args.realtime_factor if args.render else 0.0,
            action_mode=args.action_mode,
        )
        raw_envs.append(e)
        return Monitor(e)

    vec_env: DummyVecEnv | VecNormalize = DummyVecEnv([_make])
    vec_norm_path = run_dir / "vecnormalize.pkl"
    if vec_norm_path.exists():
        vec_env = VecNormalize.load(str(vec_norm_path), vec_env)
        vec_env.training = False
        vec_env.norm_reward = False
        print(f"VecNormalize: {vec_norm_path}")

    model = DDPG.load(model_path, env=vec_env)
    raw_env = raw_envs[0]
    max_steps = args.max_episode_steps

    # -- Loop episodi ----------------------------------------------------------
    outcomes:        list[str]        = []
    arm_hit_rackets: list[np.ndarray] = []
    arm_hit_joints:  list[np.ndarray] = []
    arm_hit_balls:   list[np.ndarray] = []
    contact_rackets: list[np.ndarray] = []

    hdr = (f"{'Ep':>3}  {'Outcome':<11} {'Steps':>5}  "
           f"{'Contact':>8}  {'Racket @ evento (x, y, z)':<26}  Giunti (waist..z_wrist)")
    print(f"\n{hdr}")
    print("-" * 108)

    for ep in range(args.n_episodes):
        # Azzera cache prima dell'episodio (la reset() interna non le tocca)
        raw_env.arm_hit_state = None
        raw_env.contact_state = None

        obs = vec_env.reset()
        done = False
        steps = 0
        contact_step: int | None = None
        last_info: dict = {}

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done_arr, info_arr = vec_env.step(action)
            done = bool(done_arr[0])
            last_info = info_arr[0]
            steps += 1
            if contact_step is None and "r_contact" in last_info:
                contact_step = steps

        outcome = _outcome(last_info, steps, max_steps)
        outcomes.append(outcome)

        arm_state = raw_env.arm_hit_state
        con_state = raw_env.contact_state

        if arm_state is not None:
            arm_hit_rackets.append(arm_state["racket_pos"])
            arm_hit_joints.append(arm_state["joints"])
            arm_hit_balls.append(arm_state["ball_pos"])
        if con_state is not None:
            contact_rackets.append(con_state["racket_pos"])

        # Riga per episodio
        event_state = arm_state if arm_state is not None else con_state
        contact_str = f"@step {contact_step:>3}" if contact_step else "      ---"
        if event_state is not None:
            rp = event_state["racket_pos"]
            pos_str = f"({rp[0]:+.2f}, {rp[1]:+.2f}, {rp[2]:+.2f})"
        else:
            pos_str = "         n/a"
        joints_str = ""
        if arm_state is not None and len(arm_state["joints"]) == 6:
            joints_str = "  ".join(f"{j:+.2f}" for j in arm_state["joints"])

        print(f"{ep+1:>3}  {outcome:<11} {steps:>5}  "
              f"{contact_str}  {pos_str:<26}  {joints_str}")

    # -- Riepilogo -------------------------------------------------------------
    n = len(outcomes)
    print("\n" + "=" * 65)
    print("  RIEPILOGO")
    print("=" * 65)
    for label in ["SUCCESS", "ARM_HIT", "OOB", "FLOOR", "DBL_BOUNCE", "DBL_HIT", "TRUNCATED", "UNKNOWN"]:
        c = outcomes.count(label)
        if c:
            bar = "#" * c + "." * (n - c)
            print(f"  {label:<12}: {c:>3}/{n}  ({100*c/n:5.1f}%)  {bar}")

    if arm_hit_rackets:
        arr  = np.stack(arm_hit_rackets)
        barr = np.stack(arm_hit_balls)
        print(f"\nRacchetta al momento ARM_HIT ({len(arr)} eventi):")
        for i, dim in enumerate(["x", "y", "z"]):
            print(f"  {dim}: {arr[:,i].mean():+.3f} ± {arr[:,i].std():.3f}"
                  f"  [{arr[:,i].min():+.3f}, {arr[:,i].max():+.3f}]")
        print(f"Palla al momento ARM_HIT:")
        for i, dim in enumerate(["x", "y", "z"]):
            print(f"  {dim}: {barr[:,i].mean():+.3f} ± {barr[:,i].std():.3f}"
                  f"  [{barr[:,i].min():+.3f}, {barr[:,i].max():+.3f}]")

    if arm_hit_joints:
        jarr  = np.stack(arm_hit_joints)
        names = ["waist", "shoulder", "elbow", "x_wrist", "y_wrist", "z_wrist"]
        print(f"\nGiunti al momento ARM_HIT:")
        for i, name in enumerate(names):
            print(f"  {name:<10}: {jarr[:,i].mean():+.3f} ± {jarr[:,i].std():.3f}"
                  f"  [{jarr[:,i].min():+.3f}, {jarr[:,i].max():+.3f}]")

    if contact_rackets:
        carr = np.stack(contact_rackets)
        print(f"\nRacchetta al primo contatto ({len(carr)} eventi):")
        for i, dim in enumerate(["x", "y", "z"]):
            print(f"  {dim}: {carr[:,i].mean():+.3f} ± {carr[:,i].std():.3f}"
                  f"  [{carr[:,i].min():+.3f}, {carr[:,i].max():+.3f}]")

    vec_env.close()


def main():
    parser = argparse.ArgumentParser(description="Diagnosi palle verso la zona torso")
    parser.add_argument("--model",             type=str,   default=None,
                        help="Percorso modello .zip o cartella run")
    parser.add_argument("--n-episodes",        type=int,   default=20)
    parser.add_argument("--render",            action="store_true",
                        help="Apri il viewer MuJoCo")
    parser.add_argument("--realtime-factor",   type=float, default=0.5,
                        help="Fattore velocità se --render (0.5 = metà velocità)")
    parser.add_argument("--action-mode",       type=str,   default="joints",
                        choices=["cartesian", "joints"])
    parser.add_argument("--max-episode-steps", type=int,   default=500)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
