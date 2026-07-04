# Ping-Pong Robot RL

<img src="doc/assets/images/env_mujoco_screen.png" width="600"/>

This project explores how to train a robotic manipulator to hit a ping-pong ball using Reinforcement Learning.
The main working part of the repository is a custom MuJoCo environment where a simulated robot, table, racket and ball are used to train and evaluate SAC policies.

The repository also contains a ROS 2 / Gazebo implementation of the same idea: a simulated robot setup, custom ROS interfaces, Gazebo plugins, launch files, and an RL-agent bridge.
That side of the project is valuable as integration work, but it should be considered experimental: the complete ROS/Gazebo control loop is not yet as reliable as the MuJoCo pipeline, and its remaining issues still need further investigation.

## Project status

| Area | Status | What it contains |
|------|--------|------------------|
| `ping_pong_mujoco/` | Main working pipeline | Gymnasium-style MuJoCo environment, SAC training, evaluation, domain randomization, diagnostics, TensorBoard logging |
| `models_mujoco/` | Training artifacts | Saved models, replay buffers, VecNormalize statistics, checkpoints, monitor logs |
| `src/` | Experimental integration | ROS 2 Jazzy packages, Gazebo Harmonic world, robot model, custom plugins, messages/services, RL-agent bridge |
| `doc/` | Documentation and outputs | Paper, slides, diagrams, screenshots, diagnostic plots, generated results |

For a first look at the project, start with the MuJoCo section. It is the part that best represents the current working result.

---

## MuJoCo RL Environment

The MuJoCo component is a self-contained Python package. It does not require ROS.

It provides:

- a custom ping-pong manipulation environment in MuJoCo;
- trainable policies using Stable-Baselines3 SAC;
- cartesian and joint-space action modes;
- curriculum training, fine-tuning, resume, evaluation, and visual evaluation presets;
- domain randomization for delays, noise and physical parameters;
- optional frame stacking to expose short-term motion history to the policy;
- diagnostics for contacts, trajectories, reward gradients and inverse kinematics.

### Requirements

- Python 3.10+
- A virtual environment (recommended)

### Installation

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` covers: `mujoco`, `gymnasium`, `numpy`, `scipy`, `torch`, `stable-baselines3[extra]`, `tensorboard`, `matplotlib`, `tqdm`, `cloudpickle`.

### Quick start

Open the MuJoCo scene at the robot rest pose:

```bash
python -m ping_pong_mujoco.tools.view_world
```

Run a short SAC training job from the cartesian preset:

```bash
python -m ping_pong_mujoco.tools.train --preset train_sac_cartesian_v2 \
    --timesteps 100000 --device cpu
```

### Training

Training, fine-tuning and evaluation are driven by `train.py` via a `--preset` flag:

```bash
python -m ping_pong_mujoco.tools.train --preset <name>
```

Any explicit CLI flag overrides the corresponding preset value:

```bash
# Use the preset but run for fewer steps and on CPU
python -m ping_pong_mujoco.tools.train --preset train_sac_cartesian_v2 \
    --timesteps 100000 --device cpu
```

#### How presets work

Presets are named dictionaries defined in [ping_pong_mujoco/utils/presets.py](ping_pong_mujoco/utils/presets.py).
Each preset is a complete set of hyperparameters for a training session.
`train.py` parses CLI arguments first, then fills in any value not explicitly provided on the command line from the preset.
This means you can always override individual fields without touching the preset.

#### Available presets

| Preset | Workflow | Action mode | Steps | Notes |
|--------|----------|-------------|-------|-------|
| `train_sac_cartesian_v2` | fresh train | cartesian | 500 k | curriculum difficulty 1.0→1.0 |
| `train_sac_joints_v2` | fresh train | joints | 4 M | curriculum 0.0→1.0 over 40% of run |
| `finetune_sac_cartesian_dr_v2` | fine-tune + DR | cartesian | 5 M | DR factor ramped 0→1 over 60% |
| `finetune_sac_cartesian_dr_v2_fs4` | fine-tune + DR + frame-stack | cartesian | 2 M | 4-frame stack, network surgery |
| `resume_sac_cartesian_dr_v2_fs4` | resume | cartesian | 1 M | continues from latest checkpoint |
| `finetune_sac_joints_dr_v2` | fine-tune + DR | joints | 3 M | DR factor ramped 0→1 over 100% |
| `finetune_sac_joints_dr_v2_fs4` | fine-tune + DR + frame-stack | joints | 2 M | 4-frame stack, network surgery |
| `resume_sac_joints_dr_v2_fs4` | resume | joints | 1 M | continues from latest checkpoint |
| `eval_sac` | headless eval | joints | — | 1 000 ep, 10 parallel envs |
| `visual_eval_sac` | visual eval | cartesian | — | 20 ep with MuJoCo viewer |

**Workflow types:**

- **fresh train** — creates a new numbered run directory (`sac_cartesian1`, `sac_joints2`, …) and trains from scratch. With `resume: True` in the preset it automatically continues from the most recent matching directory.
- **fine-tune** — loads weights, VecNormalize statistics, and replay buffer from an existing model into a *new* run directory; resets episode counters. Used to add Domain Randomization to an already-trained policy.
- **resume** — picks up the most recent matching checkpoint within an existing run directory, restoring model weights, replay buffer, and the best-model threshold.
- **eval** — loads a saved model and runs `n` episodes, reporting success rate and mean return. `visual_eval` opens the MuJoCo viewer.

**Domain Randomization (DR v2)** randomises physical parameters (delays, sensor noise, control gains) each episode. The `dr_factor` parameter scales perturbation intensity from 0 (no randomisation) to 1 (full). Fine-tune presets ramp it from 0 to 1 progressively using `CurriculumDRCallback`.

**Frame stacking (`n_stack=4`)** concatenates the last 4 observations into a single input vector so the policy can observe velocity without explicit finite-difference computation. Fine-tune presets with `fs4` apply *network surgery* to adapt the first layer of the pre-trained network to the enlarged input dimension.

**Saving convention** — each run directory under `models_mujoco/` contains:

| File | Updated |
|------|---------|
| `latest_model.zip` | every checkpoint interval |
| `latest_replay_buffer.pkl` | every checkpoint interval |
| `best_model.zip` | when eval criterion improves |
| `best_replay_buffer.pkl` | when best model is saved |
| `vecnormalize.pkl` | every checkpoint and on exit |
| `params.json` | once per training session, appended |
| `best_eval_score.json` | when best model is saved |

The best-model criterion is configurable per preset: `"reward"` (mean episode return) or `"success_rate"` (fraction of episodes where the ball lands on the table).

### Other tools

Run diagnostics on a trained policy (contact forces, IK, reward gradient, …):

```bash
python -m ping_pong_mujoco.diagnostics.policy_diagnostic_mujoco
python -m ping_pong_mujoco.diagnostics.contact_diagnostic
```

Monitor training in TensorBoard:

```bash
tensorboard --logdir models_mujoco/
```

---

## ROS 2 / Gazebo Prototype

<img src="doc/assets/images/gazebo.png" width="500"/>

The ROS 2 / Gazebo side is an experimental prototype that tries to bring the trained-agent workflow closer to a robotics middleware setup.
It includes a Gazebo world, an SDF robot model, custom Gazebo system plugins, ROS 2 nodes, custom interfaces, and a bridge that lets an RL agent interact with the simulation.

This part is not presented as the stable training path of the project.
The architecture and implementation work are in place, but the complete behavior is still not fully reliable compared with MuJoCo.
In practice, use this section to understand the ROS/Gazebo integration effort and to continue debugging or extending it, not as the recommended way to reproduce the best RL results.

Requires Ubuntu 24.04. Not compatible with other distros without adaptation.

### ROS 2 packages

| Package | Type | Description |
|---------|------|-------------|
| `pp_proj` | Python (ament_python) | Main package: ROS 2 nodes, launch files, RL agent bridge |
| `pp_gazebo_plugins` | C++ (ament_cmake) | Custom Gazebo plugin |
| `pp_proj_interfaces` | C++ (ament_cmake) | Custom ROS 2 message and service definitions |

### Requirements

| Software | Version | Install guide |
|----------|---------|---------------|
| Ubuntu | 24.04 | — |
| ROS 2 | Jazzy Jalisco | [docs.ros.org/en/jazzy](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html) |
| Gazebo | Harmonic | [gazebosim.org/docs/harmonic](https://gazebosim.org/docs/harmonic/install_ubuntu/#binary-installation-on-ubuntu) |

Additional apt packages:

```bash
sudo apt install \
  ros-jazzy-ros-gz-bridge \
  ros-jazzy-ros-gz \
  python3-pip python3-venv python3-dev
```

> **Note on `empy`:** ROS 2 interface generation requires the `empy` package.
> Install it inside the virtual environment — do **not** install the unrelated `em` package.
> ```bash
> pip install empy
> ```

### Build

```bash
git clone <repo-url>
cd <repository-root>

# Build the ROS 2 workspace
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install

# Source the generated environment
source install/setup.bash
```

### Launch

`run_sim.sh` automates the full workflow: it cleans stale processes, rebuilds the workspace, sources the environment, activates the Python venv, waits for the `SimulationManager` ROS service, then starts the RL agent against the Gazebo simulation:

```bash
./run_sim.sh
```

The agent binary is `pp_proj.rl_agent.main`. It accepts `--model`, `--action-mode`, and `--episodes` flags; any extra arguments passed to `run_sim.sh` are forwarded to it.

---

## Repository structure

```
ping-pong-robot-RL/
├── ping_pong_mujoco/                          # Python MuJoCo package
│   ├── envs/
│   │   ├── ping_pong_env.py                   # v1 environment
│   │   ├── ping_pong_env_v2.py                # v2 environment (redesigned reward)
│   │   ├── domain_randomization_v2.py         # DR v2 wrapper (PingPongEnvDR)
│   │   └── two_player_env.py
│   ├── models/
│   │   ├── ping_pong.xml                      # single-player MuJoCo scene
│   │   └── ping_pong_two_player.xml
│   ├── tools/
│   │   ├── train.py                           # training / evaluation entry point
│   │   ├── view_world.py                      # opens MuJoCo viewer at rest pose
│   │   ├── test_env.py
│   │   └── benchmark_gpu.py
│   ├── diagnostics/
│   │   ├── policy_diagnostic_mujoco.py        # episode statistics and trajectory plots
│   │   ├── diagnostic.py                      # general policy diagnostics
│   │   ├── diagnostic_spawn.py                # diagnostics with spawn randomisation
│   │   ├── contact_diagnostic.py              # contact force analysis
│   │   ├── edge_contact_diagnostic.py         # racket-edge contact analysis
│   │   ├── ik_diagnostic.py                   # inverse kinematics validation
│   │   ├── reward_gradient.py                 # reward-landscape visualisation
│   │   └── torso_diagnostic.py
│   └── utils/
│       ├── presets.py                         # named training configurations
│       └── fps_callback.py                    # rolling FPS → TensorBoard
├── models_mujoco/                             # one directory per training run
│   └── <run_name>/                            # e.g. sac_cartesian9/
│       ├── best_model.zip
│       ├── latest_model.zip
│       ├── best_replay_buffer.pkl
│       ├── latest_replay_buffer.pkl
│       ├── vecnormalize.pkl
│       ├── params.json                        # hyperparameters, one entry per session
│       ├── best_eval_score.json
│       ├── tb/                                # TensorBoard event files
│       ├── monitors/                          # per-env Monitor CSV logs
│       └── checkpoints/                       # numbered .zip snapshots
├── src/                                       # ROS 2 workspace
│   ├── pp_proj/
│   │   └── pp_proj/
│   │       ├── launch/
│   │       │   ├── sim.launch.py              # main launch file
│   │       │   └── config.py
│   │       ├── models/manipulator_model/      # robot SDF model
│   │       ├── worlds/ping_pong_world.sdf     # Gazebo world
│   │       ├── rl_agent/                      # bridge between policy and Gazebo
│   │       │   ├── main.py
│   │       │   └── ros_manager.py
│   │       └── ros_nodes/                     # ROS 2 nodes
│   │           ├── simulation_manager.py      # episode reset service
│   │           ├── ballistic_generator.py     # ball trajectory generator
│   │           ├── kinematic.py               # IK / FK node
│   │           ├── joints.py                  # joint controller node
│   │           ├── referee.py                 # ball landing / point scoring
│   │           ├── ros_interface.py           # observation/action bridge
│   │           └── sim_logger.py
│   ├── pp_gazebo_plugins/
│   │   └── src/
│   │       ├── ball_state_system.cpp          # Gazebo system plugin: ball state
│   │       └── manipulator_state_system.cpp   # Gazebo system plugin: robot state
│   └── pp_proj_interfaces/
│       ├── msg/StepInfo.msg                   # custom ROS 2 message
│       └── srv/SetBallState.srv               # custom ROS 2 service
├── doc/
│   ├── paper/                                 # IEEE paper (LaTeX + PDF)
│   ├── presentation/                          # slides (LaTeX + PDF)
│   └── generated/                             # auto-generated outputs
│       ├── training/logs/                     # legacy monitor logs
│       ├── diagnostics/                       # diagnostic plots (PNG)
│       └── results/results.txt
├── requirements.txt                           # Python deps (MuJoCo part only)
└── run_sim.sh                                 # build → launch Gazebo → run RL agent
```

---

## Useful links

- [ROS 2 workspace tutorial](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Creating-A-Workspace/Creating-A-Workspace.html)
- [ROS 2 package tutorial](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Creating-Your-First-ROS2-Package.html)
- [ROS–Gazebo topic bridge](https://gazebosim.org/docs/latest/ros2_integration/)
- [Custom Gymnasium environment](https://gymnasium.farama.org/introduction/create_custom_env/)
- [Gymnasium spaces (action/obs)](https://gymnasium.farama.org/api/spaces/)
