# ping-pong-RL

`ping-pong-RL` is a ROS 2 Jazzy-based development environment for building a robotic manipulator capable of playing ping-pong. The project is designed to support simulation, control, and reinforcement learning workflows within a single ROS 2 workspace.

This repository contains the complete ROS 2 workspace. After installing the required dependencies, build the workspace, source the environment, and launch the simulation using the provided launch file.

## Environment

This project has been developed and tested with:

- Ubuntu 24.04
- ROS 2 Jazzy Jalisco
- Gazebo Harmonic

## Installation
- You need to install ROS 2 Jazzy Jalisco from [this link](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
- The correct version of Gazebo is available [here](https://gazebosim.org/docs/harmonic/install_ubuntu/#binary-installation-on-ubuntu) \
You'll also need additional packages that can be installed via apt (sudo apt install “package name”):
- ros-jazzy-ros-gz-bridge
- ros-jazzy-ros-gz
- python3-pip python3-venv python3-dev
- Python builds for ROS interface generation need Empy, so install `empy` in the active virtual environment rather than the unrelated `em` package.
## Getting Started
These commands [build the ROS 2 workspace](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Colcon-Tutorial.html), configure the shell environment, and start the simulation through a [Python launch](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/Launch/Creating-Launch-Files.html) file:
```bash
git clone <repo-url>
cd <repository-root>
pip install -r requirements.txt
colcon build --symlink-install
source install/setup.bash
ros2 launch pp_proj sim.launch.py
```

### Useful links
- [Workspace ROS2](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Creating-A-Workspace/Creating-A-Workspace.html)
- [Package ROS2](https://docs.ros.org/en/jazzy/Tutorials/Beginner-Client-Libraries/Creating-Your-First-ROS2-Package.html)
- [Topic bridge ROS-Gazebo](https://gazebosim.org/docs/latest/ros2_integration/): to learn how to use ROS 2 to communicate with Gazebo
- [How to create custom Gymnasium env](https://gymnasium.farama.org/introduction/create_custom_env/)
- [Definition of action_space, obs_space](https://gymnasium.farama.org/api/spaces/)
