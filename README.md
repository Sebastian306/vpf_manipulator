# Modular Robot Arm in MuJoCo

Simulation system for a modular robotic arm with configurable number of segments.

## Features

- Modular arm with n segments (2n degrees of freedom)
- Each segment has rotation and bending joints
- Dynamic obstacle placement
- Target visualization
- Full physics simulation with collisions
- Velocity and position control modes

## Project Structure

```
modular_arm.py    - Main ModularArmSimulation class
example.py        - Usage example
setup.py          - Package setup
```

## Installation

Requirements: Python 3.8+

```
pip install mujoco numpy
```
## Building C++ source code
Using pybind11 to build the C++ extension module.

```
python setup.py build_ext --inplace
```

## Running

```
python example.py
```

## API Overview

**Constructor parameters:**
- n_segments - number of arm segments
- segment_length - length of each segment
- segment_radius - radius of each segment
- stiff - stiff (position control) or soft (velocity control) mode
- kinematic - kinematic or physical dynamics

**Main methods:**
- add_obstacle() - add spherical obstacle
- add_target() - add target point
- set_joint_velocities() - set joint velocities (soft/kinematic mode)
- set_joint_positions() - set joint positions (stiff mode)
- get_joint_angles() - get current joint angles
- get_end_effector_position() - get end effector position
- step() - execute simulation step
- reset() - reset simulation

## Joint Structure

For n segments, each segment i has:
- rotation_joint_i - rotation around Z axis
- bending_joint_i - bending around Y axis
