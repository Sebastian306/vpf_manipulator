# VPF Robot Arm Simulation

Simulation of a kinematically redundant n-segment manipulator with obstacle avoidance using the Vector Potential Field (VPF) method. The computational core is written in C++, the physics simulation runs in MuJoCo (Python), connected via pybind11.

| ![output1](media/output1.gif) | ![output2](media/output2.gif) | ![output3](media/output3.gif) |
|:-----------------------------:|:-----------------------------:|:-----------------------------:|

---

## Table of Contents

1. [Building and Running](#building-and-running)
2. [Scenario Configuration](#scenario-configuration)
3. [Parameter Optimizer](#parameter-optimizer)
4. [Algorithm Parameters](#algorithm-parameters)
5. [Theoretical Background](#theoretical-background)
   - [Forward Kinematics](#forward-kinematics)
   - [Moore-Penrose Pseudoinverse](#moore-penrose-pseudoinverse)
   - [VPF Potential Fields](#vpf-potential-fields)
   - [Damped Pseudoinverse with Constraints](#damped-pseudoinverse-with-constraints)

---

## Building and Running

### Requirements

```
pip install mujoco numpy pybind11 pyyaml
```

C++17 compiler (MSVC on Windows, gcc/clang on Linux).

### Building the C++ Module

After any change in `src/`:

```bash
python setup.py build_ext --inplace
```

Produces `vpf_simulation.cp3xx-*.pyd` (Windows) or `.so` (Linux).

### Running the Simulation

```bash
python main.py [scenario_name] [--seed SEED] [--startup-delay SECONDS]
```

| Argument | Default | Description |
|---|---|---|
| `scenario_name` | `random_scenario` | Key from the `scenarios:` section in `scenarios.yaml` |
| `--seed SEED` | *(scenario default)* | Override the random seed for obstacle/target generation |
| `--startup-delay SECONDS` | `0` | Keep the viewer open for N seconds before starting — use this to position the camera |
| `--record PATH` | *(disabled)* | Record the simulation to an MP4 file at the given path (requires `pip install imageio imageio-ffmpeg`) |
| `--record-fps FPS` | `60` | Frames per second for the recorded video |

The MuJoCo Viewer window opens immediately; the simulation starts after the startup delay.

---

## Scenario Configuration

### Selecting a Scenario

```bash
python main.py <scenario_name>
```

Replace the name with any key from the `scenarios:` section in `scenarios.yaml`.

### `scenarios.yaml` Structure

```yaml
default_control_params:        # default parameters for all scenarios
  k_attract: 9.45
  k_repel: 0.24
  # ... (see parameter table below)

scenarios:
  scenario_name:
    name: "Display name"
    description: "Description"
    initial_target: [x, y, z]          # initial target position
    waypoints:
      - time: 10.0                      # time to switch target [s]
        position: [x, y, z]
        switch_on_reach: true           # optional: switch early when target is reached
      - time: 20.0
        position: [x, y, z]
    obstacles:
      - type: sphere
        position: [x, y, z]            # or 'R' for a random position
        radius: 0.2                    # or 'R' for a random radius
      - type: box
        min_corner: [x, y, z]
        max_corner: [x, y, z]
    control_params:                    # optional per-scenario parameter overrides
      kappa: 1.0
```

### Random Scenarios

A value of `'R'` in `position` or `radius` fields causes the value to be randomly generated at load time. The field `count: 'R'` with `min_count`/`max_count` generates a random number of obstacles. Randomness is controlled by a seed, which can be set in the YAML or passed programmatically to `load_scenario(name, seed=...)`.

### Available Scenarios

| Key | Description |
|-----|-------------|
| `sphere_passing` | Single sphere blocking the path to the target |
| `multiple_spheres` | Several spheres, sequence of 3 targets |
| `multiple_spheres_new_avoidance` | Same as above, with active constrained pseudoinverse |
| `box_obstacle` | Box obstacle, sequence of 4 targets |
| `simple_target` | No obstacles |
| `random_scenario` | Random number of random spheres, 4 random targets |

### Adding a New Scenario

Just add an entry to `scenarios.yaml` -- no code changes required:

```yaml
scenarios:
  my_scenario:
    name: "My scenario"
    description: "Description"
    initial_target: [0.5, 0.0, 1.0]
    waypoints:
      - time: 8.0
        position: [-0.5, 0.0, 1.0]
        switch_on_reach: true
    obstacles:
      - type: sphere
        position: [0.0, 0.0, 1.0]
        radius: 0.15
    control_params:
      k_tangential: 1.5      # optional override
```

Then run:

```bash
python main.py my_scenario
```

---

## Parameter Optimizer

The `optimize.py` script uses the **Optuna** library for automatic parameter tuning.

### Objective Function

For each parameter set, `N_EPISODES = 100` episodes are run (different seeds), and the cost is:

$$\text{cost} = W_{\text{time}} \cdot \sum \text{reach times} + W_{\text{miss}} \cdot \text{missed targets} + W_{\text{coll}} \cdot \text{collisions}$$

Default weights: $W_{\text{time}} = 1.0$, $W_{\text{miss}} = 100.0$, $W_{\text{coll}} = 100.0$. Time limit per episode: 32 s of simulation time. Each episode: 4 random targets, random number of spheres (5--25). A collision is counted when an obstacle is displaced by more than 5 cm.

Episode seeds are shared across all trials (Common Random Numbers), ensuring comparability of results between trials.

### Running

```bash
python optimize.py              # tests parameter influence (default)
python optimize.py log.txt      # redirects stdout/stderr to a file
```

To run optimization instead of testing, uncomment in `optimize.py`:

```python
optimize_params()    # instead of test_all_params_influence(80)
```

---

## Algorithm Parameters

All parameters are set in `default_control_params` or in the `control_params` of a specific scenario in `scenarios.yaml`. Default values were determined by the Optuna optimizer.

### Potential Field Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `k_attract` | 9.454 | Gain of the attractive field $F_{\mathrm{attr}}$. Higher values speed up convergence to the target but may cause collisions near obstacles. |
| `k_repel` | 0.237 | Gain of the repulsive field $F_{\mathrm{rep}}$. Too low $\rightarrow$ collisions; too high $\rightarrow$ arm gets stuck. |
| `k_tangential` | 0.728 | Gain of the tangential field (stereographic projection). Increasing it reduces travel time; excessive values cause collisions. |
| `k_damping` | 0.839 | Damping of the end-effector velocity before pseudoinverse (scalar multiplier of the $F_{EE}$ vector). |
| `k_single_avoid` | 0.0 | Additional repulsion gain from the globally closest segment-obstacle pair (alternative to `kappa`, disabled by default). |
| `max_velocity` | 2.546 | Joint velocity limit [rad/s] -- applied by clipping after computing $\dot{q}$. |

### Constrained Pseudoinverse Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `lambda` | 0.776 | DLS damping coefficient. Ensures numerical stability near singularities; small $\lambda$ $\rightarrow$ accurate tracking but instability; large $\rightarrow$ stability at the cost of accuracy. |
| `mu` | 0.430 | Weight of the joint limit avoidance term (attracts configuration toward $q_{\mathrm{mid}}$). |
| `delta_t` | 0.197 | Time step $\Delta t$ in the joint limit term. Effective damping: $\sqrt{\lambda^2 + \mu\Delta t^2}$. |
| `nu` | 0.086 | Weight $\nu$ of the integral curve alignment term. Varying it in the range 0--5x does not significantly affect measured metrics. |
| `kappa` | 4.287 | Weight $\kappa$ of the segment-obstacle collision avoidance term. Optimal at the default value; higher $\kappa$ eliminates collisions but significantly increases travel time. |

---

### C++ Layer (`src/`)

**`VPFController`** -- the main control class. Provides:
- `forward_kinematics_impl()` -- joint and end-effector positions in DH convention,
- `compute_jacobian_for_link()` -- numerical Jacobian $3 \times 2n$ for a given link,
- `compute_total_velocity()` -- main function returning joint velocities and the Cartesian end-effector velocity,
- `compute_closest_link_repulsive_velocity_impl()` -- repulsive velocity for the closest segment-obstacle pair.

**`VPFJointAngles`** -- structure storing angles $\theta$ and $\varphi$ along with joint limits. The `flatten()` method returns the vector $[\theta_0,\ldots,\theta_{n-1},\varphi_0,\ldots,\varphi_{n-1}]$.

**`VPFObstacle`** (abstract) -- interface requiring implementation of `closest_points_to_segment()`, `closest_point()`, `repulsive_force()`, `tangential_field()`. Concrete subtypes: `VPFSphereObstacle`, `VPFBoxObstacle`.

**`pseudoinverse_with_constraints()`** -- solves the full penalty function in closed form; takes the field vector $F$, Jacobian $J$, all weights ($\lambda, \mu, \nu, \kappa$), the integral curve gradient, and the repulsive velocity.

### Python Layer

**`ModularArmSimulation`** (`modular_arm.py`) -- builds the MuJoCo model dynamically as XML (ElementTree). Each segment is a pair of bodies: `rotation_link_i` (Z-joint) and `bending_link_i` (Y-joint). Supports adding sphere and box obstacles, and a target as a `mocap body` (no collision). Modes: kinematic, soft (velocity control), stiff (position control).

**`scenario_config.py`** -- loads `scenarios.yaml`, populates the `Scenario` and `ControlParams` classes. Handles random obstacle generation (`'R'` markers in YAML). `WaypointTracker` manages the target sequence (time-based or reach-based switching).

**`main.py`** -- simulation loop:
1. Load scenario via `load_scenario()`.
2. Build model and settle physics (`settle_and_record()`).
3. Each step: read joint angles $\rightarrow$ convert to VPF format $\rightarrow$ `compute_total_velocity()` $\rightarrow$ convert back to MuJoCo $\rightarrow$ set velocities.

**Joint angle convention:** MuJoCo stores angles as $[\theta_0, \varphi_0, \theta_1, \varphi_1, \ldots]$; the VPF Controller expects $[\theta_0,\ldots,\theta_{n-1}, \varphi_0,\ldots,\varphi_{n-1}]$. Conversion happens in `utils.py:get_joint_angles()` and `vpf_to_mujoco_velocities()`.

### Bindings (pybind11)

`vpf_simulation_interfaces.cpp` exports to Python:
- classes: `VPFController`, `VPFJointAngles`, `VPFTarget`, `VPFSphereObstacle`, `VPFBoxObstacle`, `Vec3`, `Vector`, `Matrix`, `Logger`,
- helper functions: `VPFJointAngles_from_numpy()`, `Vector_from_numpy()`, `Matrix_from_numpy()`.

### Adding a New Obstacle Type

1. Subclass `VPFObstacle` in `src/vpf_obstacles.h/.cpp` -- implement `closest_points_to_segment()`, `closest_point()`, `repulsive_force()`, `tangential_field()`.
2. Register the new type in `src/vpf_simulation_interfaces.cpp` (pybind11).
3. Handle the new type in `scenario_config.py:get_obstacles_for_vpf()` and `modular_arm.py:add_*_obstacle()`.
4. Rebuild: `python setup.py build_ext --inplace`.

---

## Theoretical Background

### Forward Kinematics

The robot consists of $n$ segments of equal length $d$. Each joint has 2 degrees of freedom:
- rotation around the Z axis by angle $\theta_i \in [-\pi, \pi]$,
- bending around the Y axis by angle $\varphi_i \in [-\pi/2, \pi/2]$.

The transformation matrix of the $i$-th segment in Denavit-Hartenberg convention:

$$g(\theta_i, \varphi_i) = R_z(\theta_i) \cdot R_y(\varphi_i) \cdot T_d$$

The end-effector position $\mathrm{EE}(q)$ is the composition of $n$ such matrices applied to the origin $(0,0,0)$. The position of the $j$-th joint is obtained analogously by composing the first $j$ matrices.

The Jacobian $J(q) \in \mathbb{R}^{3 \times 2n}$ maps joint velocities $\dot{q} \in \mathbb{R}^{2n}$ to the Cartesian end-effector velocity:

$$\dot{v}_{EE} = J(q)\,\dot{q}$$

Since $2n > 3$ (kinematic redundancy), this equation has infinitely many solutions. The Jacobian is computed numerically using central differences.

### Moore-Penrose Pseudoinverse

For a matrix $J \in \mathbb{R}^{3 \times 2n}$ with full row rank, the pseudoinverse is given by:

$$J^\dagger = J^T (J J^T)^{-1}$$

It satisfies the four Penrose conditions (P1)--(P4). The matrix $I - J^\dagger J$ is the orthogonal projection onto $\ker J$ -- components of $\dot{q}$ lying in $\ker J$ do not affect end-effector motion and can be used to fulfil secondary tasks:

$$\dot{q} = J^\dagger \dot{v}_{EE} + (I - J^\dagger J)\,\dot{q}_0$$

### VPF Potential Fields

The total vector field in the end-effector workspace is a superposition of three components:

$$F_{EE}(v) = F_{\mathrm{attr}}(v) + \sum_{i=1}^{N_{\mathrm{obs}}} \bigl[ F_{\mathrm{rep},i}(v) + F_{\mathrm{tang},i}(v) \bigr]$$

#### Attractive Field

A constant field directed toward the goal $v_{\mathrm{goal}}$:

$$F_{\mathrm{attr}}(v) = k_{\mathrm{attract}} \frac{v_{\mathrm{goal}} - v}{\|v_{\mathrm{goal}} - v\|}$$

#### Repulsive Field

From the $i$-th obstacle with centre $v_{\mathrm{obs},i}$ and radius $r_i$, where $d_{\mathrm{obs},i}(v) = \|v - v_{\mathrm{obs},i}\| - r_i$:

$$F_{\mathrm{rep},i}(v) = k_{\mathrm{repel}} \cdot \frac{1}{d_{\mathrm{obs},i}(v)^2} \cdot \frac{v - v_{\mathrm{obs},i}}{\|v - v_{\mathrm{obs},i}\|}$$

Magnitude decreases with the square of the distance from the obstacle surface.

#### Tangential Field (contribution of this work)

The tangential field guides the end effector along the shortest path around an obstacle. It is constructed via **stereographic projection**: the point $v$ lies on a sphere centred at $v_{\mathrm{obs},i}$ with radius $R = \|v - v_{\mathrm{obs},i}\|$. The south pole of this sphere points toward the goal; the north pole points in the opposite direction.

The radial planar field $U(x,y) = -(x,y)^T/\|(x,y)\|$ is mapped onto the sphere through the Jacobian of the stereographic projection $J_{\mathcal{S}_R}$:

$$\tilde{U}_R(w) = J_{\mathcal{S}_R}\!\left(\mathcal{S}_R^{-1}(w)\right) \cdot U\!\left(\mathcal{S}_R^{-1}(w)\right)$$

$$F_{\mathrm{tang},i}(v) = k_{\mathrm{tangential}} \cdot \tilde{U}_R(v)$$

The field "flows out" of the north pole and "flows into" the south pole (closest to the goal), tracing the geodesic path on the sphere. For non-spherical obstacles (e.g. boxes) a homeomorphism maps the obstacle to a sphere, and the tangential field is pulled back via the Jacobian of the inverse homeomorphism.

The tangential field eliminates the oscillation problem that commonly arises in classical APF when a large flat obstacle stands directly between the arm and the goal.

### Damped Pseudoinverse with Constraints

Instead of the plain pseudoinverse, $\dot{q}$ is found by minimising an extended penalty function:

$$f(\dot{q}) = \|J\dot{q} - \dot{v}_{EE}\|^2 + \lambda^2\|\dot{q}\|^2 + \mu\|q + \Delta t\,\dot{q} - q_{\mathrm{mid}}\|^2 + \nu\|(I - P_c)\dot{q}\|^2 + \kappa\|\dot{q} - \dot{q}_{\mathrm{rep}}\|^2$$

Each term serves a specific purpose:

| Term | Purpose |
|------|---------|
| $\|J\dot{q} - \dot{v}_{EE}\|^2$ | track the desired end-effector velocity |
| $\lambda^2\|\dot{q}\|^2$ | damp joint velocities (stabilise near singularities) |
| $\mu\|q + \Delta t\,\dot{q} - q_{\mathrm{mid}}\|^2$ | attract configuration toward the centre of joint ranges |
| $\nu\|(I - P_c)\dot{q}\|^2$ | align arm segments with the integral curves of $F_{EE}$ |
| $\kappa\|\dot{q} - \dot{q}_{\mathrm{rep}}\|^2$ | avoid collisions between arm segments and obstacles |

The solution has a closed form:

$$\dot{q} = \tilde{A}^{-1}\!\left(J^T \dot{v}_{EE} + \mu\Delta t\,(q_{\mathrm{mid}} - q) + \kappa\,\dot{q}_{\mathrm{rep}}\right)$$

$$\tilde{A} = J^T J + \bigl(\lambda^2 + \mu\Delta t^2 + \nu + \kappa\bigr)I - \nu P_c$$

#### Integral Curve Alignment

The cost function $c(q) \in [0,1]$ measures how misaligned the arm segments are with the field $F_{EE}$ at their midpoints:

$$c(q) = \frac{n - \sum_{i=1}^{n} \langle \mathcal{E}^n_i(q),\, F^n_{\mathcal{E}^m_i(q)} \rangle}{2n}$$

where $\mathcal{E}^n_i$ is the unit direction of the $i$-th segment and $F^n$ is the normalised field. $c = 0$ means full alignment; $c = 1$ means opposite orientation. The gradient $\nabla_q c$ is computed numerically via central differences. The matrix $P_c = gg^T/\|g\|^2$ is the orthogonal projection onto the gradient direction $g = \nabla_q c$.

#### Segment Collision Avoidance

For each (segment $i$, obstacle $j$) pair the closest point $c^{\ast}(q)$ on the segment is found. The repulsive velocity $\dot{q}_{\mathrm{rep}}$ is computed via the pseudoinverse of the Jacobian truncated at that point:

$$\dot{q}_{\mathrm{rep}}(q) = J^\dagger_{c^{\ast}}(q) \cdot F^{\ast}_{\mathrm{rep}}(q)$$

This ensures that not only the end effector but all arm segments avoid obstacles.
