"""
Optuna-based parameter optimization for VPF Robot Arm controller.
Runs headless MuJoCo simulations and minimizes a cost based on:
  - time to reach each target/waypoint
  - number of obstacle collisions
"""

import sys

# Redirect all output before any imports (which may print during load)
if len(sys.argv) > 1:
    _log_file = open(sys.argv[1], 'w')
    sys.stdout = _log_file
    sys.stderr = _log_file

import random
import numpy as np
import optuna
from tqdm import tqdm, trange

from vpf_simulation import Vec3
from scenario_config import (
    ArmConfig, ControlParams, Scenario, WaypointTracker,
    load_scenario, get_current_target
)
from utils import get_joint_angles, vpf_to_mujoco_velocities, create_simulation, settle_and_record, create_vpf_controller, count_displaced_obstacles

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCENARIO_NAME = "random_scenario"
N_TRIALS = 40
N_EPISODES = 100
MAX_SIM_TIME = 32.0
REACH_THRESHOLD = 0.15
COLLISION_DIST = 0.05

W_TIME = 1.0
W_COLLISION = 100.0
W_NOT_REACHED = 100.0


STANDARD_PARAMS = {
    'k_attract': 9.453522,
    'k_repel': 0.236928,
    'k_damping': 0.838664,
    'k_tangential': 0.728328,
    'max_velocity': 2.545653,
    'lambda': 0.776425,
    'mu': 0.429504,
    'delta_t': 0.196518,
    'nu': 0.085803,
    'kappa': 4.287137,
    'k_single_avoid': 0.0,
}

# Episode seeds shared across all trials (Common Random Numbers).
# Generated once in optimize_params() so every trial sees the same scenarios.
_episode_seeds: list[int] = []


# ---------------------------------------------------------------------------
# Single episode
# ---------------------------------------------------------------------------
def run_episode(params, seed=None):
    load_scenario(SCENARIO_NAME, seed=seed)

    for key, value in params.items():
        setattr(ControlParams, key.upper(), value)
    ControlParams.PARAMS.update(params)

    sim = create_simulation()
    initial_obstacle_positions = settle_and_record(sim)
    ctrl = create_vpf_controller()
    WaypointTracker.reset()

    all_targets = [Scenario.INITIAL_TARGET] + [pos for _, pos, _ in Scenario.WAYPOINTS]
    targets_reached = [False] * len(all_targets)
    reach_times = [MAX_SIM_TIME] * len(all_targets)

    max_steps = int(MAX_SIM_TIME / sim.model.opt.timestep)
    for _ in range(max_steps):
        t = sim.data.time
        ee_pos = sim.get_end_effector_position()

        current_target = get_current_target(t, ee_pos)
        ctrl.set_target_position(current_target[0], current_target[1], current_target[2])

        for i, tgt in enumerate(all_targets):
            if not targets_reached[i] and np.linalg.norm(ee_pos - np.array(tgt)) < REACH_THRESHOLD:
                targets_reached[i] = True
                reach_times[i] = t

        angles = get_joint_angles(sim)
        ee_vel = sim.get_end_effector_velocity()
        joint_vel, _ = ctrl.compute_total_velocity(angles, Vec3(ee_vel[0], ee_vel[1], ee_vel[2]))
        mujoco_vel = np.clip(vpf_to_mujoco_velocities(joint_vel, ArmConfig.N_SEGMENTS),
                             -ControlParams.MAX_VELOCITY, ControlParams.MAX_VELOCITY)
        sim.set_joint_velocities(mujoco_vel)
        sim.step()

        if all(targets_reached):
            break

    total_time = sum(reach_times)
    not_reached = sum(1 for r in targets_reached if not r)
    collisions = count_displaced_obstacles(sim, initial_obstacle_positions, threshold=COLLISION_DIST)
    cost = W_TIME * total_time + W_NOT_REACHED * not_reached + W_COLLISION * collisions
    return cost, collisions, not_reached, total_time


# ---------------------------------------------------------------------------
# Optuna optimization
# ---------------------------------------------------------------------------
def objective(trial):
    params = {
        'k_attract':      trial.suggest_float('k_attract', 0.5, 10.0),
        'k_repel':        trial.suggest_float('k_repel', 0.01, 1.0),
        'k_damping':      trial.suggest_float('k_damping', 0.05, 2.0),
        'k_tangential':   trial.suggest_float('k_tangential', 0.05, 5.0),
        'k_single_avoid': 0.0,
        'max_velocity':   trial.suggest_float('max_velocity', 1.0, 4.0),
        'lambda':         trial.suggest_float('lambda', 0.001, 1.0),
        'mu':             trial.suggest_float('mu', 0.01, 2.0),
        'delta_t':        trial.suggest_float('delta_t', 0.01, 0.5),
        'nu':             trial.suggest_float('nu', 0.01, 2.0),
        'kappa':          trial.suggest_float('kappa', 0.05, 10.0),
    }

    costs, collisions = [], []
    for seed in _episode_seeds:
        cost, c, _, _ = run_episode(params, seed=seed)
        costs.append(cost)
        collisions.append(c)

    avg_cost = np.mean(costs)
    avg_collisions = np.mean(collisions)
    trial.set_user_attr('avg_collisions', avg_collisions)
    print(f"  Trial {trial.number}: cost={avg_cost:.2f}, avg_collisions={avg_collisions:.1f}")
    return avg_cost


def optimize_params():
    global _episode_seeds
    _episode_seeds = [random.randint(0, 2**31) for _ in range(N_EPISODES)]
    print(f"Generated {N_EPISODES} fixed episode seeds.")

    study = optuna.create_study(direction="minimize", study_name="vpf_params")
    study.enqueue_trial({
        'k_attract': 4.0205, 'k_repel': 0.4277, 'k_damping': 0.7357,
        'k_tangential': 1.9021, 'max_velocity': 3.9634, 'lambda': 0.1388,
        'mu': 0.0451, 'delta_t': 0.1412, 'nu': 0.1909, 'kappa': 0.3621,
    })
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

    print("\n=== Best parameters ===")
    for key, value in study.best_params.items():
        print(f"  {key}: {value:.6f}")
    print(f"Best cost: {study.best_value:.4f}")
    print("\n# Copy to scenarios.yaml control_params:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value:.4f}")


# ---------------------------------------------------------------------------
# Parameter testing
# ---------------------------------------------------------------------------
def test_params(params, seeds):
    results = {'cost': [], 'collisions': [], 'not_reached': [], 'time': []}
    for seed in tqdm(seeds, leave=False):
        cost, collisions, not_reached, t = run_episode(params, seed=seed)
        results['cost'].append(cost)
        results['collisions'].append(collisions)
        results['not_reached'].append(not_reached)
        results['time'].append(t)

    print(f"Params: {params}")
    for name, key in [('cost', 'cost'), ('collisions', 'collisions'),
                      ('unreached waypoints', 'not_reached'), ('time to reach', 'time')]:
        vals = results[key]
        print(f"  {name:22s} mean={np.mean(vals):.2f}  median={np.median(vals):.2f}")


def test_param_influence(param_names, mult, seeds):
    print(f"Testing influence of {param_names} over {len(seeds)} episodes:")
    for value in mult:
        params = {**STANDARD_PARAMS}
        for param_name in param_names:
            params[param_name] = STANDARD_PARAMS[param_name] * value
        print(f"  {param_names} = {params[param_names[0]]:.4f} (mult={value})")
        test_params(params, seeds)


def test_all_params_influence(n_episodes=100):
    seeds = [random.randint(0, 2**31) for _ in range(n_episodes)]
    mult = [0, 0.1, 0.5, 1.0, 2.0, 5.0]
    # test_param_influence(['kappa'], mult, seeds)
    # test_param_influence(['k_attract'], mult, seeds)
    # test_param_influence(['k_tangential'], mult, seeds)
    # test_param_influence(['k_repel'], mult, seeds)
    test_param_influence(['k_attract','k_tangential'], mult, seeds)
    test_param_influence(['nu'], mult, seeds)
    test_param_influence(['mu', 'delta_t'], mult, seeds)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # optimize_params()
    test_all_params_influence(80)
