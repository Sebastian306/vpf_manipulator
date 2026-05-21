"""
Scenario configuration for VPF Robot Arm Simulation
Defines obstacles, targets, arm parameters, and control parameters

Scenarios are loaded from scenarios.yaml file
Use load_scenario(name) to switch between scenarios
"""

import random
import numpy as np
import yaml
import os
from vpf_simulation import Vec3, VPFSphereObstacle

class ArmConfig:
    """Configuration for the robot arm"""
    N_SEGMENTS = 4
    SEGMENT_LENGTH = 0.4
    SEGMENT_RADIUS = 0.04
    STARTING_POINT = Vec3(0, 0, 0.6)
    STIFF = False
    KINEMATIC = False

    # Joint limits (min, max) in radians for each segment
    # If None, no limits are applied
    # Format: [(theta_min, theta_max), ...] for theta angles
    #         [(phi_min, phi_max), ...] for phi angles
    THETA_LIMITS = [
        (-3.14, 3.14),
        (-3.14, 3.14),
        (-3.14, 3.14),
        (-3.14, 3.14),
    ]
    PHI_LIMITS = [
        (-0.6, 0.6),
        (-0.6, 0.6),
        (-0.6, 0.6),
        (-0.6, 0.6),
    ]

class ControlParams:
    """VPF controller parameters - loaded from scenarios.yaml"""
    K_ATTRACT = None
    K_REPEL = None
    K_DAMPING = None
    K_TANGENTIAL = None
    K_LIMIT = None
    K_CURVE = None
    K_SINGLE_AVOID = None
    MAX_VELOCITY = None
    LAMBDA = None
    MU = None
    DELTA_T = None
    NU = None
    KAPPA = None

class Scenario:
    """Define obstacles, targets, and waypoints for the scenario

    These values are populated by load_scenario() from scenarios.yaml
    """
    # Current scenario name
    NAME = "sphere_passing"
    DESCRIPTION = ""

    # Obstacles: list of dictionaries with type-specific parameters
    # Sphere: {'type': 'sphere', 'position': (x, y, z), 'radius': r}
    # Box: {'type': 'box', 'min_corner': (x, y, z), 'max_corner': (x, y, z)}
    OBSTACLES = []

    # Initial target position (required)
    INITIAL_TARGET = (0.0, 0.0, 1.0)

    # Waypoints with timing: [(time, position), ...] (optional)
    WAYPOINTS = []

    # Visualization colors
    OBSTACLE_COLOR = (0.8, 0.1, 0.1, 0.7)
    TARGET_COLOR = (0.1, 0.9, 0.1, 0.8)

    # Random obstacle parameters (if used in scenario)
    RANDOM_RADIUS_RANGE = (0.1, 0.3) # for random spheres
    RANDOM_POSITION_RANGE = (
        [(-1, -RANDOM_RADIUS_RANGE[1]), (RANDOM_RADIUS_RANGE[0], 1)],   # x ranges (union of intervals)
        [(-1, -RANDOM_RADIUS_RANGE[1]), (RANDOM_RADIUS_RANGE[0], 1)],   # y ranges
        [(0.5, 1.5)]              # z ranges
    )
    RANDOM_OBSTACLES_MIN_COUNT = 5
    RANDOM_OBSTACLES_MAX_COUNT = 20
    TARGET_MIN_DISTANCE = 0.2 # min distance from random obstacles to target
    MAX_RANDOM_OBSTACLE_ATTEMPTS = 100 # max attempts to place random obstacle without collision
    ALL_TARGET_SPHERES = []

# =============================================================================
# Debug Settings
# =============================================================================

class DebugConfig:
    """Debug and visualization settings"""
    ENABLED = True
    PRINT_INTERVAL = 200  # steps
    CAMERA_DISTANCE = 4
    CAMERA_AZIMUTH = 45
    CAMERA_ELEVATION = -30
    CAMERA_LOOKAT = (0, 0, 0.8)
    SHOW_EE_TRAIL = False
    TRAIL_MAX_LENGTH = 1000  # max trail points
    TRAIL_SAMPLE_INTERVAL = 100  # add point every N steps
    TRAIL_WIDTH = 4.0        # line width in pixels
    TRAIL_COLOR = (1.0, 0.7, 0.0, 0.3)


# =============================================================================
# Scenario Loading
# =============================================================================

def _load_yaml_config():
    """Load scenarios configuration from YAML file"""
    config_path = os.path.join(os.path.dirname(__file__), 'scenarios.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def _sample_from_intervals(intervals):
    """Sample uniformly from a union of intervals, weighted by length."""
    lengths = [b - a for a, b in intervals]
    total = sum(lengths)
    r = random.uniform(0, total)
    cumulative = 0
    for (a, b), length in zip(intervals, lengths):
        cumulative += length
        if r <= cumulative:
            return random.uniform(a, b)
    return random.uniform(*intervals[-1])

def parse_position(pos):
    return [
        pos[i] if pos[i] != 'R' else _sample_from_intervals(Scenario.RANDOM_POSITION_RANGE[i])
        for i in range(3)
    ]

def load_scenario(scenario_name, seed=None):
    """Load a scenario by name from scenarios.yaml

    Args:
        scenario_name: Name of the scenario to load (must match key in scenarios.yaml)
        seed: Optional external random seed. Overrides the seed in scenarios.yaml.

    Raises:
        KeyError: If scenario name not found
        ValueError: If scenario is missing required fields
    """
    config = _load_yaml_config()

    # Check if scenario exists
    if scenario_name not in config['scenarios']:
        available = ', '.join(config['scenarios'].keys())
        raise KeyError(f"Scenario '{scenario_name}' not found. Available scenarios: {available}")

    scenario_data = config['scenarios'][scenario_name]

    # Validate required fields
    if 'initial_target' not in scenario_data:
        raise ValueError(f"Scenario '{scenario_name}' is missing required field 'initial_target'")

    # Seed random generator: external seed takes priority over YAML seed
    effective_seed = seed if seed is not None else scenario_data.get('seed', None)
    effective_seed = effective_seed if effective_seed is not None else random.randint(0, 10000000)
    random.seed(effective_seed)

    # Update Scenario class
    Scenario.NAME = scenario_name
    Scenario.DESCRIPTION = scenario_data.get('description', '')
    Scenario.INITIAL_TARGET = tuple(parse_position(scenario_data['initial_target']))
    Scenario.ALL_TARGET_SPHERES = [{'position': Scenario.INITIAL_TARGET, 'radius': Scenario.TARGET_MIN_DISTANCE, 'type': 'sphere'}]

    # Load waypoints (optional)
    Scenario.WAYPOINTS = []
    if 'waypoints' in scenario_data:
        for wp in scenario_data['waypoints']:
            Scenario.WAYPOINTS.append((wp['time'], tuple(parse_position(wp['position'])), wp.get('switch_on_reach', False)))
            Scenario.ALL_TARGET_SPHERES.append({'position': Scenario.WAYPOINTS[-1][1], 'radius': Scenario.TARGET_MIN_DISTANCE, 'type': 'sphere'})

    # Load obstacles (optional)
    Scenario.OBSTACLES = []
    if 'obstacles' in scenario_data:
        Scenario.OBSTACLES = scenario_data['obstacles']
        set_up_random_obstacles()

    # Update ControlParams from defaults + overrides
    default_params = config.get('default_control_params', {})
    scenario_params = scenario_data.get('control_params', {})

    # Merge: defaults first, then scenario overrides
    params = {**default_params, **scenario_params}
    ControlParams.PARAMS = params

    # Auto-set all params as uppercase attributes (k_attract -> K_ATTRACT)
    for key, value in params.items():
        setattr(ControlParams, key.upper(), value)

    # print(f"Loaded scenario: '{Scenario.NAME}' - {Scenario.DESCRIPTION}")
    return effective_seed


def list_scenarios():
    """List all available scenarios"""
    config = _load_yaml_config()
    print("Available scenarios:")
    for name, data in config['scenarios'].items():
        desc = data.get('description', 'No description')
        print(f"  - {name}: {desc}")


def get_obstacles_for_mujoco():
    """Get obstacles in format suitable for MuJoCo simulation

    Returns list of tuples: [('sphere', position, radius), ('box', min_corner, max_corner), ...]
    """
    mujoco_obstacles = []
    for obs in Scenario.OBSTACLES:
        if obs['type'] == 'sphere':
            mujoco_obstacles.append(('sphere', obs['position'], obs['radius']))
        elif obs['type'] == 'box':
            mujoco_obstacles.append(('box', obs['min_corner'], obs['max_corner']))
    return mujoco_obstacles


def _arm_exclusion_spheres():
    """Approximate the arm's initial straight-up configuration as a chain of spheres.
    radius=SEGMENT_RADIUS so check_sphere_collision rejects any obstacle whose
    surface would reach the arm surface (distance < obs_radius + SEGMENT_RADIUS)."""
    spheres = []
    z = 0.5 + 0.1  # MuJoCo base z=0.5, first link offset=0.1
    for _ in range(ArmConfig.N_SEGMENTS):
        for dz in np.linspace(0, ArmConfig.SEGMENT_LENGTH, 6):
            spheres.append({'type': 'sphere',
                            'position': [0.0, 0.0, z + dz],
                            'radius': ArmConfig.SEGMENT_RADIUS})
        z += ArmConfig.SEGMENT_LENGTH
    return spheres


def set_up_random_obstacles():
    arm_exclusion = _arm_exclusion_spheres()
    random_obstacles = []
    obstacles = []
    for obs in Scenario.OBSTACLES:
        if ('radius' in obs and obs['radius'] == 'R') or ('position' in obs and 'R' in obs['position']):
            random_obstacles.append(obs)
        else:
            obstacles.append(obs)
    for obs in random_obstacles:
        count = 1 if 'count' not in obs else obs['count']
        if count == 'R':
            max_count = RANDOM_OBSTACLES_MAX_COUNT if 'max_count' not in obs else obs['max_count']
            min_count = RANDOM_OBSTACLES_MIN_COUNT if 'min_count' not in obs else obs['min_count']
            count = random.randint(min_count, max_count)
        for _ in range(count):
            for _ in range(Scenario.MAX_RANDOM_OBSTACLE_ATTEMPTS):
                if obs['type'] == 'sphere':
                    pos = parse_position(obs['position'])
                    radius = random.uniform(*Scenario.RANDOM_RADIUS_RANGE)
                    new_obs = {'type': 'sphere', 'position': pos, 'radius': radius}
                    exclusion = obstacles + Scenario.ALL_TARGET_SPHERES + arm_exclusion
                    if not check_sphere_collision(new_obs, exclusion):
                        obstacles.append(new_obs)
                        break

    Scenario.OBSTACLES = obstacles

def get_obstacles_for_vpf():
    """Get obstacles in format suitable for VPF controller

    Returns list of VPFObstacle objects (VPFSphereObstacle or VPFBoxObstacle)
    """
    from vpf_simulation import VPFSphereObstacle, VPFBoxObstacle

    vpf_obstacles = []
    for obs in Scenario.OBSTACLES:
        if obs['type'] == 'sphere':
            pos = obs['position']
            vpf_obstacles.append(VPFSphereObstacle(pos[0], pos[1], pos[2], obs['radius']))
        elif obs['type'] == 'box':
            min_c = obs['min_corner']
            max_c = obs['max_corner']
            vpf_obstacles.append(VPFBoxObstacle(
                min_c[0], min_c[1], min_c[2],
                max_c[0], max_c[1], max_c[2]
            ))

    return vpf_obstacles

def check_sphere_collision(sphere, obstacles):
    """Check if a sphere collides with any obstacles"""
    for obs in obstacles:
        if obs['type'] == 'sphere':
            dist = np.linalg.norm(np.array([sphere['position'][0], sphere['position'][1], sphere['position'][2]]) - np.array([obs['position'][0], obs['position'][1], obs['position'][2]]))
            if dist < sphere['radius'] + obs['radius']:
                return True
    return False

class WaypointTracker:
    """Tracks sequential waypoint progress for 'N' (next-on-reach) waypoints."""
    _current_index = -1
    REACH_THRESHOLD = 0.15

    @classmethod
    def reset(cls):
        cls._current_index = -1

    @classmethod
    def get_current_target(cls, time, ee_position):
        """Get the current target position based on elapsed time and/or reach condition.

        Each waypoint has (time, position, switch_on_reach).
        - time: deadline after which the waypoint activates regardless.
        - switch_on_reach: if True, also activates early when ee reaches the current target.
        """
        current_target = Scenario.INITIAL_TARGET

        for idx, (waypoint_time, position, switch_on_reach) in enumerate(Scenario.WAYPOINTS):
            if idx <= cls._current_index:
                current_target = position
                continue

            # Check time-based activation
            activated = time > waypoint_time

            # Check reach-based early activation
            if not activated and switch_on_reach and ee_position is not None:
                dist = np.linalg.norm(np.array(ee_position) - np.array(current_target))
                activated = dist < cls.REACH_THRESHOLD

            if activated:
                cls._current_index = idx
                current_target = position
            else:
                break

        return current_target


def get_current_target(time, ee_position=None):
    """Get the current target position based on elapsed time and/or reach condition."""
    return WaypointTracker.get_current_target(time, ee_position)
