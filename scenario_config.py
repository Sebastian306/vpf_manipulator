"""
Scenario configuration for VPF Robot Arm Simulation
Defines obstacles, targets, arm parameters, and control parameters

Scenarios are loaded from scenarios.yaml file
Use load_scenario(name) to switch between scenarios
"""

import yaml
import os
from vpf_simulation import Vec3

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


def load_scenario(scenario_name):
    """Load a scenario by name from scenarios.yaml

    Args:
        scenario_name: Name of the scenario to load (must match key in scenarios.yaml)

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

    # Update Scenario class
    Scenario.NAME = scenario_name
    Scenario.DESCRIPTION = scenario_data.get('description', '')
    Scenario.INITIAL_TARGET = tuple(scenario_data['initial_target'])

    # Load waypoints (optional)
    Scenario.WAYPOINTS = []
    if 'waypoints' in scenario_data:
        for wp in scenario_data['waypoints']:
            Scenario.WAYPOINTS.append((wp['time'], tuple(wp['position'])))

    # Load obstacles (optional)
    Scenario.OBSTACLES = []
    if 'obstacles' in scenario_data:
        for obs in scenario_data['obstacles']:
            if obs['type'] == 'sphere':
                Scenario.OBSTACLES.append({
                    'type': 'sphere',
                    'position': tuple(obs['position']),
                    'radius': obs['radius']
                })
            elif obs['type'] == 'box':
                Scenario.OBSTACLES.append({
                    'type': 'box',
                    'min_corner': tuple(obs['min_corner']),
                    'max_corner': tuple(obs['max_corner'])
                })

    # Update ControlParams from defaults + overrides
    default_params = config.get('default_control_params', {})
    scenario_params = scenario_data.get('control_params', {})

    # Merge: defaults first, then scenario overrides
    params = {**default_params, **scenario_params}
    ControlParams.PARAMS = params

    # Auto-set all params as uppercase attributes (k_attract -> K_ATTRACT)
    for key, value in params.items():
        setattr(ControlParams, key.upper(), value)

    print(f"Loaded scenario: '{Scenario.NAME}' - {Scenario.DESCRIPTION}")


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


def get_current_target(time):
    """Get the current target position based on elapsed time"""
    current_target = Scenario.INITIAL_TARGET

    for waypoint_time, position in Scenario.WAYPOINTS:
        if time > waypoint_time:
            current_target = position
        else:
            break

    return current_target

# Load default scenario on module import
load_scenario('multiple_spheres_new_avoidance')
print('ControlParams parameters:', ControlParams.PARAMS)
