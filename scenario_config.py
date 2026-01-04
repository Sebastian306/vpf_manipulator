"""
Scenario configuration for VPF Robot Arm Simulation
Defines obstacles, targets, arm parameters, and control parameters
"""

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
    """VPF controller parameters"""
    K_ATTRACT = 2.0
    K_REPEL = 0.015
    K_DAMPING = 0.5
    K_TANGENTIAL = 0.2
    K_LIMIT = 1  # Joint limit avoidance gain
    MAX_VELOCITY = 2.0  # rad/s

class Scenario:
    """Define obstacles, targets, and waypoints for the scenario"""

    # Obstacles: list of dictionaries with type-specific parameters
    # Sphere: {'type': 'sphere', 'position': (x, y, z), 'radius': r}
    # Box: {'type': 'box', 'min_corner': (x, y, z), 'max_corner': (x, y, z)}
    
    # =============================================================================
    # OBSTACLES = [
    #     {'type': 'sphere', 'position': (0.5, 0.3, 1.0), 'radius': 0.15},
    #     {'type': 'sphere', 'position': (-0.3, 0.5, 1.2), 'radius': 0.12},
    #     {'type': 'sphere', 'position': (0.2, -0.4, 1.5), 'radius': 0.1},
    # ]

    
    # # Initial target position
    # INITIAL_TARGET = (0.7, 0.0, 1.8)
    # # Waypoints with timing: [(time, position), ...]
    # WAYPOINTS = [
    #     (5.0, (0.0, -0.6, 1.2)),
    #     (10.0, (-0.5, 0.8, 2.0)),
    #     (20.0, (0.4, 0.6, 0.2))
    # ]

    # =============================================================================


    # OBSTACLES = [
    #     {'type': 'box', 'min_corner': (-0.4, -0.6, 0), 'max_corner': (-0.2, 0.6, 1.0)},
    # ]


    # # Initial target position
    # INITIAL_TARGET = (0.7, 0.0, 0.2)
    # # INITIAL_TARGET = (-1, 0.0, 1)

    # # Waypoints with timing: [(time, position), ...]
    # WAYPOINTS = [
    #     # (10.0, (-0.7, 0.0, 0.6)),
    #     # (20.0, (0.5, 0.5, 0.5)),
    # ]

    

    # # # Initial target position
    # # INITIAL_TARGET = (0.7, 0.0, 0.2)
    # # # Waypoints with timing: [(time, position), ...]
    # # WAYPOINTS = [
    # #     (5.0, (-0.7, 0.0, 0.2)),
    # #     (10.0, (-0.5, 0.8, 2.0)),
    # #     (20.0, (0.4, 0.6, 0.2))
    # # ]

    # =============================================================================

    OBSTACLES = [
        {'type': 'sphere', 'position': (0.4, 0.0, 0.8), 'radius': 0.2},
    ]

    # Initial target position
    INITIAL_TARGET = (0.15, 0.00, 0.8)
    # Waypoints with timing: [(time, position), ...]   
    WAYPOINTS = [
        (10.0, (0.65, 0.00, 0.8)),
    ]
    # =============================================================================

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
    CAMERA_DISTANCE = 3.5
    CAMERA_AZIMUTH = 45
    CAMERA_ELEVATION = -20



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
