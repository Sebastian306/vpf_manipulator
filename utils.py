"""
Shared utilities for VPF simulation setup and joint angle conversion.
"""

import time
import numpy as np
import mujoco

from modular_arm import ModularArmSimulation
from vpf_simulation import (
    VPFController, VPFTarget,
    VPFJointAngles_from_numpy, Vec3,
)
from scenario_config import (
    ArmConfig, ControlParams, Scenario,
    get_obstacles_for_mujoco, get_obstacles_for_vpf,
)


def get_joint_angles(sim):
    angles = sim.get_joint_angles()
    theta = np.array([angles[2 * i] for i in range(sim.n_segments)])
    phi = np.array([angles[2 * i + 1] for i in range(sim.n_segments)])
    joint_angles = VPFJointAngles_from_numpy(theta, phi)
    if hasattr(ArmConfig, 'THETA_LIMITS') and ArmConfig.THETA_LIMITS is not None:
        joint_angles.thetaLimits = ArmConfig.THETA_LIMITS
    if hasattr(ArmConfig, 'PHI_LIMITS') and ArmConfig.PHI_LIMITS is not None:
        joint_angles.phiLimits = ArmConfig.PHI_LIMITS
    return joint_angles


def vpf_to_mujoco_velocities(vpf_velocities, n_segments):
    vpf_np = np.array([vpf_velocities[i] for i in range(vpf_velocities.size())])
    theta_vel = vpf_np[:n_segments]
    phi_vel = vpf_np[n_segments:]
    mujoco_vel = np.zeros(2 * n_segments)
    for i in range(n_segments):
        mujoco_vel[2 * i] = theta_vel[i]
        mujoco_vel[2 * i + 1] = phi_vel[i]
    return mujoco_vel

def count_displaced_obstacles(sim, initial_positions, threshold=0.01):
    """Count obstacles that moved from their initial position (i.e. were hit by the arm)."""
    count = 0
    for i, init_pos in enumerate(initial_positions):
        body_name = f'obstacle_{i}'
        current_pos = sim.data.body(body_name).xpos.copy()
        displacement = np.linalg.norm(current_pos - np.array(init_pos))
        if displacement > threshold:
            count += 1
    return count

SETTLE_STEPS = 50  # set to 0 to skip settling (for debugging)

def create_simulation():
    sim = ModularArmSimulation(
        n_segments=ArmConfig.N_SEGMENTS,
        segment_length=ArmConfig.SEGMENT_LENGTH,
        segment_radius=ArmConfig.SEGMENT_RADIUS,
        stiff=ArmConfig.STIFF,
        kinematic=ArmConfig.KINEMATIC,
    )
    sim.model.opt.gravity[:] = [0, 0, 0]

    for obstacle in get_obstacles_for_mujoco():
        if obstacle[0] == 'sphere':
            _, position, radius = obstacle
            sim.add_obstacle(position=position, radius=radius, rgba=Scenario.OBSTACLE_COLOR)
        elif obstacle[0] == 'box':
            _, min_corner, max_corner = obstacle
            sim.add_box_obstacle(min_corner=min_corner, max_corner=max_corner, rgba=Scenario.OBSTACLE_COLOR)
    sim.add_target(position=Scenario.INITIAL_TARGET, radius=0.12, rgba=Scenario.TARGET_COLOR)

    return sim


def settle_and_record(sim):
    """Run physics settle steps then record and return initial obstacle positions."""
    for _ in range(SETTLE_STEPS):
        sim.step()

    initial_obstacle_positions = []
    for i in range(len(sim.obstacles)):
        pos = sim.data.body(f'obstacle_{i}').xpos.copy()
        initial_obstacle_positions.append(pos)

    return initial_obstacle_positions


def startup_pause(viewer, seconds):
    """Keep the MuJoCo window alive for `seconds` before simulation starts."""
    if seconds <= 0:
        return
    print(f"Simulation starts in {seconds:.0f}s — set up your camera now.")
    deadline = time.perf_counter() + seconds
    while viewer.is_running() and time.perf_counter() < deadline:
        viewer.sync()
        time.sleep(0.05)
    print("Starting simulation.")


class SimulationRecorder:
    def __init__(self, path, model, fps=60, width=1280, height=720):
        import imageio
        model.vis.global_.offwidth = width
        model.vis.global_.offheight = height
        self._renderer = mujoco.Renderer(model, height, width)
        self._writer = imageio.get_writer(path, fps=fps)
        self._frame_interval = 1.0 / fps
        self._next_frame_time = 0.0

    def capture(self, data, cam):
        if data.time < self._next_frame_time:
            return
        self._next_frame_time = data.time + self._frame_interval
        viewer_cam = mujoco.MjvCamera()
        viewer_cam.type = cam.type
        viewer_cam.fixedcamid = cam.fixedcamid
        viewer_cam.trackbodyid = cam.trackbodyid
        viewer_cam.lookat[:] = cam.lookat
        viewer_cam.distance = cam.distance
        viewer_cam.azimuth = cam.azimuth
        viewer_cam.elevation = cam.elevation
        self._renderer.update_scene(data, camera=viewer_cam)
        self._writer.append_data(self._renderer.render())

    def close(self):
        self._writer.close()
        self._renderer.close()


def create_vpf_controller():
    vpf_obstacles = get_obstacles_for_vpf()
    vpf_target = VPFTarget(
        Scenario.INITIAL_TARGET[0],
        Scenario.INITIAL_TARGET[1],
        Scenario.INITIAL_TARGET[2],
    )

    ctrl = VPFController(
        ArmConfig.N_SEGMENTS,
        ArmConfig.SEGMENT_LENGTH,
        ArmConfig.STARTING_POINT,
        vpf_target,
        vpf_obstacles,
        ArmConfig.STIFF,
    )
    ctrl.set_k_attract(ControlParams.K_ATTRACT)
    ctrl.set_k_repel(ControlParams.K_REPEL)
    ctrl.set_k_tangential(ControlParams.K_TANGENTIAL)
    ctrl.set_k_damping(ControlParams.K_DAMPING)
    ctrl.set_k_single_avoid(ControlParams.K_SINGLE_AVOID)
    ctrl.set_lambda(ControlParams.LAMBDA)
    ctrl.set_mu(ControlParams.MU)
    ctrl.set_delta_t(ControlParams.DELTA_T)
    ctrl.set_nu(ControlParams.NU)
    ctrl.set_kappa(ControlParams.KAPPA)

    return ctrl
