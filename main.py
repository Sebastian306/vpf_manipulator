"""
VPF Robot Arm Simulation - Main Entry Point
Coordinates the simulation using modular components
"""

import numpy as np
import mujoco
import mujoco.viewer
import time

from modular_arm import ModularArmSimulation
from vpf_simulation import (
    VPFController, VPFTarget, Logger,
    VPFJointAngles_from_numpy, Vec3, Vector_from_numpy
)
from debug_visualizer import DebugVisualizer
from scenario_config import (
    ArmConfig, ControlParams, Scenario, DebugConfig,
    get_obstacles_for_mujoco, get_obstacles_for_vpf, get_current_target
)


def get_joint_angles(sim):
    """Get current joint angles as VPFJointAngles"""
    angles = sim.get_joint_angles()
    theta = np.array([angles[2*i] for i in range(sim.n_segments)])
    phi = np.array([angles[2*i + 1] for i in range(sim.n_segments)])
    joint_angles = VPFJointAngles_from_numpy(theta, phi)

    # Set joint limits from configuration (if defined)
    if hasattr(ArmConfig, 'THETA_LIMITS') and ArmConfig.THETA_LIMITS is not None:
        joint_angles.thetaLimits = ArmConfig.THETA_LIMITS
    if hasattr(ArmConfig, 'PHI_LIMITS') and ArmConfig.PHI_LIMITS is not None:
        joint_angles.phiLimits = ArmConfig.PHI_LIMITS

    return joint_angles


def vpf_to_mujoco_velocities(vpf_velocities, n_segments):
    """Convert VPF format [theta..., phi...] to MuJoCo format [theta_0, phi_0, theta_1, phi_1, ...]"""
    vpf_np = np.array([vpf_velocities[i] for i in range(vpf_velocities.size())])
    theta_vel = vpf_np[:n_segments]
    phi_vel = vpf_np[n_segments:]

    mujoco_vel = np.zeros(2 * n_segments)
    for i in range(n_segments):
        mujoco_vel[2*i] = theta_vel[i]
        mujoco_vel[2*i + 1] = phi_vel[i]
    return mujoco_vel


def print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel, step_start_time):
    """Print current simulation status"""
    ee_pos = sim.get_end_effector_position()
    target_pos = sim.get_target_position()
    distance = np.linalg.norm(ee_pos - target_pos)
    vpf_positions = vpf_controller.get_positions(angles)
    vpf_ee = vpf_positions[-1]

    print(f"t={t:.1f}s |"
        #   f" dist={distance:.3f}m | "
        #   f"EE=({ee_pos[0]:.2f},{ee_pos[1]:.2f},{ee_pos[2]:.2f}) | "
          f"|v_desired|={np.linalg.norm([cart_vel.x, cart_vel.y, cart_vel.z]):.3f} | "
          f"|v_true|={np.linalg.norm(true_vel):.3f}"
          f"|sim_delay|={time.perf_counter() - step_start_time:.3f}s")


def run_simulation():
    """Main simulation function"""
    print("=== VPF Robot Arm Simulation ===\n")

    # Create simulation
    sim = ModularArmSimulation(
        n_segments=ArmConfig.N_SEGMENTS,
        segment_length=ArmConfig.SEGMENT_LENGTH,
        segment_radius=ArmConfig.SEGMENT_RADIUS,
        stiff=ArmConfig.STIFF,
        kinematic=ArmConfig.KINEMATIC
    )
    sim.model.opt.gravity[:] = [0, 0, 0]

    # Add obstacles and target to MuJoCo
    for obstacle in get_obstacles_for_mujoco():
        if obstacle[0] == 'sphere':
            _, position, radius = obstacle
            sim.add_obstacle(position=position, radius=radius, rgba=Scenario.OBSTACLE_COLOR)
        elif obstacle[0] == 'box':
            _, min_corner, max_corner = obstacle
            sim.add_box_obstacle(min_corner=min_corner, max_corner=max_corner, rgba=Scenario.OBSTACLE_COLOR)
    sim.add_target(position=Scenario.INITIAL_TARGET, radius=0.12, rgba=Scenario.TARGET_COLOR)

    # Setup debug visualization
    debug = DebugVisualizer(
        sim, enabled=DebugConfig.ENABLED,
        show_ee_trail=DebugConfig.SHOW_EE_TRAIL,
        trail_max_length=DebugConfig.TRAIL_MAX_LENGTH,
        trail_sample_interval=DebugConfig.TRAIL_SAMPLE_INTERVAL,
        trail_width=DebugConfig.TRAIL_WIDTH,
        trail_color=DebugConfig.TRAIL_COLOR,
    )
    sim._initialize_mujoco()

    # Create VPF controller (C++)
    vpf_obstacles = get_obstacles_for_vpf()
    vpf_target = VPFTarget(
        Scenario.INITIAL_TARGET[0],
        Scenario.INITIAL_TARGET[1],
        Scenario.INITIAL_TARGET[2]
    )

    vpf_controller = VPFController(
        ArmConfig.N_SEGMENTS,
        ArmConfig.SEGMENT_LENGTH,
        ArmConfig.STARTING_POINT,
        vpf_target,
        vpf_obstacles,
        ArmConfig.STIFF
    )
    vpf_controller.set_k_attract(ControlParams.K_ATTRACT)
    vpf_controller.set_k_repel(ControlParams.K_REPEL)
    vpf_controller.set_k_tangential(ControlParams.K_TANGENTIAL)
    vpf_controller.set_k_damping(ControlParams.K_DAMPING)
    vpf_controller.set_k_single_avoid(ControlParams.K_SINGLE_AVOID)
    vpf_controller.set_lambda(ControlParams.LAMBDA)
    vpf_controller.set_mu(ControlParams.MU)
    vpf_controller.set_delta_t(ControlParams.DELTA_T)
    vpf_controller.set_nu(ControlParams.NU)
    vpf_controller.set_kappa(ControlParams.KAPPA)

    Logger.enable()

    print(f"Segments: {ArmConfig.N_SEGMENTS}, DOF: {2*ArmConfig.N_SEGMENTS}")
    print(f"k_attract={ControlParams.K_ATTRACT}, k_repel={ControlParams.K_REPEL}, k_damping={ControlParams.K_DAMPING}, max_velocity={ControlParams.MAX_VELOCITY}, lambda={ControlParams.LAMBDA}, mu={ControlParams.MU}, delta_t={ControlParams.DELTA_T}, nu={ControlParams.NU}, kappa={ControlParams.KAPPA}")

    # Run simulation with viewer
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = DebugConfig.CAMERA_DISTANCE
        viewer.cam.azimuth = DebugConfig.CAMERA_AZIMUTH
        viewer.cam.elevation = DebugConfig.CAMERA_ELEVATION
        viewer.cam.lookat = DebugConfig.CAMERA_LOOKAT

        step = 0
        prev_ee_pos = sim.get_end_effector_position()
        prev_time = sim.data.time
        last_status_time = time.perf_counter()
        step_start_time = time.perf_counter()

        while viewer.is_running():
            t = sim.data.time

            # Update target based on waypoints
            current_target = get_current_target(t)
            sim.set_target_position(current_target)
            vpf_controller.set_target_position(current_target[0], current_target[1], current_target[2])

            # Get current state
            angles = get_joint_angles(sim)
            ee_velocity = sim.get_end_effector_velocity()
            ee_vel_vec3 = Vec3(ee_velocity[0], ee_velocity[1], ee_velocity[2])

            # Compute VPF control
            joint_vel, cart_vel = vpf_controller.compute_total_velocity(angles, ee_vel_vec3)

            # Convert and clip velocities
            mujoco_vel = vpf_to_mujoco_velocities(joint_vel, ArmConfig.N_SEGMENTS)
            mujoco_vel = np.clip(mujoco_vel, -ControlParams.MAX_VELOCITY, ControlParams.MAX_VELOCITY)

            # Apply velocities
            sim.set_joint_velocities(mujoco_vel)

            # Compute true velocity from position difference
            current_ee_pos = sim.get_end_effector_position()
            dt = t - prev_time
            true_vel = (current_ee_pos - prev_ee_pos) / dt if dt > 1e-6 else np.zeros(3)

            # Update debug visualization
            if DebugConfig.ENABLED:
                vpf_vel_np = np.array([joint_vel[i] for i in range(joint_vel.size())])
                actual_ee_vel = vpf_controller.compute_ee_velocity_from_joint_velocities(
                    angles, Vector_from_numpy(vpf_vel_np)
                )
                debug.update(
                    vpf_controller, angles, current_ee_pos,
                    np.array([cart_vel.x, cart_vel.y, cart_vel.z]),
                    np.array([actual_ee_vel.x, actual_ee_vel.y, actual_ee_vel.z]),
                    true_vel
                )

            # Step simulation
            sim.step_realtime(step_start_time)
            step_start_time = time.perf_counter()

            # Print status
            if step % DebugConfig.PRINT_INTERVAL == 0:
                print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel, last_status_time)
                last_status_time = time.perf_counter()

            debug.draw_trail(viewer)
            viewer.sync()

            prev_ee_pos = current_ee_pos
            prev_time = t
            step += 1

    print("\nSimulation ended")


if __name__ == "__main__":
    run_simulation()
