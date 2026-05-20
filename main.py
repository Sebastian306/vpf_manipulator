"""
VPF Robot Arm Simulation - Main Entry Point
Coordinates the simulation using modular components
"""

import numpy as np
import mujoco
import mujoco.viewer
import time

from vpf_simulation import Logger, Vec3, Vector_from_numpy
from debug_visualizer import DebugVisualizer
from scenario_config import (
    ArmConfig, ControlParams, DebugConfig, WaypointTracker,
    get_current_target, load_scenario
)
from utils import count_displaced_obstacles, get_joint_angles, vpf_to_mujoco_velocities, create_simulation, settle_and_record, create_vpf_controller


def print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel, step_start_time, initial_obstacle_positions):
    """Print current simulation status"""
    ee_pos = sim.get_end_effector_position()
    target_pos = sim.get_target_position()
    distance = np.linalg.norm(ee_pos - target_pos)
    vpf_positions = vpf_controller.get_positions(angles)
    vpf_ee = vpf_positions[-1]
    displaced_obstacles = count_displaced_obstacles(sim, initial_obstacle_positions)

    print(f"t={t:.1f}s |"
        #   f" dist={distance:.3f}m | "
        #   f"EE=({ee_pos[0]:.2f},{ee_pos[1]:.2f},{ee_pos[2]:.2f}) | "
          f"|v_desired|={np.linalg.norm([cart_vel.x, cart_vel.y, cart_vel.z]):.3f} | "
          f"|v_true|={np.linalg.norm(true_vel):.3f} | "
          f"|sim_delay|={time.perf_counter() - step_start_time:.3f}s | "
          f"|hits|={displaced_obstacles}")


def run_simulation():
    """Main simulation function"""
    print("=== VPF Robot Arm Simulation ===\n")

    seed = load_scenario('random_scenario')
    print('ControlParams parameters:', ControlParams.PARAMS, f"(seed={seed})")


    # Create simulation (obstacles/target added, model built, no settle yet)
    sim = create_simulation()

    # Setup debug visualization — modifies xml_tree and rebuilds model internally
    debug = DebugVisualizer(
        sim, enabled=DebugConfig.ENABLED,
        show_ee_trail=DebugConfig.SHOW_EE_TRAIL,
        trail_max_length=DebugConfig.TRAIL_MAX_LENGTH,
        trail_sample_interval=DebugConfig.TRAIL_SAMPLE_INTERVAL,
        trail_width=DebugConfig.TRAIL_WIDTH,
        trail_color=DebugConfig.TRAIL_COLOR,
    )

    # Settle physics with the final model and record obstacle starting positions
    initial_obstacle_positions = settle_and_record(sim)

    # Create VPF controller (C++)
    vpf_controller = create_vpf_controller()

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
        WaypointTracker.reset()
        prev_ee_pos = sim.get_end_effector_position()
        prev_time = sim.data.time
        last_status_time = time.perf_counter()
        step_start_time = time.perf_counter()

        while viewer.is_running():
            t = sim.data.time

            # Update target based on waypoints
            ee_pos = sim.get_end_effector_position()
            current_target = get_current_target(t, ee_pos)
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
                print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel, last_status_time, initial_obstacle_positions)
                last_status_time = time.perf_counter()

            debug.draw_trail(viewer)
            viewer.sync()

            prev_ee_pos = current_ee_pos
            prev_time = t
            step += 1

    print("\nSimulation ended")


if __name__ == "__main__":
    run_simulation()
