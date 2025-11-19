"""
VPF Robot Arm Simulation - using C++ backend with pybind11
"""

import numpy as np
import mujoco
import mujoco.viewer
from modular_arm import ModularArmSimulation
from vpf_simulation import (
    VPFController, VPFObstacle, VPFTarget,
    VPFJointAngles_from_numpy, Vec3, Vector_from_numpy
)
from xml.etree import ElementTree as ET

# =============================================================================
# Configuration
# =============================================================================

N_SEGMENTS = 3
SEGMENT_LENGTH = 0.6
SEGMENT_RADIUS = 0.04
STARTING_POINT = Vec3(0, 0, 0.6)

OBSTACLES = [
    ((0.5, 0.3, 1.0), 0.15),
    ((-0.3, 0.5, 1.2), 0.12),
    ((0.2, -0.4, 1.5), 0.1)
]

TARGET_POSITION = (0.7, 0.0, 1.8)

# Control parameters
K_ATTRACT = 1.0
K_REPEL = 0.05
K_DAMPING = 0.5
MAX_VELOCITY = 2.0  # rad/s

# Debug settings
DEBUG_ENABLED = True
PRINT_INTERVAL = 200  # steps

# =============================================================================
# Debug Visualization Class
# =============================================================================

class DebugVisualizer:
    """Handles debug visualization elements (markers, arrows)"""

    def __init__(self, sim, enabled=True):
        self.sim = sim
        self.enabled = enabled
        if not enabled:
            return
        self._setup_markers()
        self._setup_arrows()

    def _setup_markers(self):
        """Add VPF position markers for each segment"""
        worldbody = self.sim.xml_tree.find('worldbody')
        for i in range(self.sim.n_segments):
            pos = f'0 0 {0.6 + i * SEGMENT_LENGTH}'
            body = ET.SubElement(worldbody, 'body', {'name': f'vpf_marker_{i}', 'pos': pos})
            ET.SubElement(body, 'geom', {
                'type': 'sphere', 'size': '0.07', 'rgba': '0.2 0.8 0.9 0.2',
                'contype': '0', 'conaffinity': '0'
            })
            ET.SubElement(body, 'joint', {'name': f'vpf_marker_joint_{i}', 'type': 'free'})

    def _setup_arrows(self):
        """Add velocity arrows (yellow=desired, blue=actual, green=true)"""
        worldbody = self.sim.xml_tree.find('worldbody')
        arrows = [
            ('velocity_arrow', '1 1 0 1', '1 0.8 0 1'),        # Yellow - desired
            ('actual_velocity_arrow', '0 0.5 1 1', '0 0.3 0.8 1'),  # Blue - actual
            ('true_velocity_arrow', '0 1 0.5 1', '0 0.8 0.3 1')     # Green - true
        ]
        for name, shaft_color, tip_color in arrows:
            body = ET.SubElement(worldbody, 'body', {'name': name, 'pos': '0 0 1'})
            ET.SubElement(body, 'geom', {
                'type': 'capsule', 'fromto': '0 0 0 0 0 0.1', 'size': '0.01',
                'rgba': shaft_color, 'contype': '0', 'conaffinity': '0', 'group': '1'
            })
            ET.SubElement(body, 'geom', {
                'type': 'sphere', 'pos': '0 0 0.1', 'size': '0.02',
                'rgba': tip_color, 'contype': '0', 'conaffinity': '0', 'group': '1'
            })
            ET.SubElement(body, 'joint', {'name': f'{name}_joint', 'type': 'free'})

    def update(self, vpf_controller, angles, ee_pos, desired_vel, actual_vel, true_vel):
        """Update all debug visualizations"""
        if not self.enabled:
            return
        self._update_markers(vpf_controller, angles)
        self._update_arrow('velocity_arrow', ee_pos, desired_vel)
        self._update_arrow('actual_velocity_arrow', ee_pos, actual_vel)
        self._update_arrow('true_velocity_arrow', ee_pos, true_vel)

    def _update_markers(self, vpf_controller, angles):
        """Update VPF position markers"""
        positions = vpf_controller.get_positions(angles)
        for i in range(self.sim.n_segments):
            joint_id = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, f'vpf_marker_joint_{i}')
            addr = self.sim.model.jnt_qposadr[joint_id]
            pos = positions[i]
            self.sim.data.qpos[addr:addr+3] = [pos.x, pos.y, pos.z]
            self.sim.data.qpos[addr+3:addr+7] = [1, 0, 0, 0]

    def _update_arrow(self, name, position, velocity):
        """Update arrow position and orientation"""
        joint_id = mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, f'{name}_joint')
        addr = self.sim.model.jnt_qposadr[joint_id]
        self.sim.data.qpos[addr:addr+3] = position
        self.sim.data.qpos[addr+3:addr+7] = self._velocity_to_quaternion(velocity)

    @staticmethod
    def _velocity_to_quaternion(velocity):
        """Convert velocity vector to quaternion orientation"""
        norm = np.linalg.norm(velocity)
        if norm < 1e-4:
            return [1, 0, 0, 0]

        direction = velocity / norm
        z_axis = np.array([0, 0, 1])
        cos_angle = np.dot(z_axis, direction)

        if cos_angle > 0.9999:
            return [1, 0, 0, 0]
        if cos_angle < -0.9999:
            return [0, 1, 0, 0]

        axis = np.cross(z_axis, direction)
        axis = axis / np.linalg.norm(axis)
        angle = np.arccos(np.clip(cos_angle, -1, 1))

        return [
            np.cos(angle / 2),
            axis[0] * np.sin(angle / 2),
            axis[1] * np.sin(angle / 2),
            axis[2] * np.sin(angle / 2)
        ]

# =============================================================================
# Helper Functions
# =============================================================================

def get_joint_angles(sim):
    """Get current joint angles as VPFJointAngles"""
    angles = sim.get_joint_angles()
    theta = np.array([angles[2*i] for i in range(sim.n_segments)])
    phi = np.array([angles[2*i + 1] for i in range(sim.n_segments)])
    return VPFJointAngles_from_numpy(theta, phi)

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

def print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel):
    """Print current simulation status"""
    ee_pos = sim.get_end_effector_position()
    target_pos = sim.get_target_position()
    distance = np.linalg.norm(ee_pos - target_pos)
    vpf_positions = vpf_controller.get_positions(angles)
    vpf_ee = vpf_positions[-1]

    print(f"t={t:.1f}s | dist={distance:.3f}m | "
          f"EE=({ee_pos[0]:.2f},{ee_pos[1]:.2f},{ee_pos[2]:.2f}) | "
          f"|v_desired|={np.linalg.norm([cart_vel.x, cart_vel.y, cart_vel.z]):.3f} | "
          f"|v_true|={np.linalg.norm(true_vel):.3f}")

# =============================================================================
# Main Simulation
# =============================================================================

def main():
    print("=== VPF Robot Arm Simulation ===\n")

    # Create simulation
    sim = ModularArmSimulation(
        n_segments=N_SEGMENTS,
        segment_length=SEGMENT_LENGTH,
        segment_radius=SEGMENT_RADIUS,
        stiff=False,
        kinematic=False
    )
    sim.model.opt.gravity[:] = [0, 0, 0]

    # Add obstacles and target to MuJoCo
    for pos, rad in OBSTACLES:
        sim.add_obstacle(position=pos, radius=rad, rgba=(0.8, 0.1, 0.1, 0.7))
    sim.add_target(position=TARGET_POSITION, radius=0.12, rgba=(0.1, 0.9, 0.1, 0.8))

    # Setup debug visualization
    debug = DebugVisualizer(sim, enabled=DEBUG_ENABLED)
    sim._initialize_mujoco()

    # Create VPF controller (C++)
    vpf_obstacles = [VPFObstacle(p[0], p[1], p[2], r) for p, r in OBSTACLES]
    vpf_target = VPFTarget(TARGET_POSITION[0], TARGET_POSITION[1], TARGET_POSITION[2])

    vpf_controller = VPFController(
        N_SEGMENTS, SEGMENT_LENGTH, STARTING_POINT,
        vpf_target, vpf_obstacles, False
    )
    vpf_controller.set_k_attract(K_ATTRACT)
    vpf_controller.set_k_repel(K_REPEL)
    vpf_controller.set_k_damping(K_DAMPING)

    print(f"Segments: {N_SEGMENTS}, DOF: {2*N_SEGMENTS}")
    print(f"k_attract={K_ATTRACT}, k_repel={K_REPEL}, k_damping={K_DAMPING}\n")

    # Run simulation
    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        viewer.cam.distance = 3.5
        viewer.cam.azimuth = 45
        viewer.cam.elevation = -20

        step = 0
        prev_ee_pos = sim.get_end_effector_position()
        prev_time = sim.data.time

        while viewer.is_running():
            t = sim.data.time

            # Get current state
            angles = get_joint_angles(sim)
            ee_velocity = sim.get_end_effector_velocity()
            ee_vel_vec3 = Vec3(ee_velocity[0], ee_velocity[1], ee_velocity[2])

            # Compute VPF control
            joint_vel, cart_vel = vpf_controller.compute_total_velocity(angles, ee_vel_vec3)

            # Convert and clip velocities
            mujoco_vel = vpf_to_mujoco_velocities(joint_vel, N_SEGMENTS)
            mujoco_vel = np.clip(mujoco_vel, -MAX_VELOCITY, MAX_VELOCITY)

            # Change target after 5 seconds
            if t > 20.0:
                new_target = (0.4, 0.6, 0.2)
                sim.set_target_position(new_target)
                vpf_controller.set_target_position(new_target[0], new_target[1], new_target[2])
            elif t > 10.0:
                new_target = (-0.5, 0.8, 2)
                sim.set_target_position(new_target)
                vpf_controller.set_target_position(new_target[0], new_target[1], new_target[2])
            elif t > 5.0:
                new_target = (0.0, -0.6, 1.2)
                sim.set_target_position(new_target)
                vpf_controller.set_target_position(new_target[0], new_target[1], new_target[2])
    

            # Apply velocities
            sim.set_joint_velocities(mujoco_vel)

            # Compute true velocity from position difference
            current_ee_pos = sim.get_end_effector_position()
            dt = t - prev_time
            true_vel = (current_ee_pos - prev_ee_pos) / dt if dt > 1e-6 else np.zeros(3)

            # Update debug visualization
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

            prev_ee_pos = current_ee_pos
            prev_time = t

            # Step simulation
            sim.step_realtime()

            # Print status
            if step % PRINT_INTERVAL == 0:
                print_status(t, sim, vpf_controller, angles, mujoco_vel, cart_vel, true_vel)

            viewer.sync()
            step += 1

    print("\nSimulation ended")

if __name__ == "__main__":
    main()
