"""
Debug visualization module for VPF Robot Arm Simulation
Handles debug markers, arrows, and visual feedback
"""

import numpy as np
import mujoco
from xml.etree import ElementTree as ET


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
            pos = f'0 0 {0.6 + i * self.sim.segment_length}'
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
