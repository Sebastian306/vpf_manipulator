"""
Debug visualization module for VPF Robot Arm Simulation
Handles debug markers, arrows, and visual feedback
"""

import numpy as np
import mujoco
from collections import deque
from xml.etree import ElementTree as ET


class DebugVisualizer:
    """Handles debug visualization elements (markers, arrows)"""

    def __init__(self, sim, enabled=True, show_ee_trail=True, trail_max_length=1000,
                 trail_sample_interval=10, trail_width=2.0, trail_color=(1.0, 0.5, 0.0, 0.8)):
        self.sim = sim
        self.enabled = enabled
        self.show_ee_trail = show_ee_trail
        self.trail_sample_interval = trail_sample_interval
        self.trail_width = trail_width
        self.trail_color = np.array(trail_color, dtype=np.float32)
        self.ee_trail = deque(maxlen=trail_max_length)
        self._trail_step = 0
        if not enabled:
            return
        self._setup_markers()
        self._setup_arrows()
        self.sim._initialize_mujoco()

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
        if self.show_ee_trail:
            self._trail_step += 1
            if self._trail_step >= self.trail_sample_interval:
                self.ee_trail.append(np.array(ee_pos, dtype=np.float64))
                self._trail_step = 0
        self._update_markers(vpf_controller, angles)
        self._update_arrow('velocity_arrow', ee_pos, desired_vel)
        self._update_arrow('actual_velocity_arrow', ee_pos, actual_vel)
        self._update_arrow('true_velocity_arrow', ee_pos, true_vel)

    def draw_trail(self, viewer):
        """Draw EE trail as line segments in viewer.user_scn. Call after viewer.sync()."""
        if not self.enabled or not self.show_ee_trail or len(self.ee_trail) < 2:
            return
        scn = viewer.user_scn
        scn.ngeom = 0
        trail = list(self.ee_trail)
        for i in range(len(trail) - 1):
            if scn.ngeom >= scn.maxgeom:
                break
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_LINE,
                np.zeros(3), np.zeros(3), np.eye(3).flatten(),
                self.trail_color
            )
            mujoco.mjv_connector(
                g, mujoco.mjtGeom.mjGEOM_LINE,
                self.trail_width, trail[i], trail[i + 1]
            )
            scn.ngeom += 1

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
