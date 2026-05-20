import mujoco
import numpy as np
from xml.etree import ElementTree as ET
import tempfile
import os
import time


class ModularArmSimulation:
    """
    Class for creating and controlling a modular robotic arm in MuJoCo.
    Each segment has 2 degrees of freedom (rotation and bending), so n segments = 2n DOF.
    """

    def __init__(self, n_segments=3, segment_length=0.3, segment_radius=0.05, stiff=True, kinematic=False):
        """
        Initialize simulation with n-segment arm.

        Args:
            n_segments: number of arm segments
            segment_length: length of each segment
            segment_radius: radius of each segment
            stiff: whether arm should be stiff (True) or soft (False)
            kinematic: whether arm should be kinematic (True) or physical (False)
                      - kinematic=True: arm precisely achieves target velocities (no dynamics)
                      - kinematic=False: arm has full physical dynamics (inertia, friction)
        """
        self.n_segments = n_segments
        self.segment_length = segment_length
        self.segment_radius = segment_radius
        self.stiff = stiff
        self.kinematic = kinematic
        self.obstacles = []
        self.target = None
        self.old_target_pool_size = 10
        self.old_target_count = 0

        self.xml_tree = self._create_base_xml()
        self._build_arm()
        self._initialize_mujoco()

    def _setup_old_target_pool(self, radius, rgba):
        """Pre-allocate pool of faded mocap markers for old target positions."""
        worldbody = self.xml_tree.find('worldbody')
        faded_rgba = f'{rgba[0]} {rgba[1]} {rgba[2]} 0.2'
        for i in range(self.old_target_pool_size):
            body = ET.SubElement(worldbody, 'body', {
                'name': f'old_target_{i}',
                'pos': '0 0 -0.5',
                'mocap': 'true'
            })
            ET.SubElement(body, 'geom', {
                'type': 'sphere',
                'size': f'{radius}',
                'rgba': faded_rgba,
                'contype': '0',
                'conaffinity': '0',
                'group': '1'
            })

    def _create_base_xml(self):
        """Create base XML structure for MuJoCo."""
        root = ET.Element('mujoco', model='modular_arm')

        # Compiler settings
        ET.SubElement(root, 'compiler', {
            'angle': 'radian',
            'coordinate': 'local',
            'inertiafromgeom': 'true'
        })

        timestep = '0.0005' if self.kinematic else '0.002'
        option = ET.SubElement(root, 'option', {
            'timestep': timestep,
            'gravity': '0 0 0',
            'integrator': 'implicitfast'
        })
        ET.SubElement(option, 'flag', {'warmstart': 'enable'})

        # Default settings
        default = ET.SubElement(root, 'default')
        ET.SubElement(default, 'joint', {
            'armature': '0.1',
            'damping': '1.0',
            'limited': 'true'
        })
        ET.SubElement(default, 'geom', {
            'contype': '1',
            'conaffinity': '1',
            'friction': '1 0.5 0.5',
            'rgba': '0.8 0.6 0.4 1',
            'density': '1000'
        })
        ET.SubElement(default, 'motor', {
            'ctrlrange': '-10 10',
            'ctrllimited': 'true'
        })

        # Asset section (lighting and textures)
        asset = ET.SubElement(root, 'asset')
        ET.SubElement(asset, 'texture', {
            'type': 'skybox',
            'builtin': 'gradient',
            'rgb1': '0.3 0.5 0.7',
            'rgb2': '0 0 0',
            'width': '512',
            'height': '512'
        })
        ET.SubElement(asset, 'texture', {
            'name': 'texplane',
            'type': '2d',
            'builtin': 'checker',
            'rgb1': '0.2 0.3 0.4',
            'rgb2': '0.1 0.15 0.2',
            'width': '512',
            'height': '512',
            'mark': 'cross',
            'markrgb': '0.8 0.8 0.8'
        })
        ET.SubElement(asset, 'material', {
            'name': 'matplane',
            'reflectance': '0',
            'texture': 'texplane',
            'texrepeat': '1 1',
            'texuniform': 'true'
        })

        # Worldbody
        worldbody = ET.SubElement(root, 'worldbody')

        # Lighting
        ET.SubElement(worldbody, 'light', {
            'directional': 'true',
            'diffuse': '0.6 0.6 0.6',
            'specular': '0.2 0.2 0.2',
            'pos': '0 0 4',
            'dir': '0 0 -1'
        })
        ET.SubElement(worldbody, 'light', {
            'directional': 'true',
            'diffuse': '0.4 0.4 0.4',
            'specular': '0.1 0.1 0.1',
            'pos': '2 2 3',
            'dir': '-1 -1 -1'
        })

        # Ground plane
        ET.SubElement(worldbody, 'geom', {
            'name': 'ground',
            'type': 'plane',
            'size': '5 5 0.1',
            'material': 'matplane',
            'contype': '1',
            'conaffinity': '1'
        })

        # Base of the arm
        base = ET.SubElement(worldbody, 'body', {
            'name': 'base',
            'pos': '0 0 0.5'
        })
        ET.SubElement(base, 'geom', {
            'name': 'base_geom',
            'type': 'cylinder',
            'size': '0.08 0.05',
            'rgba': '0.3 0.3 0.3 1',
            'mass': '5'
        })
        ET.SubElement(base, 'inertial', {
            'pos': '0 0 0',
            'mass': '5',
            'diaginertia': '0.01 0.01 0.01'
        })

        # Actuator section (will be populated when building arm)
        ET.SubElement(root, 'actuator')

        return root

    def _build_arm(self):
        """Build n-segment arm with 2n degrees of freedom."""
        worldbody = self.xml_tree.find('worldbody')
        base_body = worldbody.find(".//body[@name='base']")
        actuator_section = self.xml_tree.find('actuator')

        parent = base_body
        cumulative_height = 0.1

        for i in range(self.n_segments):
            rotation_body = ET.SubElement(parent, 'body', {
                'name': f'rotation_link_{i}',
                'pos': f'0 0 {cumulative_height}'
            })

            if self.kinematic:
                rotation_joint = ET.SubElement(rotation_body, 'joint', {
                    'name': f'rotation_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 0 1',
                    'range': f'{-np.pi} {np.pi}',
                    'damping': '1.0',
                    'armature': '0.01',
                    'frictionloss': '0.0'
                })
            elif self.stiff:
                rotation_joint = ET.SubElement(rotation_body, 'joint', {
                    'name': f'rotation_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 0 1',
                    'range': f'{-np.pi} {np.pi}',
                    'damping': '10.0',
                    'armature': '0.5',
                    'frictionloss': '0.1'
                })
            else:
                rotation_joint = ET.SubElement(rotation_body, 'joint', {
                    'name': f'rotation_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 0 1',
                    'range': f'{-np.pi} {np.pi}',
                    'damping': '0.5'
                })

            ET.SubElement(rotation_body, 'geom', {
                'name': f'rotation_marker_{i}',
                'type': 'sphere',
                'size': f'{self.segment_radius * 1.2}',
                'rgba': '0.2 0.2 0.8 1',
                'mass': '0.05'
            })

            bending_body = ET.SubElement(rotation_body, 'body', {
                'name': f'bending_link_{i}',
                'pos': '0 0 0'
            })

            if self.kinematic:
                bending_joint = ET.SubElement(bending_body, 'joint', {
                    'name': f'bending_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 1 0',
                    'range': f'{-np.pi/2} {np.pi/2}',
                    'damping': '1.0',  # Umiarkowane tłumienie
                    'armature': '0.01',
                    'frictionloss': '0.0'
                })
            elif self.stiff:
                bending_joint = ET.SubElement(bending_body, 'joint', {
                    'name': f'bending_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 1 0',
                    'range': f'{-np.pi/2} {np.pi/2}',
                    'damping': '10.0',
                    'armature': '0.5',
                    'frictionloss': '0.1'
                })
            else:
                bending_joint = ET.SubElement(bending_body, 'joint', {
                    'name': f'bending_joint_{i}',
                    'type': 'hinge',
                    'axis': '0 1 0',
                    'range': f'{-np.pi/2} {np.pi/2}',
                    'damping': '0.5'
                })

            segment_center_offset = self.segment_length / 2
            segment_mass = '0.05' if self.kinematic else '0.5'
            segment_inertia = '0.001' if self.kinematic else f'{0.01 + i*0.002}'

            ET.SubElement(bending_body, 'geom', {
                'name': f'segment_{i}',
                'type': 'capsule',
                'fromto': f'0 0 0 0 0 {self.segment_length}',
                'size': f'{self.segment_radius}',
                'rgba': f'{0.8 - i*0.15} {0.4 + i*0.1} {0.2 + i*0.15} 1',
                'mass': segment_mass
            })

            # Inercja segmentu
            ET.SubElement(bending_body, 'inertial', {
                'pos': f'0 0 {segment_center_offset}',
                'mass': segment_mass,
                'diaginertia': f'{segment_inertia} {segment_inertia} {0.0001 if self.kinematic else 0.001}'
            })

            if self.kinematic:
                ET.SubElement(actuator_section, 'velocity', {
                    'name': f'motor_rotation_{i}',
                    'joint': f'rotation_joint_{i}',
                    'kv': '500'
                })

                ET.SubElement(actuator_section, 'velocity', {
                    'name': f'motor_bending_{i}',
                    'joint': f'bending_joint_{i}',
                    'kv': '500'
                })
            elif self.stiff:
                ET.SubElement(actuator_section, 'position', {
                    'name': f'motor_rotation_{i}',
                    'joint': f'rotation_joint_{i}',
                    'kp': '1000',
                    'kv': '100',
                    'ctrlrange': f'{-np.pi} {np.pi}'
                })

                ET.SubElement(actuator_section, 'position', {
                    'name': f'motor_bending_{i}',
                    'joint': f'bending_joint_{i}',
                    'kp': '1000',
                    'kv': '100',
                    'ctrlrange': f'{-np.pi/2} {np.pi/2}'
                })
            else:
                ET.SubElement(actuator_section, 'velocity', {
                    'name': f'motor_rotation_{i}',
                    'joint': f'rotation_joint_{i}',
                    'kv': '10'
                })

                ET.SubElement(actuator_section, 'velocity', {
                    'name': f'motor_bending_{i}',
                    'joint': f'bending_joint_{i}',
                    'kv': '10'
                })

            parent = bending_body
            cumulative_height = self.segment_length

        end_effector = ET.SubElement(parent, 'body', {
            'name': 'end_effector',
            'pos': f'0 0 {self.segment_length}'
        })
        ET.SubElement(end_effector, 'geom', {
            'name': 'end_effector_geom',
            'type': 'sphere',
            'size': f'{self.segment_radius * 1.5}',
            'rgba': '0.2 0.8 0.2 1',
            'contype': '0',
            'conaffinity': '0',
            'mass': '0.0'
        })
        ET.SubElement(end_effector, 'site', {
            'name': 'ee_site',
            'pos': '0 0 0',
            'size': '0.01'
        })

    def add_obstacle(self, position, radius, rgba=None):
        """
        Add spherical obstacle to the scene.

        Args:
            position: tuple (x, y, z) obstacle position
            radius: sphere radius
            rgba: color (r, g, b, a), default red
        """
        if rgba is None:
            rgba = (0.8, 0.1, 0.1, 0.8)

        obstacle_id = len(self.obstacles)
        self.obstacles.append({
            'position': position,
            'radius': radius,
            'rgba': rgba,
            'id': obstacle_id
        })

        worldbody = self.xml_tree.find('worldbody')
        obstacle_body = ET.SubElement(worldbody, 'body', {
            'name': f'obstacle_{obstacle_id}',
            'pos': f'{position[0]} {position[1]} {position[2]}'
        })
        ET.SubElement(obstacle_body, 'geom', {
            'name': f'obstacle_geom_{obstacle_id}',
            'type': 'sphere',
            'size': f'{radius}',
            'rgba': f'{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}',
            'contype': '1',
            'conaffinity': '1',
            'mass': '0.1'
        })
        ET.SubElement(obstacle_body, 'joint', {
            'name': f'obstacle_free_joint_{obstacle_id}',
            'type': 'free'
        })

        self._initialize_mujoco()

    def add_box_obstacle(self, min_corner, max_corner, rgba=None):
        """
        Add box obstacle to the scene.

        Args:
            min_corner: tuple (x, y, z) minimum corner position
            max_corner: tuple (x, y, z) maximum corner position
            rgba: color (r, g, b, a), default red
        """
        if rgba is None:
            rgba = (0.8, 0.1, 0.1, 0.8)

        obstacle_id = len(self.obstacles)

        # Calculate center and size
        center = (
            (min_corner[0] + max_corner[0]) / 2,
            (min_corner[1] + max_corner[1]) / 2,
            (min_corner[2] + max_corner[2]) / 2
        )
        size = (
            (max_corner[0] - min_corner[0]) / 2,
            (max_corner[1] - min_corner[1]) / 2,
            (max_corner[2] - min_corner[2]) / 2
        )

        self.obstacles.append({
            'type': 'box',
            'min_corner': min_corner,
            'max_corner': max_corner,
            'center': center,
            'size': size,
            'rgba': rgba,
            'id': obstacle_id
        })

        worldbody = self.xml_tree.find('worldbody')
        obstacle_body = ET.SubElement(worldbody, 'body', {
            'name': f'obstacle_{obstacle_id}',
            'pos': f'{center[0]} {center[1]} {center[2]}'
        })
        ET.SubElement(obstacle_body, 'geom', {
            'name': f'obstacle_geom_{obstacle_id}',
            'type': 'box',
            'size': f'{size[0]} {size[1]} {size[2]}',
            'rgba': f'{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}',
            'contype': '1',
            'conaffinity': '1',
            'mass': '0.1'
        })
        ET.SubElement(obstacle_body, 'joint', {
            'name': f'obstacle_free_joint_{obstacle_id}',
            'type': 'free'
        })

        self._initialize_mujoco()

    def add_target(self, position, radius=0.1, rgba = (0.1, 0.8, 0.1, 0.6)):
        """
        Add target for the arm (target sphere).

        Args:
            position: tuple (x, y, z) target position
            radius: sphere radius
            rgba: color (r, g, b, a), default green
        """
        if self.target is None:
            self._setup_old_target_pool(radius, rgba)
        
        self.target = {
            'position': position,
            'radius': radius,
            'rgba': rgba
        }

        worldbody = self.xml_tree.find('worldbody')
        old_target = worldbody.find(".//body[@name='target']")
        if old_target is not None:
            worldbody.remove(old_target)

        target_body = ET.SubElement(worldbody, 'body', {
            'name': 'target',
            'pos': f'{position[0]} {position[1]} {position[2]}',
            'mocap': 'true'
        })
        ET.SubElement(target_body, 'geom', {
            'name': 'target_geom',
            'type': 'sphere',
            'size': f'{radius}',
            'rgba': f'{rgba[0]} {rgba[1]} {rgba[2]} {rgba[3]}',
            'contype': '0',
            'conaffinity': '0',
            'mass': '0',
            'group': '1'
        })
        ET.SubElement(target_body, 'site', {
            'name': 'target_site',
            'pos': '0 0 0',
            'size': '0.01'
        })

        self._initialize_mujoco()

    def _initialize_mujoco(self):
        """Initialize MuJoCo model and data from current XML."""
        xml_string = ET.tostring(self.xml_tree, encoding='unicode')
        self.model = mujoco.MjModel.from_xml_string(xml_string)
        self.data = mujoco.MjData(self.model)
        self._create_joint_mappings()

    def _create_joint_mappings(self):
        """Create mapping between joint names and their indices."""
        self.joint_names = []
        self.joint_ids = []

        for i in range(self.n_segments):
            rotation_name = f'rotation_joint_{i}'
            bending_name = f'bending_joint_{i}'

            self.joint_names.extend([rotation_name, bending_name])
            self.joint_ids.extend([
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, rotation_name),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, bending_name)
            ])

        self.actuator_names = []
        self.actuator_ids = []

        for i in range(self.n_segments):
            rotation_motor = f'motor_rotation_{i}'
            bending_motor = f'motor_bending_{i}'

            self.actuator_names.extend([rotation_motor, bending_motor])
            self.actuator_ids.extend([
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, rotation_motor),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, bending_motor)
            ])

    def set_joint_velocities(self, velocities):
        """
        Set angular velocities for all joints.
        Works in kinematic mode (kinematic=True) and soft mode (stiff=False).

        Args:
            velocities: array or list with 2*n_segments velocity values
                       [rot_0, bend_0, rot_1, bend_1, ..., rot_n-1, bend_n-1]
        """
        if self.stiff and not self.kinematic:
            raise ValueError("Cannot set velocities in stiff mode. Use set_joint_positions() instead.")

        if len(velocities) != 2 * self.n_segments:
            raise ValueError(f"Expected {2 * self.n_segments} velocities, got {len(velocities)}")

        for i, vel in enumerate(velocities):
            self.data.ctrl[i] = vel

    def set_joint_positions(self, positions):
        """
        Set target angular positions for all joints (only for stiff=True).

        Args:
            positions: array or list with 2*n_segments position values in radians
                      [rot_0, bend_0, rot_1, bend_1, ..., rot_n-1, bend_n-1]
        """
        if not self.stiff:
            raise ValueError("set_joint_positions() works only in stiff mode. Use set_joint_velocities() instead.")

        if len(positions) != 2 * self.n_segments:
            raise ValueError(f"Expected {2 * self.n_segments} positions, got {len(positions)}")

        for i, pos in enumerate(positions):
            self.data.ctrl[i] = pos

    def get_joint_angles(self):
        """
        Return current angles of all joints.

        Returns:
            numpy array with 2*n_segments angle values in radians
            [rot_0, bend_0, rot_1, bend_1, ..., rot_n-1, bend_n-1]
        """
        angles = np.zeros(2 * self.n_segments)
        for i, joint_id in enumerate(self.joint_ids):
            qpos_addr = self.model.jnt_qposadr[joint_id]
            angles[i] = self.data.qpos[qpos_addr]
        return angles

    def get_end_effector_position(self):
        """
        Return current end effector position.

        Returns:
            numpy array [x, y, z]
        """
        ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'ee_site')
        return self.data.site_xpos[ee_site_id].copy()

    def get_end_effector_velocity(self):
        """
        Return current linear velocity of end effector in Cartesian space.
        Computes velocity using Jacobian.

        Returns:
            numpy array [vx, vy, vz]
        """
        ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, 'ee_site')
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jacp, jacr, ee_site_id)
        ee_velocity = jacp @ self.data.qvel
        return ee_velocity

    def get_target_position(self):
        if self.target is None:
            return None

        try:
            target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'target')
            mocap_id = self.model.body_mocapid[target_body_id]
            if mocap_id >= 0:
                return self.data.mocap_pos[mocap_id].copy()
        except:
            pass

        return np.array(self.target['position'])
    
    def add_old_target(self, position):
        """Add a faded marker at the old target position (cycles through pool)"""
        if self.old_target_pool_size < 1:
            return
        idx = self.old_target_count % self.old_target_pool_size
        body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, f'old_target_{idx}'
        )
        mocap_id = self.model.body_mocapid[body_id]
        if mocap_id >= 0:
            self.data.mocap_pos[mocap_id] = np.array(position)
        self.old_target_count += 1



    def set_target_position(self, position, leave_old=True):
        """
        Set new target position during simulation.

        Args:
            position: tuple or array (x, y, z) - new target position
        """
        if self.target is None:
            raise ValueError("Target not yet added. Use add_target() first.")
        if position == self.target['position']:
            return 

        position = np.array(position)
        old_position = np.array(self.target['position'])
        self.target['position'] = tuple(position)

        try:
            target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, 'target')
            mocap_id = self.model.body_mocapid[target_body_id]
            if leave_old:
                self.add_old_target(old_position)
            if mocap_id >= 0:
                self.data.mocap_pos[mocap_id] = position
        except Exception as e:
            print(f"Warning: Failed to update target position in MuJoCo: {e}")

    def step(self, n_steps=1):
        """
        Execute n simulation steps.

        Args:
            n_steps: number of simulation steps
        """
        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

    def step_realtime(self, start_time, n_steps=1):
        """
        Execute n simulation steps synchronized to real time.

        Args:
            n_steps: number of simulation steps
        """

        for _ in range(n_steps):
            mujoco.mj_step(self.model, self.data)

        expected_time = self.model.opt.timestep * n_steps
        elapsed = time.perf_counter() - start_time
        sleep_time = expected_time - elapsed

        if sleep_time > 0:
            time.sleep(sleep_time)

    def reset(self):
        """Reset simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)

    def save_xml(self, filename):
        """
        Save current scene to XML file.

        Args:
            filename: file path
        """
        xml_string = ET.tostring(self.xml_tree, encoding='unicode')
        with open(filename, 'w') as f:
            f.write(xml_string)
        print(f"Scene saved to {filename}")

    def get_model(self):
        """Return MuJoCo model."""
        return self.model

    def get_data(self):
        """Return MuJoCo data."""
        return self.data
