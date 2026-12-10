import inspect
import math
from copy import deepcopy
from time import perf_counter

import genesis as gs
import numpy as np
import torch
from genesis.engine.entities.rigid_entity import RigidEntity
from genesis.utils.geom import (
    inv_quat,
    transform_by_quat,
)
from tensordict import TensorDict

try:
    from .termination import body_contact_mask, sample_terrain_height, termination_masks
except ImportError:  # runner.py also imports this module as a script sibling.
    from termination import body_contact_mask, sample_terrain_height, termination_masks


class Go2WalkingEnv:
    def __init__(
        self,
        num_envs=1,
        device="cuda",
        show_viewer=True,
        use_terrain=False,
        episode_length_s=20.0,
        min_base_height=0.15,
        min_up_dot=0.2,
        reward_fn=None,
        terminate_on_torso_contact=False,
        collect_diagnostics=False,
        termination_grace_s=1.5,
        *,
        command_range: dict | None = None,
        lidar_config: dict,
        terrain_config: dict,
        robot_config: dict,
    ):
        """
        Args:
            num_envs: Number of parallel environments
            device: 'cuda' or 'cpu'
            show_viewer: Whether to show the visual viewer
            use_terrain: If True, uses complex terrain; if False, uses flat plane
            episode_length_s: Maximum episode length in seconds
            termination_grace_s: Seconds after each reset before failure termination
            min_base_height: Height below which the robot is considered fallen
            min_up_dot: Minimum dot(base_up, world_up) before considering the robot tipped
            command_range: Ranges for random commands. None keeps manually set commands.
            lidar_config: Complete LiDAR settings supplied by the runner.
            terrain_config: Terrain morph and spawn position supplied by the runner.
        """
        self.device = torch.device(device)
        self.num_envs = num_envs
        self.show_viewer = show_viewer
        self.use_terrain = use_terrain
        self.lidar_config = deepcopy(lidar_config)
        self.robot_config = deepcopy(robot_config)
        self.terrain_config = deepcopy(terrain_config)
        self.cfg = {
            "env": {
                "num_envs": num_envs,
                "use_terrain": use_terrain,
                "episode_length_s": episode_length_s,
            },
            "lidar": self.lidar_config,
            "terrain": self.terrain_config,
        }
        # Termination tolerances; loosen to avoid instant resets when touching down
        self.min_base_height = min_base_height
        self.min_up_dot = min_up_dot
        self.terminate_on_torso_contact = bool(terminate_on_torso_contact)
        self.collect_diagnostics = bool(collect_diagnostics)
        self.record_eval_video = False

        # Time and episode settings
        self.dt = 0.02  # 50Hz control frequency
        self.max_episode_length = math.ceil(episode_length_s / self.dt)
        self.termination_grace_steps = math.ceil(termination_grace_s / self.dt)

        # Robot configuration
        self.num_dof = 12  # 12 actuated joints (3 per leg)
        self.num_actions = 12
        # 48 = 3 base lin vel + 3 base ang vel + 3 projected gravity + 3 commands + 12 (dof pos) + 12 (dof vel) + 12 (actions) + 2 Headings sin, cos
        self.num_obs = 50  # Robot state observations
        self.num_lidar_obs = (
            self.lidar_config["num_horiz_rays"] * self.lidar_config["num_vert_layers"]
        )
        self.lidar_obs = torch.ones(
            (self.num_envs, self.num_lidar_obs + 1),
            device=self.device,
        )
        self.lidar_obs[:, -1] = 0.0  # No scan until the first simulation step.

        # Action and observation buffers
        self.actions = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device
        )
        self.last_actions = torch.zeros_like(self.actions)
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device)
        self.target_dof_pos = torch.zeros(
            (self.num_envs, self.num_actions), device=self.device
        )
        self._gravity_vec = torch.tensor([0.0, 0.0, -1.0], device=self.device).repeat(
            self.num_envs, 1
        )
        self._up_vec = torch.tensor([0.0, 0.0, 1.0], device=self.device).repeat(
            self.num_envs, 1
        )

        self._forward_vec = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        self._forward_vec[:, 0] = 1.0

        # Episode tracking
        self.episode_length_buf = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )
        self.reset_buf = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)

        # Reward tracking
        self.rew_buf = torch.zeros(self.num_envs, device=self.device)
        self.episode_sums = {}

        # Command targets (linear and angular velocities)
        self.commands = torch.zeros((self.num_envs, 3), device=self.device)
        self.command_range = command_range
        self.command_steps_left = torch.zeros(
            self.num_envs, device=self.device, dtype=torch.long
        )

        # Default joint positions (standing pose)
        self.default_dof_pos = torch.tensor(
            [
                0.0,
                0.8,
                -1.5,  # FL: hip, thigh, calf
                0.0,
                0.8,
                -1.5,  # FR
                0.0,
                1.0,
                -1.5,  # RL
                0.0,
                1.0,
                -1.5,  # RR
            ],
            device=self.device,
        )
        self.default_dof_pos = self.default_dof_pos.unsqueeze(0).repeat(
            self.num_envs, 1
        )

        # PD controller gains
        self.kp = 20.0
        self.kd = 1.0  # 0.5

        self.reward_fn = (
            reward_fn
            if reward_fn is not None
            else lambda obs, actions, info: torch.zeros(
                self.num_envs, device=self.device
            )
        )

        # Camera follow offsets relative to the tracked robot body.
        self._camera_follow_offset = np.array([3.0, 3.0, 2.0], dtype=np.float32)
        self._camera_lookat_offset = np.array([0.0, 0.0, 0.5], dtype=np.float32)

        # Initialize the simulation
        self._create_scene()
        self._add_terrain()
        self._add_obstacles()
        self._add_robot()
        self._add_lidar()

        self.camera = self.scene.add_camera(
            pos=(3.0, 3.0, 2.0),
            lookat=(0.0, 0.0, 0.5),
            fov=45,
            GUI=False,
            res=(720, 720),
        )

        self.scene.build(n_envs=num_envs)
        self._setup_robot()
        self._initialize_buffers()

    def get_camera(self):
        self._update_follow_camera()
        _rgb, _depth, _segmentation, _normal = self.camera.render(
            depth=True, segmentation=True, normal=True
        )
        return self.camera

    def _update_follow_camera(self):
        """Keep the camera centered on env 0 robot with fixed relative offsets."""
        if not hasattr(self, "camera") or not hasattr(self, "base_pos"):
            return

        robot_pos = self.base_pos[0].detach().cpu().numpy()
        self.camera.set_pose(
            pos=robot_pos + self._camera_follow_offset,
            lookat=robot_pos + self._camera_lookat_offset,
        )

    def _create_scene(self):
        """Create the Genesis simulation scene"""
        viewer_kwargs = {
            "camera_pos": (3.0, 3.0, 2.0),
            "camera_lookat": (0.0, 0.0, 0.5),
            "camera_fov": 40,
        }
        if "refresh_rate" in inspect.signature(gs.options.ViewerOptions).parameters:
            viewer_kwargs["refresh_rate"] = int(1 / self.dt)
        else:
            viewer_kwargs["max_FPS"] = int(1 / self.dt)

        # dt wird nicht in RigidOptions gesetzt, da Genesis 1.4+ dt=0.02 sonst als
        # 1 Substep interpretiert und mit SimOptions(dt=0.02, substeps=2) kollidiert.
        rigid_kwargs = {
            "constraint_solver": gs.constraint_solver.Newton,
            "enable_collision": True,
            "enable_joint_limit": True,
            "enable_self_collision": False,
        }

        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt,
                substeps=2,
            ),
            viewer_options=gs.options.ViewerOptions(**viewer_kwargs),
            vis_options=gs.options.VisOptions(
                rendered_envs_idx=[0],
            ),
            rigid_options=gs.options.RigidOptions(**rigid_kwargs),
            show_viewer=self.show_viewer,
        )
    def _add_obstacles(self):
        spawn_x, spawn_y, _ = map(float, self.terrain_config["spawn_position"])

        self.obstacles = [
            self.scene.add_entity(
                gs.morphs.Box(
                    pos=(spawn_x + 2.0, spawn_y, 0.35),
                    size=(0.45, 0.70, 0.70),  # Länge, Breite, Höhe in Metern
                    fixed=True,
                    collision=True,
                )
            )
        ]
    def _add_terrain(self):
        """Add terrain (flat plane or complex terrain)"""
        if self.use_terrain:
            morph = dict(self.terrain_config["morph"])
            # Saved YAML configurations represent these Genesis tuple fields as lists.
            for key in ("n_subterrains", "subterrain_size"):
                if isinstance(morph.get(key), list):
                    morph[key] = tuple(morph[key])
            self.terrain = self.scene.add_entity(gs.morphs.Terrain(**morph))

            self.base_init_pos = torch.tensor(
                self.terrain_config["spawn_position"],
                device=self.device,
            )
        else:
            # Simple flat plane
            self.plane = self.scene.add_entity(gs.morphs.Plane())
            # Slightly lower spawn height to reduce nose-first resets on flat ground.
            self.base_init_pos = torch.tensor([0.0, 0.0, 0.36], device=self.device)

    def _add_robot(self):
        """Add the Go2 robot to the scene"""
        self.base_init_quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device)

        self.robot: RigidEntity = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                links_to_keep=[
                    "FL_foot",
                    "FR_foot",
                    "RL_foot",
                    "RR_foot",
                    "Head_upper",
                    "Head_lower",
                ],
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
            ),
        )

    def _add_lidar(self):
        """Mount the configured front-facing LiDAR before building the scene."""
        cfg = self.lidar_config
        base_link = self.robot.get_link("base")
        link_idx_local = (
            int(base_link.idx_local)
            if getattr(base_link, "idx_local", None) is not None
            else int(base_link.idx - self.robot.link_start)
        )

        self.lidar = self.scene.add_sensor(
            gs.sensors.Lidar(
                entity_idx=self.robot.idx,
                link_idx_local=link_idx_local,
                pos_offset=tuple(cfg["lidar_offset"]),
                # Genesis uses degrees; positive Y rotation points +X down.
                euler_offset=(0.0, cfg["sensor_pitch_deg"], 0.0),
                pattern=gs.sensors.SphericalPattern(
                    fov=(cfg["fov_horiz_deg"], cfg["fov_vert_span_deg"]),
                    n_points=(cfg["num_horiz_rays"], cfg["num_vert_layers"]),
                ),
                min_range=cfg["min_range"],
                max_range=cfg["max_range"],
                return_world_frame=False,
                return_points=cfg.get("return_points", True),
                draw_debug=cfg["draw_debug"],
            )
        )

    def _setup_robot(self):
        """Configure robot motors and properties"""
        # Get all dof names
        self.dof_names = [
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
        ]

        # Map dof names to local indices expected by Genesis
        self.dof_indices = []
        for name in self.dof_names:
            joint = self.robot.get_joint(name)
            idx_local = joint.dofs_idx_local
            if isinstance(idx_local, (list, tuple)) and len(idx_local) == 1:
                self.dof_indices.append(int(idx_local[0]))
            else:
                raise RuntimeError(
                    f"Unexpected dof index format for joint {name}: {idx_local}"
                )

        # Configure motors for each joint
        for dof_idx in self.dof_indices:
            self.robot.set_dofs_kp([self.kp], [dof_idx])
            self.robot.set_dofs_kv([self.kd], [dof_idx])
            # Force range expects tensors sized like the provided indices
            self.robot.set_dofs_force_range([-23.7], [23.7], [dof_idx])

        # Get foot link names
        self.foot_links = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        # Cache local indices for foot links (contact force tensor is ordered by local link index)
        self.foot_link_indices = []
        for name in self.foot_links:
            link = self.robot.get_link(name)
            if link is None:
                raise RuntimeError(f"Foot link {name} not found in URDF.")
            self.foot_link_indices.append(int(link.idx - self.robot.link_start))

        # Retain the fixed head links and include them in body termination:
        # nose contact must terminate even when the base itself is clear.
        self.torso_link_indices = []
        for name in ("base", "Head_upper", "Head_lower"):
            link = self.robot.get_link(name)
            if link is None:
                raise RuntimeError(f"Go2 body link '{name}' not found in URDF.")
            self.torso_link_indices.append(int(link.idx - self.robot.link_start))
        self.link_names = [None] * len(self.robot.links)
        for link in self.robot.links:
            self.link_names[int(link.idx - self.robot.link_start)] = link.name

    def _initialize_buffers(self):
        """Initialize state buffers after scene is built"""
        # Joint state buffers
        self.dof_pos = torch.zeros((self.num_envs, self.num_dof), device=self.device)
        self.dof_vel = torch.zeros((self.num_envs, self.num_dof), device=self.device)

        # Base state buffers
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device)
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device)
        self.base_height_above_terrain = torch.zeros(self.num_envs, device=self.device)
        if self.use_terrain:
            if getattr(self.terrain, "terrain_hf", None) is not None:
                # Genesis exposes terrain_hf with the vertical scale already applied.
                height_field = self.terrain.terrain_hf
                h_scale = float(self.terrain.terrain_scale[0])
                height_to_meters = 1.0
            else:
                geom_meta = self.terrain.geoms[0].metadata
                height_field = geom_meta["height_field"]
                morph = self.terrain_config["morph"]
                h_scale = float(
                    geom_meta.get("horizontal_scale", morph["horizontal_scale"])
                )
                height_to_meters = float(
                    geom_meta.get("vertical_scale", morph["vertical_scale"])
                )
            self._terrain_heights_m = (
                torch.as_tensor(height_field, device=self.device, dtype=torch.float32)
                * height_to_meters
            )
            self._terrain_horizontal_scale = h_scale

        # Contact sensors
        self.foot_contacts = torch.zeros((self.num_envs, 4), device=self.device)

        # X_progress tracking
        self.prev_base_pos_x = self.base_pos[:, 0].clone()
        self.x_progress = torch.zeros(self.num_envs, device=self.device)

        # Contact force buffers
        self.foot_contacts = torch.zeros(
            (self.num_envs, 4),
            device=self.device,
        )

        # At least one contact of a non-foot link (e.g., body, leg links)
        self.undesired_body_contact = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        # number of undesired body contacts (non-foot links) per environment
        self.undesired_body_contact_count = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        self._foot_link_mask = None
        self.link_contacts = torch.zeros(
            (self.num_envs, len(self.link_names)), dtype=torch.bool, device=self.device
        )

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)

        self.episode_length_buf[env_ids] = 0
        self.reset_buf[env_ids] = False

        # Vectorized reset (Fixes the teleport bug)
        pos_batch = self.base_init_pos.expand(len(env_ids), -1)
        quat_batch = self.base_init_quat.expand(len(env_ids), -1)

        self.robot.set_pos(pos_batch, zero_velocity=True, envs_idx=env_ids)
        self.robot.set_quat(quat_batch, zero_velocity=True, envs_idx=env_ids)

        dof_noise = torch.empty_like(self.default_dof_pos[env_ids]).uniform_(-0.1, 0.1)
        self.robot.set_dofs_position(
            self.default_dof_pos[env_ids] + dof_noise,
            self.dof_indices,
            zero_velocity=True,
            envs_idx=env_ids,
        )

        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0
        self.prev_base_pos_x[env_ids] = pos_batch[:, 0]
        self.x_progress[env_ids] = 0.0

        self.lidar_obs[env_ids, :-1] = 1.0
        self.lidar_obs[env_ids, -1] = 0.0

        if self.command_range is not None:
            self._sample_commands(env_ids)
        self._update_state()
        self._compute_observations()

        return self.obs_buf

    def get_observations(self):
        
        return TensorDict(
            {
                "policy": self.obs_buf.clone(),
                "proprioception": torch.cat(
                    (self.obs_buf[:, 3:9], self.obs_buf[:, 12:48]), dim=-1
                ),
                "command": self.commands.clone(),
                "lidar": self.lidar_obs.clone(),
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def _synchronize_timing_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _step_scene_with_timing(self) -> dict[str, float]:
        # Genesis updates the LiDAR inside Scene.step(), after the physics substeps.
        sensor_manager = self.scene.sim._sensor_manager
        sensor_step = sensor_manager.step
        timings = {}

        def timed_sensor_step():
            self._synchronize_timing_device()
            sensor_start = perf_counter()
            sensor_step()
            self._synchronize_timing_device()
            sensor_end = perf_counter()
            timings["physics_ms"] = (sensor_start - physics_start) * 1_000
            timings["lidar_ms"] = (sensor_end - sensor_start) * 1_000

        self._synchronize_timing_device()
        sensor_manager.step = timed_sensor_step
        try:
            physics_start = perf_counter()
            self.scene.step()
        finally:
            sensor_manager.step = sensor_step
        return timings

    def step(self, actions):
        """
        Step the environment forward.

        Args:
            actions: Tensor of shape (num_envs, num_actions) with target joint positions

        Returns:
            obs: Observations
            rewards: Rewards
            dones: Done flags
            info: Additional info dictionary
        """
        # Clip actions
        torch.clamp(
            actions,
            -self.robot_config.get("action_clip", 1.0),
            self.robot_config.get("action_clip", 1.0),
            out=self.actions,
        )

        # Apply actions to robot
        self.target_dof_pos.copy_(self.default_dof_pos)
        self.target_dof_pos.add_(
            self.actions, alpha=self.robot_config.get("alpha", 0.4)
        )  # Scale the action influence

        self.robot.control_dofs_position(self.target_dof_pos, self.dof_indices)
        step_timings = self._step_scene_with_timing()

        self._synchronize_timing_device()
        lidar_read_start = perf_counter()
        self._update_lidar_observations()
        self._synchronize_timing_device()
        state_start = perf_counter()
        self._update_state()
        self._synchronize_timing_device()
        state_end = perf_counter()
        step_timings["lidar_read_ms"] = (state_start - lidar_read_start) * 1_000
        step_timings["state_ms"] = (state_end - state_start) * 1_000
        # Compute observations and rewards
        self._compute_observations()
        rewards, lin_vel_x_rew = self._compute_rewards()

        # Update episode length
        self.episode_length_buf += 1
        time_outs = self.episode_length_buf >= self.max_episode_length
        terminated, reasons = self._check_termination()
        self.reset_buf = time_outs | terminated
        done_buf = self.reset_buf.clone()
        self.last_actions[:] = self.actions[:]

        # Vor dem Reset eine Kopie ziehen
        time_outs_out = time_outs.clone()
        heading_error = self._compute_heading_error()

        heading_diag = {
            "heading_error_abs_mean": heading_error.abs().mean(),
            "heading_error_signed_mean": heading_error.mean(),
            "heading_error_abs_max": heading_error.abs().max(),
        }
        foot_diag = self._compute_foot_diagnostics()
        foot_diag.update(self._compute_undesired_body_contacts())
        foot_diag.update(reasons)
        foot_diag.update(heading_diag)

        diagnostics = None
        if self.collect_diagnostics:
            # Capture terminal state before reset() overwrites position and contacts.
            diagnostics = {
                "base_pos": self.base_pos.clone(),
                "base_quat": self.base_quat.clone(),
                "base_height_above_terrain": self.base_height_above_terrain.clone(),
                "base_lin_vel_local": self.base_lin_vel_base.clone(),
                "base_ang_vel": self.base_ang_vel.clone(),
                "base_ang_vel_local": self.base_ang_vel_base.clone(),
                "link_contacts": self.link_contacts.clone(),
                "x_progress": self.x_progress.clone(),
            }

        # Capture the final pose before an automatic reset replaces it.
        if self.record_eval_video:
            self._update_follow_camera()
            rgb, *_ = self.camera.render()
            if diagnostics is not None:
                diagnostics["camera_rgb"] = rgb
                diagnostics["lidar_scan"] = self.lidar_obs[:, :-1].clone()

        # Reward and diagnostics above belong to the command used for this action.
        # Publish changed commands only in the observations for the next action.
        if self.command_range is not None:
            self.command_steps_left -= 1
            due = (self.command_steps_left <= 0) & ~done_buf
            self._sample_commands(env_mask=due)

            # Nur die vom Kommando abhängigen Observations aktualisieren
            self.obs_buf[:, 9:12] = self.commands

            heading_error = self._compute_heading_error()
            self.heading_error = heading_error
            self.obs_buf[:, 48] = torch.sin(heading_error)
            self.obs_buf[:, 49] = torch.cos(heading_error)

        if done_buf.any():
            self.reset(done_buf.nonzero(as_tuple=False).flatten())

        extras = {
            "time_outs": time_outs_out.float(),
            "lin_vel_x_rew": lin_vel_x_rew,
            "foot_diag": foot_diag,
            "step_timings": step_timings,
        }
        if diagnostics is not None:
            extras["diagnostics"] = diagnostics
        return self.get_observations(), rewards, done_buf, extras

    def _update_state(self):
        """Refresh state buffers without device/alloc thrash."""
        base_pos = self.robot.get_pos(envs_idx=None)
        base_quat = self.robot.get_quat(envs_idx=None)
        base_vel = self.robot.get_vel(envs_idx=None)
        base_ang = self.robot.get_ang(envs_idx=None)
        dof_pos = self.robot.get_dofs_position(self.dof_indices, envs_idx=None)
        dof_vel = self.robot.get_dofs_velocity(self.dof_indices, envs_idx=None)
        contact_forces = self.robot.get_links_net_contact_force(envs_idx=None)

        # Helper to normalize array/tensor to torch on self.device
        def to_torch(x):
            if isinstance(x, torch.Tensor):
                return x.to(self.device, non_blocking=True)
            return torch.as_tensor(x, device=self.device)

        base_pos_t = to_torch(base_pos)
        base_quat_t = to_torch(base_quat)

        base_vel_t = to_torch(base_vel)
        base_ang_t = to_torch(base_ang)
        dof_pos_t = to_torch(dof_pos)
        dof_vel_t = to_torch(dof_vel)

        self.base_pos.copy_(base_pos_t)

        if self.use_terrain:
            ground_z = sample_terrain_height(
                self._terrain_heights_m,
                self.base_pos[:, :2],
                self._terrain_horizontal_scale,
            )
            self.base_height_above_terrain.copy_(self.base_pos[:, 2] - ground_z)
        else:
            self.base_height_above_terrain.copy_(self.base_pos[:, 2])
        self.x_progress = (self.base_pos[:, 0] - self.prev_base_pos_x) / self.dt
        self.prev_base_pos_x.copy_(self.base_pos[:, 0])
        self.base_quat.copy_(base_quat_t)
        quat_norm = self.base_quat.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        self.base_quat = self.base_quat / quat_norm
        self.base_lin_vel.copy_(base_vel_t)
        self.base_ang_vel.copy_(base_ang_t)
        self.dof_pos.copy_(dof_pos_t)
        self.dof_vel.copy_(dof_vel_t)

        if contact_forces is None or (
            hasattr(contact_forces, "numel") and contact_forces.numel() == 0
        ):
            self.foot_contacts.zero_()
            self.link_contacts.zero_()
            self.undesired_body_contact.zero_()
            self.undesired_body_contact_count.zero_()

        else:
            cf = to_torch(contact_forces)

            # [num_envs, num_links]
            contact_mask = cf.norm(dim=-1) > 1.0
            self.link_contacts.copy_(contact_mask)

            # --------------------------------------------------
            # Foot mask nur EINMAL erzeugen
            # --------------------------------------------------
            if (
                self._foot_link_mask is None
                or self._foot_link_mask.shape[0] != cf.shape[1]
            ):
                self._foot_link_mask = torch.zeros(
                    cf.shape[1],
                    dtype=torch.bool,
                    device=self.device,
                )

                for link_idx in self.foot_link_indices:
                    if 0 <= link_idx < cf.shape[1]:
                        self._foot_link_mask[link_idx] = True

            # --------------------------------------------------
            # Foot contacts
            # --------------------------------------------------
            for j, link_idx in enumerate(self.foot_link_indices):
                if link_idx < cf.shape[1]:
                    self.foot_contacts[:, j].copy_(contact_mask[:, link_idx].float())
                else:
                    self.foot_contacts[:, j].zero_()

            # --------------------------------------------------
            # Alle Kontakte außer Füße
            # --------------------------------------------------
            undesired_mask = contact_mask & ~self._foot_link_mask.unsqueeze(0)

            # Binär pro Environment:
            # hat irgendein Körperteil außer den Füßen Kontakt?
            self.undesired_body_contact.copy_(undesired_mask.any(dim=1).float())

            # Optional fürs Logging:
            # wie viele Nicht-Fuß-Links haben gleichzeitig Kontakt?
            self.undesired_body_contact_count.copy_(undesired_mask.sum(dim=1).float())

    def _update_lidar_observations(self):
        max_range = self.lidar_config["max_range"]

        distances = self.lidar.read().distances
        if isinstance(distances, torch.Tensor):
            distances = distances.to(
                self.device, dtype=torch.float32, non_blocking=True
            )
        else:
            distances = torch.as_tensor(
                distances, device=self.device, dtype=torch.float32
            )
        distances = distances.reshape(self.num_envs, self.num_lidar_obs)

        distances = torch.nan_to_num(
            distances,
            nan=max_range,
            posinf=max_range,
            neginf=max_range,
        )

        self.lidar_obs[:, :-1].copy_(distances.clamp(0.0, max_range) / max_range)
        self.lidar_obs[:, -1] = 1.0

    def _compute_observations(self):
        """Compute observations from current state"""
        # Get projected gravity (orientation information)
        base_quat_inv = inv_quat(self.base_quat)
        proj_gravity = transform_by_quat(self._gravity_vec, base_quat_inv)

        # Compute velocity in base frame
        base_lin_vel_base = transform_by_quat(self.base_lin_vel, base_quat_inv)
        base_ang_vel_base = transform_by_quat(self.base_ang_vel, base_quat_inv)

        # Reuse these unscaled quantities in rewards, termination and snapshots.
        # Every state refresh is followed by this method, including reset().
        self.base_lin_vel_base = base_lin_vel_base
        self.base_ang_vel_base = base_ang_vel_base
        self.projected_gravity = proj_gravity
        self.yaw = self._compute_yaw()

        # Heading Error: sin and cos of heading error
        heading_error = self._compute_heading_error(yaw=self.yaw)
        self.heading_error = heading_error
        # self.commands[:, 2] = self._update_heading_yaw(heading_error)
        # Assemble observations in-place to avoid temporary cat allocations each step.
        self.obs_buf[:, 0:3] = base_lin_vel_base * 2.0
        self.obs_buf[:, 3:6] = base_ang_vel_base * 0.25
        self.obs_buf[:, 6:9] = proj_gravity
        self.obs_buf[:, 9:12] = self.commands  # * 2.0
        self.obs_buf[:, 12:24] = self.dof_pos - self.default_dof_pos
        self.obs_buf[:, 24:36] = self.dof_vel  # * 0.05
        self.obs_buf[:, 36:48] = self.actions
        self.obs_buf[:, 48] = torch.sin(heading_error)
        self.obs_buf[:, 49] = torch.cos(heading_error)

    def _compute_rewards(self):
        obs = self.obs_buf
        actions = self.actions
        orientation_error = 1.0 - transform_by_quat(self._up_vec, self.base_quat)[:, 2]
        info = {
            "base_lin_vel_base": self.base_lin_vel_base,
            "base_ang_vel_base": self.base_ang_vel_base,
            "base_vel": self.base_lin_vel,
            "base_ang_vel": self.base_ang_vel,
            "base_pos": self.base_pos,
            "base_init_pos": self.base_init_pos,
            "orientation_error": orientation_error,
            "foot_contacts": self.foot_contacts,
            "dof_pos": self.dof_pos,
            "dof_vel": self.dof_vel,
            "default_dof_pos": self.default_dof_pos,
            "commands": self.commands,
            "base_height": self.base_pos[:, 2],
            "last_actions": self.last_actions,
            "reset_buf": self.reset_buf,
            "episode_length_buf": self.episode_length_buf,
            "max_episode_length": self.max_episode_length,
            "x_progress": self.x_progress,
            "yaw": self.yaw,
            "projected_gravity": self.projected_gravity,
            "heading_error": self.heading_error,
            "undesired_body_contact": self.undesired_body_contact,
        }
        reward_out = self.reward_fn(obs, actions, info)
        lin_vel_x_rew = None
        if isinstance(reward_out, (tuple, list)):
            rewards = reward_out[0]
            if len(reward_out) > 1:
                lin_vel_x_rew = reward_out[1]
        else:
            rewards = reward_out

        if rewards.dim() > 1:
            rewards = rewards.squeeze(-1)

        if lin_vel_x_rew is None:
            lin_vel_x_rew = torch.zeros_like(rewards)
        elif isinstance(lin_vel_x_rew, torch.Tensor) and lin_vel_x_rew.dim() > 1:
            lin_vel_x_rew = lin_vel_x_rew.squeeze(-1)

        return rewards, lin_vel_x_rew

    def _check_termination(self):
        torso_contact = body_contact_mask(self.link_contacts, self.torso_link_indices)
        masks = termination_masks(
            projected_gravity=self.projected_gravity,
            base_height=self.base_height_above_terrain,
            min_base_height=self.min_base_height,
            episode_length=self.episode_length_buf,
            torso_contact=torso_contact,
            terminate_on_torso_contact=self.terminate_on_torso_contact,
            grace_steps=self.termination_grace_steps,
        )
        reasons = {
            "roll_termination_fraction": masks["roll"].float().mean(),
            "pitch_termination_fraction": masks["pitch"].float().mean(),
            "fall_termination_fraction": masks["fall"].float().mean(),
            "torso_contact_fraction": torso_contact.float().mean(),
            "torso_termination_fraction": masks["torso"].float().mean(),
        }
        return masks["done"], reasons

    def set_commands(self, lin_vel_x, lin_vel_y, ang_vel_yaw):
        """
        Set target velocities for all environments.

        Args:
            lin_vel_x: Forward velocity (m/s)
            lin_vel_y: Lateral velocity (m/s)
            ang_vel_yaw: Yaw angular velocity (rad/s)
        """
        self.commands[:, 0] = lin_vel_x
        self.commands[:, 1] = lin_vel_y
        self.commands[:, 2] = ang_vel_yaw

    def _set_camera(self):
        """Set camera positions and directions for recording"""
        # Elevated behind view (original)
        self._floating_camera_behind = self.scene.add_camera(
            pos=np.array([-1.5, 0.0, 5.0]),  # Behind and elevated
            lookat=np.array([0, 0, 0.1]),  # Looking at the robot
            fov=45,
            GUI=False,
            res=(720, 720),
        )

        # Side view for feet
        if self.eval:
            self._floating_camera_side = self.scene.add_camera(
                pos=np.array([0.0, -2.5, 1.5]),  # Side view: to the right and lower
                lookat=np.array([0, 0, 0.3]),  # Looking at robot's center/legs
                fov=45,
                GUI=False,
                res=(720, 720),
            )

    def _compute_foot_diagnostics(self):
        contacts = self.foot_contacts > 0.5

        fl = contacts[:, 0]
        fr = contacts[:, 1]
        rl = contacts[:, 2]
        rr = contacts[:, 3]

        front_both_air = ~fl & ~fr
        rear_both_air = ~rl & ~rr

        num_contacts = contacts.sum(dim=1)

        flight = num_contacts == 0
        all_four_contact = num_contacts == 4

        diagonal_support = (fl & rr & ~fr & ~rl) | (fr & rl & ~fl & ~rr)

        return {
            "front_both_air": front_both_air.float().mean(),
            "rear_both_air": rear_both_air.float().mean(),
            "flight": flight.float().mean(),
            "all_four_contact": all_four_contact.float().mean(),
            "diagonal_support": diagonal_support.float().mean(),
        }

    def _compute_undesired_body_contacts(self):
        return {
            "undesired_contact_count": self.undesired_body_contact_count.mean(),
            "undesired_contact_fraction": self.undesired_body_contact.mean(),
        }

    def _compute_yaw(self):
        """Return the actual base yaw, independent of the desired heading."""
        # Lokale +X-Achse des Roboters in Weltkoordinaten transformieren
        forward_world = transform_by_quat(
            self._forward_vec,
            self.base_quat,
        )

        # Aktuelle Yaw-/Heading-Richtung des Roboters
        return torch.atan2(
            forward_world[:, 1],
            forward_world[:, 0],
        )

    def _compute_heading_error(self, yaw=None):
        """Compute the heading error between the commanded direction and the actual yaw."""
        soll_richtung = torch.atan2(self.commands[:, 1], self.commands[:, 0])
        aktueller_yaw = self._compute_yaw() if yaw is None else yaw
        delta = soll_richtung - aktueller_yaw
        # Wrap the angle to [-pi, pi]
        heading_error = torch.atan2(torch.sin(delta), torch.cos(delta))
        return heading_error

    def _update_heading_yaw(self, heading_error=None):
        """Update the commanded heading based on the current heading error."""
        if (
            self.commands[:, 0].abs().max() < 1e-3
            and self.commands[:, 1].abs().max() < 1e-3
        ):
            # If the commanded linear velocity is near zero, don't adjust heading.
            return self.commands[:, 2]
        if heading_error is None:
            heading_error = self._compute_heading_error()
        # Adjust the commanded yaw to reduce the heading error
        heading_gain = 1.0  # Gain for heading correction
        max_yaw_rate = 1.0  # Maximum yaw rate (rad/s)

        yaw_rate_target = torch.clamp(
            heading_gain * heading_error,
            -max_yaw_rate,
            max_yaw_rate,
        )
        return yaw_rate_target

    def _sample_commands(self, env_ids=None, *, env_mask=None):
        """Sample commands and hold timers for IDs, a mask, or all environments.

        Reset passes IDs. Periodic resampling passes a full-size boolean mask,
        avoiding a GPU-to-CPU synchronization to determine its selected count.
        Timer bounds in command_range['steps'] follow torch.randint: [low, high).
        """

        if env_ids is not None and env_mask is not None:
            raise ValueError("Pass either env_ids or env_mask, not both.")
        if env_mask is not None and (
            env_mask.dtype != torch.bool or env_mask.shape != (self.num_envs,)
        ):
            raise ValueError("env_mask must be a boolean vector of length num_envs.")

        count = self.num_envs if env_ids is None else len(env_ids)

        choice = torch.rand(count, device=self.device)

        translate = choice < 0.85

        rotate = (choice >= 0.4) & (choice < 0.9)

        new_commands = torch.empty(
            (count, 3), device=self.device, dtype=self.commands.dtype
        )
        new_commands[:, 0].uniform_(
            self.command_range["lin_vel_x"][0], self.command_range["lin_vel_x"][1]
        )
        new_commands[:, 1].uniform_(*self.command_range["lin_vel_y"])
        new_commands[:, 2].uniform_(*self.command_range["ang_vel_yaw"])
        new_commands[:, 0] = torch.where(translate, new_commands[:, 0], 0.0)
        new_commands[:, 1] = 0.0
        new_commands[:, 2] = torch.where(rotate, new_commands[:, 2], 0.0)
        new_timers = torch.randint(
            *self.command_range.get("steps", (150, 251)),
            (count,),
            device=self.device,
            dtype=torch.long,
        )

        if env_mask is not None:
            self.commands.copy_(
                torch.where(env_mask[:, None], new_commands, self.commands)
            )
            self.command_steps_left.copy_(
                torch.where(env_mask, new_timers, self.command_steps_left)
            )
        else:
            selection = slice(None) if env_ids is None else env_ids
            self.commands[selection] = new_commands
            self.command_steps_left[selection] = new_timers
