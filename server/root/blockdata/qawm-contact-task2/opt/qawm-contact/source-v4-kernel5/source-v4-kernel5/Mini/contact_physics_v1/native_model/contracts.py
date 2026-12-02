"""Strict public observation contract and native cube constants."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass(frozen=True)
class NativeCubeModelConfig:
    image_size: int = 512
    keypoint_kernel_size: int = 1
    dt_s: float = 0.1
    cube_half_side_m: float = 25e-6
    cube_density_kg_m3: float = 7800.0
    max_translation_speed_m_s: float = 200e-6
    max_yaw_speed_rad_s: float = 0.1
    max_aperture_speed_m_s: float = 200e-6
    max_aperture_m: float = 0.95e-3
    finger_tip_radius_m: float = 2.5e-6
    table_friction: float = 0.6
    finger_friction: float = 0.6
    finger_max_force_n: float = 3e-6
    # Declared, uncalibrated gripper compliance and command-to-tip geometry.
    # A force limit alone must never be interpreted as an applied clamp load.
    finger_closure_stiffness_n_m: float = 0.02
    finger_command_tip_offset_m: float = 0.0
    gravity_m_s2: float = 9.81
    physics_max_substep_s: float = 0.01
    contact_solver_iterations: int = 16
    contact_normal_projection_iterations: int = 24
    contact_position_iterations: int = 8
    contact_skin_m: float = 1e-8
    adhesion_range_m: float = 0.5e-6
    finger_adhesion_peak_n: float = 4e-9
    table_adhesion_peak_n: float = 2e-9
    residual_delta_v_cap_m_s: float = 20e-6
    contact_gate_m: float = 2e-6
    position_scale_m: float = 1e-3
    velocity_scale_m_s: float = 200e-6
    planning_horizon: int = 10
    planning_candidates: int = 128
    planning_iterations: int = 2
    geometry_confidence_gate: float = 0.5

    @property
    def mass_kg(self):
        return (2 * self.cube_half_side_m) ** 3 * self.cube_density_kg_m3

    def validate(self):
        if self.keypoint_kernel_size not in (1, 5):
            raise ValueError("Keypoint head kernel must be 1 or the controlled 5x5 variant")
        if self.image_size < 32 or self.dt_s <= 0 or self.cube_half_side_m <= 0 or self.mass_kg <= 0:
            raise ValueError("Invalid image size, timestep or cube physics")
        if min(self.planning_horizon, self.planning_candidates, self.planning_iterations) < 1:
            raise ValueError("Planning dimensions must be positive")
        if (self.physics_max_substep_s <= 0 or self.contact_solver_iterations < 1
                or self.contact_normal_projection_iterations < 1
                or self.contact_position_iterations < 1 or self.contact_skin_m < 0
                or min(self.table_friction, self.finger_friction, self.gravity_m_s2,
                       self.finger_max_force_n, self.finger_closure_stiffness_n_m, self.adhesion_range_m,
                       self.finger_adhesion_peak_n, self.table_adhesion_peak_n) < 0):
            raise ValueError("Invalid contact integration or material prior")
        return self

@dataclass
class PublicObservation:
    rgb: Tensor
    intrinsic: Tensor
    camera_to_world: Tensor
    finger_tip_m: Tensor
    hand_position_m: Tensor
    hand_yaw_rad: Tensor
    joint_position_rad: Tensor
    joint_velocity_rad_s: Tensor
    finger_joint_position_m: Tensor
    finger_joint_velocity_m_s: Tensor
    commanded_position_m: Tensor
    commanded_yaw_rad: Tensor
    commanded_aperture_m: Tensor
    previous_action: Tensor
    support_plane_z_m: Tensor
    support_center_xy_m: Tensor
    support_half_width_m: Tensor
    tabletop_plane_z_m: Tensor
    time_remaining: Tensor

    @classmethod
    def from_dict(cls, raw: dict, image_size: int = 512):
        allowed = set(cls.__dataclass_fields__)
        extra, missing = set(raw)-allowed, allowed-set(raw)
        if extra or missing:
            raise ValueError(f"Public observation key mismatch; forbidden={sorted(extra)}, missing={sorted(missing)}")
        obj = cls(**raw)
        shapes = dict(rgb=(2,3,image_size,image_size), intrinsic=(2,3,3),
            camera_to_world=(2,4,4), finger_tip_m=(2,3), hand_position_m=(3,),
            hand_yaw_rad=(1,), joint_position_rad=(7,), joint_velocity_rad_s=(7,),
            finger_joint_position_m=(2,), finger_joint_velocity_m_s=(2,),
            commanded_position_m=(3,), commanded_yaw_rad=(1,),
            commanded_aperture_m=(1,), previous_action=(5,),
            support_plane_z_m=(1,), support_center_xy_m=(2,), support_half_width_m=(1,),
            tabletop_plane_z_m=(1,), time_remaining=(1,))
        if obj.rgb.dtype != torch.uint8:
            raise ValueError("RGB must be uint8 camera data")
        batch = obj.rgb.shape[0]
        for name, trailing in shapes.items():
            value = getattr(obj, name)
            if not isinstance(value, Tensor) or value.shape != (batch, *trailing):
                raise ValueError(f"{name} must have shape [B,{','.join(map(str,trailing))}]")
            if name != "rgb" and (not value.is_floating_point() or not torch.isfinite(value).all()):
                raise ValueError(f"{name} must be finite floating point")
        if (obj.previous_action.abs() > 1).any() or (obj.time_remaining < 0).any() or (obj.time_remaining > 1).any():
            raise ValueError("Action or remaining-time range invalid")
        return obj

    def to(self, device):
        return PublicObservation(**{name: getattr(self, name).to(device) for name in self.__dataclass_fields__})

