"""The same public sensor/calibration boundary as QAWM-Contact, without pose truth."""
from __future__ import annotations
import torch
from ..native_model.contracts import PublicObservation,NativeCubeModelConfig

STATE_DIM=96
CAMERA_ORDER=("fixed_detail","wrist")
TASK="Pick up the cube, place it on the marked target, and withdraw the tool."


def encode_observation(raw: PublicObservation | dict,cfg: NativeCubeModelConfig | None=None):
    """Return raw RGB512 and a fixed 96D serialization of allowed input only.

    No RGB-derived object/goal estimate is added.  Metres and velocities use
    declared scales; camera rotation/intrinsic calibration is included explicitly.
    Train-only statistics may normalize this vector subsequently.
    """
    cfg=cfg or NativeCubeModelConfig()
    raw=raw.__dict__ if isinstance(raw,PublicObservation) else raw
    o=PublicObservation.from_dict(raw,cfg.image_size)
    p,v=cfg.position_scale_m,cfg.velocity_scale_m_s
    fields=[o.finger_tip_m.flatten(1)/p,o.hand_position_m/p,o.hand_yaw_rad,
        o.joint_position_rad,o.joint_velocity_rad_s,o.finger_joint_position_m/p,
        o.finger_joint_velocity_m_s/v,o.commanded_position_m/p,o.commanded_yaw_rad,
        o.commanded_aperture_m/p,o.previous_action,o.support_plane_z_m/p,
        o.support_center_xy_m/p,o.support_half_width_m/p,o.tabletop_plane_z_m/p,o.time_remaining]
    k=o.intrinsic.clone()
    k[:,:,:2]/=cfg.image_size
    transform=o.camera_to_world.clone()
    transform[:,:,:3,3]/=p
    known=o.hand_yaw_rad.new_tensor([cfg.cube_half_side_m/p,cfg.cube_density_kg_m3/7800.])
    fields.extend((k.flatten(1),transform.flatten(1),known[None].expand(o.rgb.shape[0],-1)))
    state=torch.cat(fields,-1).float()
    if state.shape!=(o.rgb.shape[0],STATE_DIM) or not torch.isfinite(state).all():
        raise ValueError("Task-2 public baseline state must be finite [B,96]")
    return {"rgb":o.rgb,"state":state}


def shape_meta(image_size=512):
    return {"action":{"shape":[5]},"obs":{
        "fixed_rgb":{"shape":[3,image_size,image_size],"type":"rgb"},
        "wrist_rgb":{"shape":[3,image_size,image_size],"type":"rgb"},
        "qpos":{"shape":[STATE_DIM],"type":"low_dim"}}}


def dp_observation(rgb,state):
    """Input B,T,2,3,H,W raw uint8 cameras, B,T,96 state."""
    if rgb.ndim!=6 or rgb.shape[2:4]!=(2,3) or state.shape!=(*rgb.shape[:2],STATE_DIM):
        raise ValueError("Wrong Task-2 DP observation/history shape")
    return {"fixed_rgb":rgb[:,:,0].float()/255.,"wrist_rgb":rgb[:,:,1].float()/255.,"qpos":state}
