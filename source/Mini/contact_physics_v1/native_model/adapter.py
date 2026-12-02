"""RGB and declared robot-telemetry adapter for ArmBallEnv.

Does not call diagnostics(), inspect object state, read contact sensors, use
depth, or emit exact goal pose.  Scene geometry is fixed task calibration.
"""
from __future__ import annotations
import numpy as np
import torch
from .contracts import PublicObservation, NativeCubeModelConfig

def _camera_transform(eye, target):
    """World-from-optical transform: image right, image down, forward.

    ``eye`` and ``target`` are in public metres, not scaled simulator units.
    The fallback is for renderers exposing look-at poses; actual same-frame
    optical camera extrinsics supplied by the scene take precedence.
    """
    eye=np.asarray(eye,dtype=np.float64)
    z=np.asarray(target,dtype=np.float64)-eye
    length=np.linalg.norm(z)
    if not np.isfinite(length) or length<1e-12:
        raise ValueError("Camera eye and target must define a finite direction")
    z=z/length
    up=np.array([0.,0.,1.])
    if abs(float(z@up))>.999:
        up=np.array([0.,1.,0.])
    x=np.cross(z,up); x=x/np.linalg.norm(x)
    y=np.cross(z,x)
    transform=np.eye(4,dtype=np.float32)
    transform[:3,:3]=np.stack((x,y,z),1)
    transform[:3,3]=eye
    return transform

def _rotate_wxyz(q, vector):
    q=np.asarray(q,dtype=np.float64)
    length=np.linalg.norm(q)
    if not np.isfinite(length) or length<1e-12:
        raise ValueError("Robot quaternion is invalid")
    w,x,y,z=q/length
    axis=np.asarray([x,y,z],dtype=np.float64)
    return vector+2*w*np.cross(axis,vector)+2*np.cross(axis,np.cross(axis,vector))

class NativeArmObservationAdapter:
    """One adapter per episode; call after each real control step."""
    def __init__(self,config: NativeCubeModelConfig | None=None,episode_steps=300):
        self.cfg=(config or NativeCubeModelConfig()).validate()
        self.episode_steps=int(episode_steps)
        if self.episode_steps<1:
            raise ValueError("episode_steps must be positive")

    def observe(self,env):
        if env.cfg.object_shape!="cube":
            raise ValueError("Native cube model cannot ingest the sphere scene")
        if env.cfg.image_size!=self.cfg.image_size:
            raise ValueError("Camera image size differs from model contract")
        if abs(env.cfg.max_translation_speed_m_s-self.cfg.max_translation_speed_m_s)>1e-12:
            raise ValueError("Action scale differs from model contract")
        images=env.render()
        views=("fixed_detail","wrist")
        if hasattr(env,"_last_render_step") and env._last_render_step!=env.step_count:
            raise RuntimeError("Camera extrinsics must belong to the rendered control step")
        if not hasattr(env,"_last_camera_to_world_cv") and not hasattr(env,"_last_camera_view_poses"):
            raise RuntimeError("Scene must expose rendered camera view poses")
        if any(name not in images for name in views):
            raise RuntimeError("Both fixed_detail and wrist camera frames are required")
        if any(images[name].shape!=(self.cfg.image_size,self.cfg.image_size,3)
               or images[name].dtype!=np.uint8 for name in views):
            raise ValueError("Camera frames must be HWC uint8 RGB")
        rgb=np.stack([images[name].transpose(2,0,1) for name in views])
        intrinsic=np.stack([env.cameras[name].data.intrinsic_matrices[0].detach().cpu().numpy()
                            for name in views]).astype(np.float32)
        if hasattr(env,"_last_camera_to_world_cv"):
            c2w=np.stack([env._last_camera_to_world_cv[name] for name in views]).astype(np.float32)
        else:
            c2w=np.stack([_camera_transform(*env._last_camera_view_poses[name]) for name in views])
        rotation=c2w[:,:3,:3]
        if (c2w.shape!=(2,4,4) or not np.isfinite(c2w).all()
            or not np.allclose(rotation.transpose(0,2,1)@rotation,np.eye(3),atol=2e-4)
            or not np.allclose(np.linalg.det(rotation),1.,atol=2e-4)):
            raise ValueError("Rendered optical camera extrinsics must be right-handed rigid transforms")
        tips=[]
        for sign,idx in zip((1,-1),env.finger_body_ids):
            pos=env.robot.data.body_pos_w[0,idx].detach().cpu().numpy()/env.u
            quat=env.robot.data.body_quat_w[0,idx].detach().cpu().numpy()
            # Declared rigid finger geometry, computed only from robot telemetry.
            tips.append(pos+_rotate_wxyz(quat,np.array([0.,sign*2.5e-6,
                env.manifest["needles"]["finger_local_tip_z_m"]])))
        tips=np.asarray(tips,dtype=np.float32)
        hand=(env.robot.data.body_pos_w[0,env.hand_id].detach().cpu().numpy()/env.u).astype(np.float32)
        hand_q=env.robot.data.body_quat_w[0,env.hand_id].detach().cpu().numpy()
        hand_axis=_rotate_wxyz(hand_q,np.array([1.,0.,0.]))
        hand_yaw=float(np.arctan2(hand_axis[1],hand_axis[0]))
        q=env.robot.data.joint_pos[0,env.arm_ids].detach().cpu().numpy().astype(np.float32)
        qd=env.robot.data.joint_vel[0,env.arm_ids].detach().cpu().numpy().astype(np.float32)
        fq=(env.robot.data.joint_pos[0,env.finger_ids].detach().cpu().numpy()/env.u).astype(np.float32)
        fqd=(env.robot.data.joint_vel[0,env.finger_ids].detach().cpu().numpy()/env.u).astype(np.float32)
        support_center=np.asarray(env.support_manifest["center_m"][:2],dtype=np.float32)
        raw=dict(rgb=torch.from_numpy(rgb[None].copy()),
            intrinsic=torch.from_numpy(intrinsic[None]),
            camera_to_world=torch.from_numpy(c2w[None]),
            finger_tip_m=torch.from_numpy(tips[None]),
            hand_position_m=torch.from_numpy(hand[None]),
            hand_yaw_rad=torch.tensor([[hand_yaw]],dtype=torch.float32),
            joint_position_rad=torch.from_numpy(q[None]),
            joint_velocity_rad_s=torch.from_numpy(qd[None]),
            finger_joint_position_m=torch.from_numpy(fq[None]),
            finger_joint_velocity_m_s=torch.from_numpy(fqd[None]),
            commanded_position_m=torch.as_tensor(env.commanded_position_m[None],dtype=torch.float32),
            commanded_yaw_rad=torch.tensor([[env.commanded_yaw]],dtype=torch.float32),
            commanded_aperture_m=torch.tensor([[env.commanded_aperture_m]],dtype=torch.float32),
            previous_action=torch.as_tensor(env.last_executed_action[None],dtype=torch.float32),
            support_plane_z_m=torch.tensor([[env.support_top_z_m]],dtype=torch.float32),
            support_center_xy_m=torch.from_numpy(support_center[None]),
            support_half_width_m=torch.tensor([[env.cfg.support_cube_size_m/2]],dtype=torch.float32),
            tabletop_plane_z_m=torch.tensor([[env.tabletop_z_m]],dtype=torch.float32),
            time_remaining=torch.tensor([[max(0.,1.-env.step_count/self.episode_steps)]],dtype=torch.float32))
        return PublicObservation.from_dict(raw,self.cfg.image_size)

