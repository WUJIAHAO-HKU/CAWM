"""Private phase-aligned pose/geometry/contact snapshots. Never observer inputs."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

class PhaseGeometryQA:
    def __init__(self,env,cad_path,geometry_module):
        from contact_physics_v1.native_model.contracts import NativeCubeModelConfig
        self.env=env;self.model=geometry_module.CADNeedleCubePhysics(NativeCubeModelConfig(cube_half_side_m=env.cfg.ball_radius_m),cad_path);self.cad=json.loads(Path(cad_path).read_text());self.max_contacts={'finger':0,'support':0}

    def snapshot(self,label):
        from contact_physics_v1.operating_envelope import _rotation
        from contact_physics_v1.exploration_curricula import triangle_box_audit
        env=self.env;p=(env.ball.data.root_pos_w[0]/env.u).cpu().numpy().copy();q=env.ball.data.root_quat_w[0].cpu().numpy().copy();contact=env.finger_contact_diagnostic();origins=np.asarray(contact['finger_body_positions_m']);quats=np.asarray(contact['finger_body_quaternions_wxyz']);rot=np.stack([_rotation(x) for x in quats]);tips=np.stack([origins[i]+rot[i]@self.model.cad.datums[i] for i in range(2)])
        state=SimpleNamespace(object_position_m=torch.tensor(p[None],dtype=torch.float64,device='cpu'),object_quaternion_wxyz=torch.tensor(q[None],dtype=torch.float64,device='cpu'),finger_tip_m=torch.tensor(tips[None],dtype=torch.float64,device='cpu'),finger_rotation_m=torch.tensor(rot[None],dtype=torch.float64,device='cpu'))
        with torch.no_grad():gap,_,_=self.model._finger_contact(state)
        original=[];Rq=_rotation(q)
        for mesh in self.cad['colliders']:
            finger=0 if mesh['body_path'].endswith('panda_leftfinger') else 1;v=np.asarray(mesh['local_vertices_m'])@rot[finger].T+origins[finger];local=(v-p)@Rq;result=triangle_box_audit(local[np.asarray(mesh['triangles'])]*1e6,env.cfg.ball_radius_m*1e6);original.append(dict(path=mesh['collider_path'],clear=result['clear'],intersecting_triangles=result['intersecting_triangles'],center_inside=result['object_center_inside_collider']))
        native=[]
        for edge in contact['contacts']:
            seps=np.asarray(edge['separation_m'],dtype=float).reshape(-1);index=int(seps.argmin()) if len(seps) else None;native.append(dict(count=int(edge['count']),minimum_separation_m=None if index is None else float(seps[index]),minimum_point_m=None if index is None else edge['point_m'][index],minimum_normal=None if index is None else edge['normal'][index],summed_force_n=edge['summed_force_N'],torque_about_object_com_nm=edge['torque_about_com_Nm']))
        extent=env.cfg.ball_radius_m*np.abs(Rq[2]).sum();support_gap=float(p[2]-env.support_top_z_m-extent);support=env.support_manifest;footprint=env.cfg.ball_radius_m*np.abs(Rq[:2]).sum(1);inside=bool(np.all(np.abs(p[:2]-np.asarray(support['center_m'])[:2])+footprint<=support['size_m']/2))
        return dict(phase=label,episode_id=env.episode_id,completed_physics_calls=env.physics_ticks,time_since_reset_s=env.physics_ticks*env.cfg.dt,actual_post_state_for_completed_calls=dict(object_position_m=p.tolist(),object_quaternion_wxyz=q.tolist(),object_velocity_m_s=(env.ball.data.root_lin_vel_w[0]/env.u).cpu().tolist(),object_omega_rad_s=env.ball.data.root_ang_vel_w[0].cpu().tolist(),finger_body_positions_m=origins.tolist(),finger_body_quaternions_wxyz=quats.tolist(),finger_joint_position_m=(env.robot.data.joint_pos[0,env.finger_ids]/env.u).cpu().tolist(),finger_joint_velocity_m_s=(env.robot.data.joint_vel[0,env.finger_ids]/env.u).cpu().tolist()),servo_command=dict(position_m=env.commanded_position_m.tolist(),aperture_m=env.commanded_aperture_m,yaw_rad=env.commanded_yaw),native_contact_samples=native,native_generation_phase='Backend contact-generation phase is not exposed; label records whether sampled before or after this exact _physics_tick call, not asserted contemporaneous narrowphase pose',actual_outer_CAD_gap_m=gap.numpy()[0].tolist(),original_mesh_surface_intersection=original,support_plane_gap_m=support_gap,object_fully_inside_support_footprint=inside)
