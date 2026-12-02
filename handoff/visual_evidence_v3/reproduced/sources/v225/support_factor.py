"""Attach the causal, per-image support observation to the learned posterior."""
from dataclasses import replace
import types,numpy as np,torch
from scipy.spatial.transform import Rotation
from support_rgb import SupportObserver
def install(model):
    from full_model import align_cube_quaternion,_quaternion_yaw
    from continuous_position import attach_public_joint_positions
    native=model._observe_rgb;tracker=SupportObserver()
    def observe(self,o,previous=None,*,initial_velocity_is_known_zero=False):
        raw=native(o,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        imgs=o.rgb[0].detach().cpu().numpy().transpose(0,2,3,1)[...,::-1]
        s=tracker.step(imgs,o.intrinsic[0].detach().cpu().numpy(),o.camera_to_world[0].detach().cpu().numpy(),float(o.support_plane_z_m.flatten()[0]))
        self.last_support_factor=s
        if not s['valid']:return raw
        state=raw.physical
        pos=state.object_position_m.new_tensor([s['position_m']])
        quat=state.object_quaternion_wxyz.new_tensor([np.roll(Rotation.from_rotvec(s['rotation_vector']).as_quat(),1).tolist()])
        prior_q=previous.physical.object_quaternion_wxyz if previous is not None else state.object_quaternion_wxyz
        quat=align_cube_quaternion(quat,prior_q)
        vel=state.object_velocity_m_s
        has_prev=previous is not None and bool(previous.fresh_geometry_valid[0,0])
        if has_prev:vel=(pos-previous.physical.object_position_m)/self.cfg.dt_s
        if previous is None and initial_velocity_is_known_zero:vel=torch.zeros_like(vel)
        conf=torch.full_like(raw.object_confidence,float(np.exp(-.5*(s['free_error_px']/3.)**2)))
        cp=state.contact_probability.clone();cp[:,2]=s['score']
        state=replace(state,object_position_m=pos,object_velocity_m_s=vel,object_quaternion_wxyz=quat,
                      object_yaw_rad=_quaternion_yaw(quat),contact_probability=cp)
        state=attach_public_joint_positions(state,o.finger_joint_position_m)
        oldh=torch.zeros_like(raw.hidden) if previous is None else previous.hidden
        nodes,_=self._graph_visual(state,conf,raw.node_visual,raw.edge_visual,oldh)
        fused=self.fusion(torch.cat((raw.visual_features.flatten(1),nodes[:,0],self._robot_features(o)),1))
        h=self.posterior(torch.cat((fused,o.previous_action),-1),oldh)
        nodes,edges=self._graph_visual(state,conf,raw.node_visual,raw.edge_visual,h)
        logits=self._events(h,nodes,edges)
        gap,_,_=self.physics.gaps_and_normals(state)
        cp=logits[...,0].sigmoid()*torch.exp(-gap.abs()/self.cfg.contact_gate_m)*conf
        cp[:,2]=s['score']
        state=attach_public_joint_positions(replace(state,contact_probability=cp),o.finger_joint_position_m)
        nodes,edges=self._graph_visual(state,conf,raw.node_visual,raw.edge_visual,h)
        valid=raw.geometry_valid.clone();fresh=raw.fresh_geometry_valid.clone()
        valid[:,0]=True;fresh[:,0]=True
        return replace(raw,physical=state,hidden=h,graph_nodes=nodes,graph_edges=edges,event_logits=self._events(h,nodes,edges),
            object_confidence=conf,geometry_valid=valid,fresh_geometry_valid=fresh,
            velocity_valid=torch.full_like(raw.velocity_valid,has_prev or initial_velocity_is_known_zero),
            object_last_measurement_position_m=pos,object_measurement_age_steps=torch.zeros_like(raw.object_measurement_age_steps),
            object_last_measurement_quaternion_wxyz=quat,object_orientation_age_steps=torch.zeros_like(raw.object_orientation_age_steps))
    model._observe_rgb=types.MethodType(observe,model)
