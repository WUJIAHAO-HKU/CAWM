"""Constrain a current visual cube pose against its known support plane.

The minimum allowed COM height depends on the predicted cube orientation.
Only fresh stereo-valid measurements with an admissible image reprojection
are corrected. Lifted poses are never pulled down to the support surface.
"""
from dataclasses import replace
from pathlib import Path
from types import MethodType
import hashlib,torch
from Mini.contact_physics_v1.native_model.physics import quaternion_matrix

def install(model,*,maximum_reprojection_px):
    if getattr(model,'_oriented_support_installed',False):raise RuntimeError('Use one observation installation')
    if not 0<maximum_reprojection_px<=10:raise ValueError('Use the declared stereo reprojection budget')
    original=model._observe_rgb
    receipt=dict(schema='qawm-current-visual-oriented-support-consistency-v2',records=[],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        maximum_reprojection_px=maximum_reprojection_px,current_dual_RGB_and_declared_geometry_only=True,
        pose_orientation_not_frozen=True,contact_labels_and_original_validity_not_promoted=True)
    def observe(self,o,previous=None,*,initial_velocity_is_known_zero=False):
        captured=[];encode=self.vision.encode
        def capture(rgb):
            value=encode(rgb);captured.append(value);return value
        self.vision.encode=capture
        try:raw=original(o,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        finally:self.vision.encode=encode
        state=raw.physical;position=state.object_position_m
        rotation=quaternion_matrix(state.object_quaternion_wxyz)
        extent=self.cfg.cube_half_side_m*rotation[:,2,:].abs().sum(-1)
        lower=o.support_plane_z_m[:,0]+extent
        corrected=torch.cat((position[:,:2],torch.maximum(position[:,2],lower)[:,None]),-1)
        inside=((position[:,:2]-o.support_center_xy_m).abs()+3**.5*self.cfg.cube_half_side_m<=o.support_half_width_m).all(-1)
        optical=torch.einsum('bvji,bvj->bvi',o.camera_to_world[:,:,:3,:3],corrected[:,None]-o.camera_to_world[:,:,:3,3])
        image=torch.einsum('bvij,bvj->bvi',o.intrinsic,optical)
        pixel=image[...,:2]/image[...,2:3].clamp_min(1e-12)
        error=(pixel-raw.keypoint_pixels[:,:,0]).norm(dim=-1)
        usable=raw.fresh_geometry_valid[:,0]&inside&(position[:,2]<lower)
        usable &=torch.isfinite(corrected).all(-1)&torch.isfinite(pixel).all((-1,-2))&(optical[...,2]>0).all(-1)
        usable &=(error<=maximum_reprojection_px).all(-1)&(pixel>=0).all((-1,-2))&(pixel<self.cfg.image_size).all((-1,-2))
        delta=corrected[:,2]-position[:,2]
        record=dict(correction_applied=usable.detach().cpu().tolist(),orientation_extent_m=extent.detach().cpu().tolist(),
            required_height_correction_m=delta.detach().cpu().tolist(),constrained_reprojection_px=error.detach().cpu().tolist(),
            original_fresh=raw.fresh_geometry_valid[:,0].detach().cpu().tolist(),known_support_footprint=inside.detach().cpu().tolist())
        receipt['records'].append(record)
        if not bool(usable.any()):return raw
        mask=usable[:,None];position=torch.where(mask,corrected,position)
        velocity=state.object_velocity_m_s
        if previous is not None:
            last=previous.object_last_measurement_position_m;age=previous.object_measurement_age_steps
            supported=mask&raw.velocity_valid&(age>=0)&previous.geometry_valid[:,:1]
            measured=(position-last)/((age+1).clamp_min(1).to(position.dtype)*self.cfg.dt_s)
            velocity=torch.where(supported,measured,velocity)
        state=replace(state,object_position_m=position,object_velocity_m_s=velocity)
        spatial=captured[-1][2]
        _,_,anchors=self._raw_graph(state,raw.object_confidence)
        nv=self.node_roi_project(self._roi_visual(spatial,anchors,o))
        ev=self.edge_roi_project(self._roi_visual(spatial,(anchors[:,:1]+anchors[:,1:])*.5,o))
        nv=torch.where(mask[:,:,None],nv,raw.node_visual);ev=torch.where(mask[:,:,None],ev,raw.edge_visual)
        nodes,edges=self._graph_visual(state,raw.object_confidence,nv,ev,raw.hidden)
        logits=self._events(raw.hidden,nodes,edges)
        gap,_,_=self.physics.gaps_and_normals(state)
        contact=logits[...,0].sigmoid()*torch.exp(-gap.abs()/self.cfg.contact_gate_m)*raw.object_confidence
        state=replace(state,contact_probability=torch.where(mask,contact,state.contact_probability))
        nodes,edges=self._graph_visual(state,raw.object_confidence,nv,ev,raw.hidden)
        last_position=torch.where(mask,position,raw.object_last_measurement_position_m)
        sigma=torch.nn.functional.softplus(self.uncertainty_head(torch.cat((raw.hidden,nodes[:,0]),-1)))*self.cfg.position_scale_m
        result=replace(raw,physical=state,graph_nodes=nodes,graph_edges=edges,node_visual=nv,edge_visual=ev,
            event_logits=logits,object_last_measurement_position_m=last_position,
            geometry_uncertainty_m=torch.where(mask,sigma,raw.geometry_uncertainty_m),
            predicted_visibility_logits=self.measurement_visibility_head(torch.cat((raw.hidden,nodes[:,0]),-1)))
        from world_prior_observer import _subset,_scatter
        # Preserve all original rows byte-for-byte unless their measured pose
        # actually received the accepted geometric correction.
        ids=usable.nonzero(as_tuple=False).flatten()
        return _scatter(raw,ids,_subset(result,ids))
    model._observe_rgb=MethodType(observe,model);model._oriented_support_installed=True
    return receipt
