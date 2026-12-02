"""Reject current RGB poses that intersect known robot CAD.

Rejected poses become missing measurements, using the existing physical belief
prior and its unchanged evidence/confidence lifetime. This operator does not
project an object to a target, invent contact labels, change physical validity
or promote a missing observation to a fresh one.
"""
from dataclasses import replace
from pathlib import Path
import hashlib,types
import torch

def install(model,*,tracker=None,negative_gap_tolerance_m=1e-7):
    if getattr(model,'_contact_consistent_RGB_installed',False):raise RuntimeError('Use a fresh observer')
    if negative_gap_tolerance_m!=1e-7:raise ValueError('Keep the existing native/CAD tolerance')
    original=model._observe_rgb
    # Capture the full model before MPPI installs candidate-only decorators.
    # A process-prior update may select two rows of a four-row RGB batch;
    # it does not evaluate a candidate bank or require its camera broadcast.
    original_observe=model.observe
    full_world_imagine=model.imagine
    def merge_predictions(values):
        from dataclasses import fields,is_dataclass
        first=values[0]
        if torch.is_tensor(first):return torch.cat(values,0)
        if is_dataclass(first):
            return type(first)(**{f.name:merge_predictions([getattr(v,f.name) for v in values]) for f in fields(first)})
        if isinstance(first,list):return [merge_predictions([v[i] for v in values]) for i in range(len(first))]
        if first is None and all(v is None for v in values):return None
        raise TypeError('Undeclared world-prior output field')
    def posterior_imagine(belief,actions,*args,**kwargs):
        # Only the selected missing-measurement H1 priors use microbatch1.
        # Candidate planning and the declared effective training batch do not.
        if len(actions)==1:return full_world_imagine(belief,actions,*args,**kwargs)
        from world_prior_observer import _subset
        predictions=[]
        for row in range(len(actions)):
            index=torch.tensor([row],device=actions.device,dtype=torch.long)
            predictions.append(full_world_imagine(_subset(belief,index),actions[row:row+1],*args,**kwargs))
        return merge_predictions(predictions)
    def posterior_observe(observation,previous=None,*,initial_velocity_is_known_zero=False):
        from world_prior_observer import _subset
        B=len(observation.rgb)
        def one(obs,old):
            planner_imagine=model.imagine
            model.imagine=posterior_imagine
            try:return original_observe(obs,old,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
            finally:model.imagine=planner_imagine
        if B==1:return one(observation,previous)
        if tracker is None or not hasattr(tracker,'trackers'):
            raise RuntimeError('Batched posterior requires explicit independent tracker rows')
        if previous is None:row_trackers=[None]*B
        else:
            if len(tracker.trackers)!=B:raise RuntimeError('Posterior history/tracker batch differs')
            row_trackers=list(tracker.trackers)
        predictions=[];row_records=[];tracking_records=[];velocity_audits=[];prior_audits=[]
        for row in range(B):
            index=torch.tensor([row],device=observation.rgb.device,dtype=torch.long)
            tracker.trackers=[] if previous is None else [row_trackers[row]]
            predictions.append(one(_subset(observation,index),None if previous is None else _subset(previous,index)))
            row_trackers[row]=tracker.trackers[0]
            row_records.append(receipt['records'][-1])
            tracking_records.append(tracker.records[-1])
            velocity_audits.append(dict(model.last_object_velocity_audit))
            prior_audits.append(dict(model.last_world_prior_observation_audit))
        tracker.trackers=row_trackers
        tracker.records.append(dict(batch=B,independent_rows=True,posterior_microbatch=1,rows=tracking_records))
        receipt['records'].append(dict(rejected_current_RGB_pose=[r['rejected_current_RGB_pose'][0] for r in row_records],
            estimated_CAD_gaps_m=[r['estimated_CAD_gaps_m'][0] for r in row_records],
            posterior_microbatch=1,effective_training_batch_unchanged=True,rows=row_records))
        # Audit tensors follow the same row ordering as the full belief.
        for name,rows in [('last_object_velocity_audit',velocity_audits),('last_world_prior_observation_audit',prior_audits)]:
            merged={}
            for key in rows[0]:
                values=[v[key] for v in rows]
                if torch.is_tensor(values[0]):merged[key]=torch.cat(values,0) if values[0].ndim else torch.stack(values)
                elif key in ['extra_full_control_rollouts','wall_s']:merged[key]=sum(values)
                elif all(v==values[0] for v in values):merged[key]=values[0]
                else:merged[key]=values
            setattr(model,name,merged)
        return merge_predictions(predictions)
    receipt=dict(schema='qawm-current-RGB-known-tool-CAD-rejection-candidate-v1',records=[],
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        posterior_full_H1_physics_microbatch=1,posterior_neural_microbatch=1,effective_training_batch_unchanged=True,
        negative_gap_tolerance_m=negative_gap_tolerance_m,
        current_RGB_and_declared_robot_geometry_only=True,neural_weights_or_modules_removed=False,
        original_stereo_visibility_and3px_gates_retained=True,confidence_lifetime_extended=False,
        object_pose_projected=False,contact_labels_or_validity_overridden=False,deployment_admitted=False)
    def observe(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        captured=[];encode=self.vision.encode
        def capture(rgb):
            result=encode(rgb);captured.append(result);return result
        self.vision.encode=capture
        try:raw=original(observation,previous,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
        finally:self.vision.encode=encode
        gaps,_,_=self.physics.gaps_and_normals(raw.physical)
        bad=raw.fresh_geometry_valid[:,:1]&((gaps < -negative_gap_tolerance_m).any(-1,keepdim=True)|~torch.isfinite(gaps).all(-1,keepdim=True))
        record=dict(rejected_current_RGB_pose=bad.detach().cpu().tolist(),estimated_CAD_gaps_m=gaps.detach().cpu().tolist(),
            previous_evidence_present=previous is not None,tracker_anchor_invalidated=False)
        receipt['records'].append(record)
        if not bool(bad.any()):return raw
        if tracker is not None:
            # A rejected foreground track must not keep carrying the finger
            # patch as the object. The next image is reacquired from RGB.
            if hasattr(tracker,'invalidate_rows'):tracker.invalidate_rows(bad[:,0])
            else:tracker.anchor=None
            record['tracker_anchor_invalidated']=True
        fresh=raw.fresh_geometry_valid.clone();fresh[:,:1]=fresh[:,:1]&~bad
        if previous is None:
            valid=raw.geometry_valid.clone();valid[:,:1]=valid[:,:1]&~bad
            return replace(raw,geometry_valid=valid,fresh_geometry_valid=fresh,
                velocity_valid=raw.velocity_valid&~bad,orientation_confidence=raw.orientation_confidence*~bad)
        mask=lambda new,old:torch.where(bad.reshape(len(bad),*([1]*(new.ndim-1))),new,old)
        # Same fallback values as a missing object measurement. The existing
        # outer world-prior operator performs the actual executed-action update.
        state=replace(raw.physical,
            object_position_m=mask(previous.physical.object_position_m,raw.physical.object_position_m),
            object_velocity_m_s=mask(previous.physical.object_velocity_m_s,raw.physical.object_velocity_m_s),
            object_quaternion_wxyz=mask(previous.physical.object_quaternion_wxyz,raw.physical.object_quaternion_wxyz),
            object_yaw_rad=mask(previous.physical.object_yaw_rad,raw.physical.object_yaw_rad),
            object_angular_velocity_rad_s=mask(previous.physical.object_angular_velocity_rad_s,raw.physical.object_angular_velocity_rad_s))
        confidence=mask(previous.object_confidence*.8,raw.object_confidence)
        spatial=captured[-1][2]
        nr,er,anchors=self._raw_graph(state,confidence)
        nv=self.node_roi_project(self._roi_visual(spatial,anchors,observation))
        ev=self.edge_roi_project(self._roi_visual(spatial,(anchors[:,:1]+anchors[:,1:])*.5,observation))
        nodes,edges=self.graph(nr,er,nv,ev,previous.hidden)
        fused=self.fusion(torch.cat((raw.visual_features,nodes[:,0],self._robot_features(observation)),1))
        hidden=self.posterior(torch.cat((fused,observation.previous_action),-1),previous.hidden)
        # Preserve the original current-image branch exactly on accepted rows.
        hidden=mask(hidden,raw.hidden);nv=mask(nv,raw.node_visual);ev=mask(ev,raw.edge_visual)
        nodes,edges=self._graph_visual(state,confidence,nv,ev,hidden)
        logits=self._events(hidden,nodes,edges)
        gap,_,_=self.physics.gaps_and_normals(state)
        state=replace(state,contact_probability=logits[...,0].sigmoid()*torch.exp(-gap.abs()/self.cfg.contact_gate_m)*confidence)
        nodes,edges=self._graph_visual(state,confidence,nv,ev,hidden)
        sigma=torch.nn.functional.softplus(self.uncertainty_head(torch.cat((hidden,nodes[:,0]),-1)))*self.cfg.position_scale_m
        validity=torch.cat((confidence,raw.goal_confidence),-1)>=self.cfg.geometry_confidence_gate
        last_age=previous.object_measurement_age_steps
        missing_age=torch.where(last_age>=0,last_age+1,last_age)
        q_age=previous.object_orientation_age_steps
        missing_q_age=torch.where(q_age>=0,q_age+1,q_age)
        result=replace(raw,physical=state,hidden=hidden,object_confidence=confidence,
            geometry_valid=validity,fresh_geometry_valid=fresh,velocity_valid=raw.velocity_valid&~bad,
            orientation_confidence=raw.orientation_confidence*~bad,node_visual=nv,edge_visual=ev,graph_nodes=nodes,graph_edges=edges,
            event_logits=logits,geometry_uncertainty_m=mask(sigma,raw.geometry_uncertainty_m),
            predicted_visibility_logits=mask(self.measurement_visibility_head(torch.cat((hidden,nodes[:,0]),-1)),raw.predicted_visibility_logits),
            object_last_measurement_position_m=mask(previous.object_last_measurement_position_m,raw.object_last_measurement_position_m),
            object_measurement_age_steps=mask(missing_age,raw.object_measurement_age_steps),
            object_last_measurement_quaternion_wxyz=mask(previous.object_last_measurement_quaternion_wxyz,raw.object_last_measurement_quaternion_wxyz),
            object_orientation_age_steps=mask(missing_q_age,raw.object_orientation_age_steps))
        from world_prior_observer import _subset,_scatter
        index=bad[:,0].nonzero(as_tuple=False).flatten()
        result=_scatter(raw,index,_subset(result,index))
        velocity_audit=dict(self.last_object_velocity_audit)
        velocity_audit.update(current_measurement=result.fresh_geometry_valid[:,:1],
            measurement_supported=velocity_audit['measurement_supported']&~bad,
            velocity_valid=result.velocity_valid,known_CAD_inconsistent_current_RGB_rejected=bad)
        self.last_object_velocity_audit=velocity_audit
        record.update(fresh_object_measurement_after_rejection=result.fresh_geometry_valid[:,:1].detach().cpu().tolist(),
            object_confidence_after_original_decay=result.object_confidence.detach().cpu().tolist(),
            actual_world_prior_still_required=True)
        return result
    model._observe_rgb=types.MethodType(observe,model);model._contact_consistent_RGB_installed=True
    model.observe=posterior_observe
    return receipt
