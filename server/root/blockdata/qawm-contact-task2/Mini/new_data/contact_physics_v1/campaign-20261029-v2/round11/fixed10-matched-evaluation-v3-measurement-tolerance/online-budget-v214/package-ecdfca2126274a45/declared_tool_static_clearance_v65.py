"""MPC collision constraint for declared needle CAD and calibrated static support.

The learned graph models object contacts. This separate robot feasibility
constraint excludes tool/support contact, which that graph does not simulate.
It never reads an object position, contact truth, reward or success flag.
"""
from pathlib import Path
import hashlib,sys
import numpy as np
import torch


class DeclaredToolStaticClearance:
    def __init__(self,cad,*,finger_bounds_m,contact_offset_m=2e-6,
                 tracking_guard_m=.5e-6,roundoff_m=20e-9):
        self.clearance=2*float(contact_offset_m)+float(tracking_guard_m)
        self.roundoff=float(roundoff_m)
        self.bounds=np.asarray(finger_bounds_m,dtype=float)
        if self.bounds.shape!=(2,2) or not np.all(self.bounds[:,1]>self.bounds[:,0]):
            raise ValueError('Two declared prismatic joint intervals required')
        seed=np.asarray([0.,-.785,0.,-2.356,0.,1.571,.785])
        base=cad.forward(seed,np.zeros(2));axes=[]
        for side,body in enumerate(cad.bodies):
            displaced=np.zeros(2);displaced[side]=1e-5
            moved=cad.forward(seed,displaced)
            axis=base[body][:3,:3].T@((moved[body][:3,3]-base[body][:3,3])/1e-5)
            if abs(np.linalg.norm(axis)-1)>1e-8:raise ValueError('Invalid declared prismatic axis')
            axes.append(axis)
        vertices=[];body_ids=[];names=[]
        for mesh in cad.colliders:
            side=cad.bodies.index(mesh['body_path'])
            vertices.append(np.asarray(mesh['local_vertices_m'],float)-cad.datums[side])
            body_ids.append(side);names.append(mesh['collider_path'])
        maximum=max(len(v) for v in vertices)
        self.vertices=np.stack([np.concatenate((v,np.repeat(v[:1],maximum-len(v),0)),0) for v in vertices])
        self.body_ids=body_ids;self.local_axes=np.stack(axes);self.names=names;self.cache={}

    def _constants(self,like):
        key=(str(like.device),str(like.dtype))
        if key not in self.cache:
            self.cache[key]=(like.new_tensor(self.vertices),like.new_tensor(self.local_axes),
                             like.new_tensor(self.bounds),torch.tensor(self.body_ids,device=like.device))
        return self.cache[key]

    def bounds_at_state(self,state):
        tips=state.finger_tip_m;vertices,axes,bounds,ids=self._constants(tips)
        rotation=state.finger_rotation_m[:,ids]
        world=torch.einsum('bmij,mvj->bmvi',rotation,vertices)+tips[:,ids,None]
        joint_axes=torch.einsum('bfij,fj->bfi',state.finger_rotation_m,axes)[:,ids]
        q=state.finger_joint_position_m[:,ids]
        lo=bounds[ids,0][None]-q;hi=bounds[ids,1][None]-q
        a=joint_axes*lo[...,None];b=joint_axes*hi[...,None]
        lower=world.amin(2)+torch.minimum(a,b)
        upper=world.amax(2)+torch.maximum(a,b)
        # A full prismatic interval is used for swept broad-phase checking.
        # Its small vertical component is retained rather than assumed zero.
        radius=(world[...,:2]-state.hand_position_m[:,None,None,:2]).norm(dim=-1).amax(2)
        radius=radius+(bounds[ids,1]-bounds[ids,0])[None]
        return lower,upper,radius

    def interval(self,start,end,observation,*,yaw_step_rad):
        lo0,hi0,r0=self.bounds_at_state(start);lo1,hi1,r1=self.bounds_at_state(end)
        batch=len(lo0)
        center=observation.support_center_xy_m.expand(batch,-1)
        half=observation.support_half_width_m.expand(batch,-1)
        top=observation.support_plane_z_m.expand(batch,-1)
        table=observation.tabletop_plane_z_m.expand(batch,-1)
        angle=yaw_step_rad.reshape(batch,1).abs()
        # Hand translation is linear and the declared action has yaw only.
        # Pad the endpoint hull by a bound on the yaw arc in XY. Full allowed
        # finger travel is already included, so contact-induced opening cannot
        # invalidate the swept exclusion.
        pad=2*torch.maximum(r0,r1)*torch.sin(angle.clamp_max(torch.pi)/2)+self.roundoff
        lower=torch.minimum(lo0,lo1);upper=torch.maximum(hi0,hi1)
        possible=((lower[...,:2]-pad[...,None]<=center[:,None]+half[:,None]+self.clearance)&
                  (upper[...,:2]+pad[...,None]>=center[:,None]-half[:,None]-self.clearance)).all(-1)
        support_initial=lo0[...,2]-top;support_end=lo1[...,2]-top
        support_sweep=lower[...,2]-top
        table_initial=lo0[...,2]-table;table_end=lo1[...,2]-table
        table_sweep=lower[...,2]-table
        def clear(initial,final,swept):
            # A small existing margin loss may be exited, but a new command
            # must restore the full clearance and must not worsen the initial
            # gap. No task action is inserted by this constraint.
            threshold=torch.minimum(initial,initial.new_full(initial.shape,self.clearance))
            return ((initial>=-self.roundoff)&(final>=self.clearance-self.roundoff)&
                    (swept>=threshold-self.roundoff))
        support_ok=(~possible)|clear(support_initial,support_end,support_sweep)
        table_ok=clear(table_initial,table_end,table_sweep)
        finite=(torch.isfinite(lower).flatten(1).all(-1)&torch.isfinite(upper).flatten(1).all(-1)&
                torch.isfinite(angle).all(-1))
        valid=(support_ok&table_ok).all(-1)&finite
        inf=torch.full_like(support_end,float('inf'))
        gap=torch.minimum(table_end,torch.where(possible,support_end,inf)).amin(-1)
        return valid,dict(minimum_end_clearance_m=gap,possible_support_overlap=possible,
                          support_end_clearance_m=support_end,table_end_clearance_m=table_end)


def install(policy,*,finger_bounds_m,contact_offset_m=2e-6,
            tracking_guard_m=.5e-6,roundoff_m=20e-9):
    model=policy.model
    guard=DeclaredToolStaticClearance(model.physics.cad,finger_bounds_m=finger_bounds_m,
        contact_offset_m=contact_offset_m,tracking_guard_m=tracking_guard_m,roundoff_m=roundoff_m)
    module=next(sys.modules[cls.__module__] for cls in type(policy.planner).__mro__
        if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
    previous_imagine=model.imagine;previous_scores=module.trajectory_scores
    handle=dict(calls=0,records=[],source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                declared_contact_offset_m=contact_offset_m,tracking_guard_m=tracking_guard_m,
                clearance_m=guard.clearance,roundoff_m=roundoff_m,finger_bounds_m=finger_bounds_m,
                source='Declared robot CAD + public robot state + known static support calibration',
                object_state_or_contact_truth_used=False,physical_predictions_changed=False)
    def imagine(belief,actions,**kwargs):
        pred=previous_imagine(belief,actions,**kwargs)
        observation=policy._observability.observation
        if observation is None:raise RuntimeError('Current public support calibration required')
        initial=belief.physical;flags=[];gaps=[]
        for index,state in enumerate(pred.states):
            valid,audit=guard.interval(initial,state,observation,
                yaw_step_rad=actions[:,index,3]*model.cfg.max_yaw_speed_rad_s*model.cfg.dt_s)
            flags.append(valid);gaps.append(audit['minimum_end_clearance_m']);initial=state
        pred.declared_tool_static_validity=torch.stack(flags,1)
        pred.declared_tool_static_clearance_m=torch.stack(gaps,1)
        handle['calls']+=1
        handle['records'].append(dict(validity=pred.declared_tool_static_validity.detach().cpu().tolist(),
            minimum_end_clearance_m=pred.declared_tool_static_clearance_m.detach().cpu().tolist()))
        return pred
    def scores(pred,budget):
        value,valid=previous_scores(pred,budget)
        flags=getattr(pred,'declared_tool_static_validity',None)
        if flags is None:raise RuntimeError('Missing declared tool/static collision constraint')
        return value,valid&flags.all(1)
    model.imagine=imagine;module.trajectory_scores=scores
    policy._declared_tool_static_clearance=handle
    previous_act=policy.act
    def act(observation):
        handle['records']=[]
        action,record=previous_act(observation)
        record['planner']['declared_tool_static_clearance']={k:v for k,v in handle.items() if k!='records'}
        record['planner']['declared_tool_static_clearance']['rollouts']=handle['records']
        return action,record
    policy.act=act
    return handle
