"""Differentiate the actual SAT gap, including rotating separating axes."""
from dataclasses import fields,replace
from pathlib import Path
from types import MethodType
import hashlib,torch
from pose_position_projection_v7 import rotation_increment

def angular_rows(self,state,anchor,q_anchor,x,h):
    B=len(x);eps=1e-4
    offsets=x.new_tensor([[1.,0.,0.],[-1.,0.,0.],[0.,1.,0.],[0.,-1.,0.],[0.,0.,1.],[0.,0.,-1.]])*eps
    def repeat(v):return v.repeat_interleave(6,0) if torch.is_tensor(v) and v.ndim and len(v)==B else v
    expanded=replace(state,**{f.name:repeat(getattr(state,f.name)) for f in fields(state)})
    proposal=x[:,None].expand(-1,6,-1).clone();proposal[:,:,3:6]=proposal[:,:,3:6]+offsets[None]
    proposal=proposal.reshape(B*6,7);qa=q_anchor.repeat_interleave(6,0)+h*proposal[:,6,None]
    trial=replace(expanded,object_position_m=anchor.repeat_interleave(6,0)+h*proposal[:,:3],
        object_quaternion_wxyz=rotation_increment(proposal[:,3:6],expanded.object_quaternion_wxyz),
        finger_tip_m=self._position_declared_tip(expanded,qa),finger_joint_position_m=qa)
    gap,_,_=self._finger_contact(trial);vertices,_=self._vertices(trial)
    floor=(vertices[...,2]-self._surface(vertices,trial)).amin(-1,keepdim=True)
    values=torch.cat((gap,floor),-1).reshape(B,3,2,3)
    derivative=(values[:,:,0]-values[:,:,1]).transpose(1,2)/(2*eps*h)
    return derivative[:,:2],derivative[:,2]

def install(physics):
    physics._actual_pose_gap_angular_jacobian=MethodType(angular_rows,physics)
    return dict(schema='qawm-actual-SAT-angular-gap-differential-v10',central_step_rad=1e-4,
        rotating_separating_axes_included=True,AD_through_perturbed_SAT_retained=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
