"""Unilateral jaw travel with persistent compliant motor force.

A position target supplies force at blocked contact; it must not impose inward
motion and eject the part before the force/friction solve. The free command is
unchanged. Only the predicted actual prismatic travel is limited by current
model contact geometry. No environment state or task-stage action is used.
"""
from dataclasses import replace
from types import MethodType
from pathlib import Path
import hashlib,torch

def install(physics):
    original=physics._actuator_step.__func__
    def actuator(self,state,action,dt):
        free=original(self,state,action,dt);ctx=self._position_context
        before=ctx['q_before'];dq=(free.finger_joint_position_m-before).mean(-1)
        held=replace(free,finger_joint_position_m=before,finger_tip_m=self._position_declared_tip(free,before))
        g0,_,_=self._finger_contact(held);g1,_,_=self._finger_contact(free)
        tolerance=self.position_specification.geometry_tolerance_m
        blocked=(dq<0)&(g0>=-tolerance).all(-1)&(g1 < -tolerance).any(-1)
        if not bool(blocked.any()):return free
        denominator=g0-g1
        ratio=torch.where(g1 < -tolerance,g0.clamp_min(0)/denominator.clamp_min(1e-30),torch.ones_like(g0))
        alpha=ratio.amin(-1).clamp(0,1)
        alpha=torch.where(blocked,alpha,torch.ones_like(alpha))
        def at(value):
            q=before+(free.finger_joint_position_m-before)*value[:,None]
            return replace(free,finger_joint_position_m=q,finger_tip_m=self._position_declared_tip(free,q))
        result=at(alpha);gap,_,_=self._finger_contact(result)
        unresolved=blocked&(gap < -tolerance).any(-1)
        if bool(unresolved.any()):
            lo=torch.zeros_like(alpha);hi=alpha
            for _ in range(12):
                middle=(lo+hi)/2;candidate=at(middle);g,_,_=self._finger_contact(candidate)
                valid=(g>=-tolerance).all(-1)
                lo=torch.where(unresolved&valid,middle,lo);hi=torch.where(unresolved&~valid,middle,hi)
            alpha=torch.where(unresolved,lo,alpha);result=at(alpha)
        result=replace(result,finger_velocity_m_s=(result.finger_tip_m-state.finger_tip_m)/dt)
        ctx['q_free']=result.finger_joint_position_m;ctx['tip_free']=result.finger_tip_m
        self.last_contact_limited_actuator=dict(blocked=blocked.detach(),accepted_free_motion_fraction=alpha.detach(),
            commanded_target_m=free.commanded_aperture_m.detach(),actual_q_m=result.finger_joint_position_m.detach(),
            target_force_not_disabled=True)
        return result
    physics._actuator_step=MethodType(actuator,physics)
    return dict(schema='qawm-unilateral-prismatic-travel-v17',
        command_and_stiffness_and_force_limits_unchanged=True,actual_motion_limited_by_model_geometry=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
