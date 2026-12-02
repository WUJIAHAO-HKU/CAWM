"""Independent continuous bounded position candidate; no simulator inputs.

Install on a CAD predictor only. The rigid hand yaw/translation is commanded;
the coupled finger coordinate is constrained by declared prismatic axes,
hardware stroke and one shared per-microstep speed budget. Every projection in
the control contributes to last_position_audit['feasible']; invalid candidates
remain invalid even if a later projection could repair them.
"""
from dataclasses import dataclass, fields, replace
import math
import torch
from cad_needle_physics import NeedlePhysicalState
from robot_geometry import rotation_wxyz
from small_position_qp import minimum_metric_projection


@dataclass
class BoundedNeedleState(NeedlePhysicalState):
    finger_joint_position_m: torch.Tensor | None = None
    finger_rotation_reference_m: torch.Tensor | None = None
    yaw_reference_rad: torch.Tensor | None = None


@dataclass(frozen=True)
class PositionSpecification:
    # Immutable USD MassAPI, kg/unit=1e-6; not inferred from contact truth.
    finger_mass_kg: tuple = (2.986336326599121e-5, 2.986336326599121e-5)
    joint_lower_m: float = 0.0
    joint_upper_m: float = 0.4999999701976776e-3
    maximum_joint_speed_m_s: float = 50e-6
    geometry_tolerance_m: float = 1e-10
    qp_tolerance_m: float = 2e-15
    kinematic_tolerance_m: float = 2e-8
    iterations: int = 6


def attach_public_joint_positions(state, q):
    """Bind allowed current robot telemetry, never object pose/contact labels."""
    if q.shape != (len(state.object_position_m), 2) or not bool(torch.isfinite(q).all()):
        raise ValueError('Finite public finger q[B,2] required')
    values={f.name:getattr(state,f.name) for f in fields(NeedlePhysicalState)}
    return BoundedNeedleState(**values, finger_joint_position_m=q,
        finger_rotation_reference_m=state.finger_rotation_m,
        yaw_reference_rad=state.commanded_yaw_rad)


class ContinuousPositionMixin:
    def _position_setup(self, specification=None):
        self.position_specification=specification or PositionSpecification()
        if self.position_specification.iterations < 1:
            raise ValueError('Positive fixed SQP count required')
        joints=[j for j in self.cad.joints if j['type']=='PhysicsPrismaticJoint']
        joints=sorted(joints,key=lambda j:j['name'])
        if len(joints)!=2 or any(j['axis']!='Y' for j in joints):
            raise ValueError('Only audited two-finger Y-prismatic CAD supported')
        self._position_joint_document=joints
        self.last_position_audit=None
        self._position_context=None

    def _position_declared_tip(self,state,q):
        """Reconstruct from absolute hand/R/q; never carry old-tip drift.

        Anchor arithmetic is evaluated in double before returning the original
        state dtype. No physical bound, action or observation is modified.
        """
        dtype=state.finger_tip_m.dtype
        child_all=state.finger_rotation_m.double()
        hand_position=state.hand_position_m.double()
        output=[]
        for i,j in enumerate(self._position_joint_document):
            child=child_all[:,i]
            r0=child.new_tensor(rotation_wxyz(j['local_rot0_wxyz']))
            r1=child.new_tensor(rotation_wxyz(j['local_rot1_wxyz']))
            hand=child@r1@r0.T
            axis=child@(r1@child.new_tensor([0.,1.,0.]))
            zero=(hand_position+torch.einsum('bij,j->bi',hand,child.new_tensor(j['local_pos0_m']))
                +torch.einsum('bij,j->bi',child,child.new_tensor(self.cad.datums[i])-child.new_tensor(j['local_pos1_m'])))
            output.append(zero+axis*q[:,i:i+1].double())
        return torch.stack(output,1).to(dtype)

    def _position_axes_and_q(self,state):
        """Invert declared rigid joint anchors using current robot telemetry."""
        axes=[]; inferred=[]; perpendicular=[]
        for i,j in enumerate(self._position_joint_document):
            r0=state.finger_tip_m.new_tensor(rotation_wxyz(j['local_rot0_wxyz']))
            r1=state.finger_tip_m.new_tensor(rotation_wxyz(j['local_rot1_wxyz']))
            child=state.finger_rotation_m[:,i]
            hand=child@r1@r0.T
            axis=child@(r1@state.finger_tip_m.new_tensor([0.,1.,0.]))
            zero=(state.hand_position_m+torch.einsum('bij,j->bi',hand,state.finger_tip_m.new_tensor(j['local_pos0_m']))
                  +torch.einsum('bij,j->bi',child,state.finger_tip_m.new_tensor(self.cad.datums[i])-state.finger_tip_m.new_tensor(j['local_pos1_m'])))
            delta=state.finger_tip_m[:,i]-zero
            q=(delta*axis).sum(-1)
            axes.append(axis); inferred.append(q)
            perpendicular.append((delta-axis*q[:,None]).norm(dim=-1))
        axes=torch.stack(axes,1);inferred=torch.stack(inferred,1)
        public=getattr(state,'finger_joint_position_m',None)
        q=inferred if public is None else public
        mismatch=(q-inferred).abs().amax(-1)
        error=torch.stack(perpendicular,1).amax(-1)
        return axes,q,torch.maximum(error,mismatch)

    def _position_as_state(self,state,q):
        if isinstance(state,BoundedNeedleState):return replace(state,finger_joint_position_m=q)
        return attach_public_joint_positions(state,q)

    def _actuator_step(self,state,action,dt):
        s=self.position_specification
        old_axes,q,error=self._position_axes_and_q(state)
        state=self._position_as_state(state,q)
        if state.finger_rotation_reference_m is None or state.yaw_reference_rad is None:
            state=replace(state,finger_rotation_reference_m=state.finger_rotation_m,
                yaw_reference_rad=state.commanded_yaw_rad)
        free=super()._actuator_step(state,action,dt)
        # Same commanded world-yaw motion as the base actuator, evaluated
        # relative to the observation anchor instead of200 matrix products.
        angle=(free.commanded_yaw_rad-state.yaw_reference_rad).double().reshape(-1)
        co,si=angle.cos(),angle.sin();zero=torch.zeros_like(co);one=torch.ones_like(co)
        turn=torch.stack((co,-si,zero,si,co,zero,zero,zero,one),-1).reshape(-1,3,3)
        absolute_rotation=torch.einsum('bij,bnjk->bnik',turn,state.finger_rotation_reference_m.double()).to(state.finger_rotation_m.dtype)
        free=replace(free,finger_rotation_m=absolute_rotation)
        geometry_free=replace(free,finger_joint_position_m=None) if isinstance(free,BoundedNeedleState) else free
        axes,_,free_error=self._position_axes_and_q(geometry_free)
        # Explicitly use the real prismatic axes rather than the line joining
        # datums. Both positive coordinates open the declared mimic gripper.
        old_spacing=(state.finger_tip_m[:,1]-state.finger_tip_m[:,0]).norm(dim=-1)
        free_spacing=(free.finger_tip_m[:,1]-free.finger_tip_m[:,0]).norm(dim=-1)
        dq=(free_spacing-old_spacing)/2
        lo=torch.maximum(torch.full_like(q,s.joint_lower_m),q-s.maximum_joint_speed_m_s*dt)
        hi=torch.minimum(torch.full_like(q,s.joint_upper_m),q+s.maximum_joint_speed_m_s*dt)
        shared_lo=(lo-q).amax(-1);shared_hi=(hi-q).amin(-1)
        dq=torch.maximum(shared_lo,torch.minimum(shared_hi,dq))
        tips=self._position_declared_tip(free,q+dq[:,None])
        free=self._position_as_state(replace(free,finger_tip_m=tips,
             finger_velocity_m_s=(tips-state.finger_tip_m)/dt),q+dq[:,None])
        _,_,realized_error=self._position_axes_and_q(free)
        # Two projections must share this interval; neither receives a fresh
        # velocity allowance. The validation actuator call is overwritten by
        # the first actual microstep before its first projection.
        self._position_context=dict(q_before=q,tip_before=state.finger_tip_m,
            q_free=free.finger_joint_position_m,tip_free=tips,axes=axes,lo=lo,hi=hi,dt=dt,
            kinematic_error_m=torch.maximum(error,realized_error),
            input_valid=(error<=s.kinematic_tolerance_m)&(lo<=hi).all(-1)
                &(q>=s.joint_lower_m-1e-12).all(-1)&(q<=s.joint_upper_m+1e-12).all(-1))
        return free

    def _project_positions(self,state):
        ctx=self._position_context;s=self.position_specification
        if ctx is None:raise RuntimeError('Projection requires a microstep actuator context')
        scale=self.cfg.cube_half_side_m
        p_original=state.object_position_m
        vertices,_=self._vertices(state)
        floor_gap=(vertices[...,2]-self._surface(vertices,state)).amin(-1)
        lift=(-floor_gap).clamp_min(0)
        p_anchor=p_original+torch.stack((torch.zeros_like(lift),torch.zeros_like(lift),lift),-1)
        # Anchor at current fingers (post-first-projection when called again),
        # while bounds continue to use the original microstep q_before.
        q_anchor=state.finger_joint_position_m
        tip_anchor=state.finger_tip_m
        axes=ctx['axes']
        lower=(ctx['lo']-q_anchor).amax(-1)/scale
        upper=(ctx['hi']-q_anchor).amin(-1)/scale
        x=state.object_position_m.new_zeros(len(state.object_position_m),4)
        valid=ctx['input_valid'].clone()
        active=torch.zeros(len(x),5,device=x.device,dtype=torch.bool)
        maximum_qp_violation=torch.zeros_like(lift)
        inverse=x.new_tensor([1.,1.,1.,self.cfg.mass_kg/sum(s.finger_mass_kg)])
        for _ in range(s.iterations):
            trial_q=q_anchor+scale*x[:,3,None]
            trial=replace(state,object_position_m=p_anchor+scale*x[:,:3],
                finger_tip_m=self._position_declared_tip(state,trial_q),
                finger_joint_position_m=trial_q)
            gaps,normals,_=self._finger_contact(trial)
            vertices,_=self._vertices(trial)
            support_gap=(vertices[...,2]-self._surface(vertices,trial)).amin(-1)
            # Once the current fixed-anchor solution is geometrically valid,
            # further identical linearizations add no correction. This check
            # changes computation count, not a contact-dependent denominator.
            if bool((gaps>=-s.qp_tolerance_m).all() and (support_gap>=-s.qp_tolerance_m).all()
                    and (scale*x[:,3]>=lower*scale-s.qp_tolerance_m).all()
                    and (scale*x[:,3]<=upper*scale+s.qp_tolerance_m).all()):
                break
            finger_rows=torch.cat((normals,-(normals*axes).sum(-1,keepdim=True)),2)
            zrow=x.new_tensor([0.,0.,1.,0.]).expand(len(x),1,4)
            qrow=x.new_tensor([0.,0.,0.,1.]).expand(len(x),1,4)
            A=torch.cat((finger_rows,zrow,qrow,-qrow),1)
            linear_rhs=(finger_rows*x[:,None]).sum(-1)-gaps/scale
            b=torch.cat((linear_rhs,(x[:,2]-support_gap/scale)[:,None],lower[:,None],-upper[:,None]),1)
            qp=minimum_metric_projection(A,b,inverse,feasibility_tolerance=s.qp_tolerance_m/scale)
            valid=valid&qp.valid;active=qp.active_constraints
            maximum_qp_violation=torch.maximum(maximum_qp_violation,qp.maximum_violation*scale)
            x=qp.displacement
        result_q=q_anchor+scale*x[:,3,None]
        result=replace(state,object_position_m=p_anchor+scale*x[:,:3],
            finger_tip_m=self._position_declared_tip(state,result_q),
            finger_joint_position_m=result_q)
        gaps,_,_=self._gaps_complete(result)
        violation=(-gaps).clamp_min(0).amax(-1)
        travel=result.finger_joint_position_m-ctx['q_before']
        tolerance=8*torch.finfo(x.dtype).eps*max(s.joint_upper_m,scale)
        bound_error=torch.maximum((ctx['lo']-result.finger_joint_position_m).clamp_min(0),
            (result.finger_joint_position_m-ctx['hi']).clamp_min(0)).amax(-1)
        feasible=valid&(violation<=s.geometry_tolerance_m)&(bound_error<=tolerance)
        result=replace(result,finger_velocity_m_s=(result.finger_tip_m-ctx['tip_before'])/ctx['dt'])
        current=dict(feasible=feasible,qp_feasible=valid,maximum_violation_m=violation,
            maximum_qp_violation_m=maximum_qp_violation,joint_bound_violation_m=bound_error,
            q_correction_m=result.finger_joint_position_m-q_anchor,
            total_q_travel_m=travel,total_q_speed_m_s=travel/ctx['dt'],
            total_tip_travel_m=result.finger_tip_m-ctx['tip_before'],
            object_correction_m=result.object_position_m-p_original,
            kinematic_error_m=ctx['kinematic_error_m'],active_constraints=active,
            floor_initial_repair_m=lift,maximum_floor_repair_m=lift,
            maximum_object_correction_m=(result.object_position_m-p_original).norm(dim=-1),
            maximum_q_correction_m=(result.finger_joint_position_m-q_anchor).abs(),
            projection_calls=torch.ones_like(feasible,dtype=torch.int64))
        if self.last_position_audit is None:self.last_position_audit=current
        else:
            previous=self.last_position_audit
            current['feasible']=previous['feasible']&feasible
            current['qp_feasible']=previous['qp_feasible']&valid
            for key in ('maximum_violation_m','maximum_qp_violation_m','joint_bound_violation_m','kinematic_error_m',
                        'maximum_floor_repair_m','maximum_object_correction_m','maximum_q_correction_m'):
                current[key]=torch.maximum(previous[key],current[key])
            current['projection_calls']=previous['projection_calls']+1
            current['maximum_absolute_q_speed_m_s']=torch.maximum(previous.get('maximum_absolute_q_speed_m_s',previous['total_q_speed_m_s'].abs()),current['total_q_speed_m_s'].abs())
            self.last_position_audit=current
        return result

    def step(self,state,action,local_impulse=None):
        self.last_position_audit=None;self._position_context=None
        return super().step(state,action,local_impulse)


def install_continuous_position(physics, specification=None):
    """Wrap an independent predictor instance; never mutate frozen class files."""
    if isinstance(physics,ContinuousPositionMixin):return physics
    candidate=type('ContinuousPosition'+type(physics).__name__,(ContinuousPositionMixin,type(physics)),{})
    physics.__class__=candidate
    physics._position_setup(specification)
    return physics
