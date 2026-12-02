"""SI, six-DoF cube predictor with split contact/position integration.

Normals point from the boundary into the object: compressive impulses are
positive. Unilateral normal and bounded tangential projections use declared
mechanical priors, not a reproduction of PhysX or an identified material law.
Finger tips are spheres; support side walls and fast swept-tip CCD are absent.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import math
import torch
import torch.nn.functional as F
from torch import Tensor
from .contracts import NativeCubeModelConfig


@dataclass
class PhysicalState:
    object_position_m: Tensor
    object_velocity_m_s: Tensor
    object_yaw_rad: Tensor
    finger_tip_m: Tensor
    finger_velocity_m_s: Tensor
    commanded_position_m: Tensor
    commanded_yaw_rad: Tensor
    commanded_aperture_m: Tensor
    support_plane_z_m: Tensor
    support_center_xy_m: Tensor
    support_half_width_m: Tensor
    tabletop_plane_z_m: Tensor
    contact_probability: Tensor
    object_quaternion_wxyz: Tensor | None = None
    object_angular_velocity_rad_s: Tensor | None = None

    def repeat_interleave(self, n):
        return PhysicalState(**{k: None if getattr(self,k) is None else getattr(self,k).repeat_interleave(n,0)
                                for k in self.__dataclass_fields__})

    def detach(self):
        return PhysicalState(**{k: None if getattr(self,k) is None else getattr(self,k).detach()
                                for k in self.__dataclass_fields__})


def quaternion_from_yaw(yaw):
    z = torch.zeros_like(yaw)
    return torch.cat((torch.cos(yaw/2),z,z,torch.sin(yaw/2)),-1)


def quaternion_matrix(q):
    w,x,y,z = F.normalize(q,dim=-1,eps=1e-12).unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def _quaternion_step(q, omega, dt):
    angle = omega.norm(dim=-1,keepdim=True)*(dt/2)
    v = omega*(dt/2)*torch.sinc(angle/math.pi)
    s = angle.cos()
    qw,qv = q[...,:1],q[...,1:]
    return F.normalize(torch.cat((s*qw-(v*qv).sum(-1,keepdim=True),
                                  s*qv+qw*v+torch.cross(v,qv,dim=-1)),-1),dim=-1,eps=1e-12)


def _yaw(q):
    w,x,y,z=q.unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))[...,None]


def _cube_sdf_quaternion(point,center,q,half):
    rotation=quaternion_matrix(q)
    local=torch.einsum('bij,bnj->bni',rotation.transpose(-1,-2),point-center)
    extent=local.abs()-half
    outside=extent.clamp_min(0)
    length=outside.norm(dim=-1,keepdim=True)
    sdf=length.squeeze(-1)+torch.minimum(extent.amax(-1),torch.zeros_like(extent[...,0]))
    sign=torch.where(local>=0,1.,-1.)
    outer=outside*sign/length.clamp_min(1e-12)
    inner=F.one_hot(extent.argmax(-1),3).to(local.dtype)*sign
    return sdf,torch.einsum('bij,bnj->bni',rotation,torch.where(length>1e-12,outer,inner))


def _cube_sdf_normal(point,center,yaw,half):
    """Compatibility wrapper; the solver itself uses a full quaternion."""
    return _cube_sdf_quaternion(point,center,quaternion_from_yaw(yaw),half)


def _contact_basis(normal):
    reference=F.one_hot(normal.abs().argmin(-1),3).to(normal.dtype)
    tangent=F.normalize(torch.cross(normal,reference,dim=-1),dim=-1,eps=1e-12)
    return torch.stack((normal,tangent,torch.cross(normal,tangent,dim=-1)),-1)


def _project_friction_cone(impulse,normal,mu):
    # Positive homogeneity permits stable projection in scaled coordinates.
    # No gradient is discarded: scale is fixed, not an estimated/detached norm.
    scale=1e-12
    scaled=impulse/scale
    jn=(scaled*normal).sum(-1,keepdim=True)
    tangent=scaled-jn*normal
    length=tangent.norm(dim=-1,keepdim=True)
    inside=(jn>=0)&(length<=mu*jn)
    projected_n=((jn+mu*length)/(1+mu.square())).clamp_min(0)
    projected=projected_n*normal+tangent*(mu*projected_n/length.clamp_min(1e-8))
    return torch.where(inside,scaled,projected)*scale


class CubePhysics:
    def __init__(self,cfg: NativeCubeModelConfig):
        self.cfg=cfg.validate()

    def _complete(self,state):
        if state.object_position_m.dtype not in (torch.float32,torch.float64):
            raise ValueError('SI physics must remain FP32/FP64, not FP16')
        q=state.object_quaternion_wxyz
        if q is None:q=quaternion_from_yaw(state.object_yaw_rad)
        omega=state.object_angular_velocity_rad_s
        if omega is None:omega=torch.zeros_like(state.object_velocity_m_s)
        if q.shape!=(*state.object_position_m.shape[:-1],4) or omega.shape!=state.object_position_m.shape:
            raise ValueError('Quaternion/angular velocity batch shape mismatch')
        if not torch.isfinite(q).all() or (q.norm(dim=-1)<1e-8).any():
            raise ValueError('Quaternion must be finite and nonzero')
        return replace(state,object_quaternion_wxyz=F.normalize(q,dim=-1,eps=1e-12),
                       object_angular_velocity_rad_s=omega)

    def _vertices(self,state):
        signs=state.object_position_m.new_tensor([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                                                 [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
        lever=torch.einsum('bij,nj->bni',quaternion_matrix(state.object_quaternion_wxyz),
                           signs*self.cfg.cube_half_side_m)
        return lever+state.object_position_m[:,None],lever

    def _surface(self,points,state):
        within=(points[...,:2]-state.support_center_xy_m[:,None]).abs()
        within=(within<=state.support_half_width_m[:,None]).all(-1)
        return torch.where(within,state.support_plane_z_m,state.tabletop_plane_z_m)

    def gaps_and_normals(self,state):
        state=self._complete(state)
        return self._gaps_complete(state)

    def _gaps_complete(self,state):
        sdf,outward=_cube_sdf_quaternion(state.finger_tip_m,state.object_position_m[:,None],
                                        state.object_quaternion_wxyz,self.cfg.cube_half_side_m)
        vertices,_=self._vertices(state)
        surfaces=self._surface(vertices,state)
        gap,index=(vertices[...,2]-surfaces).min(-1,keepdim=True)
        return torch.cat((sdf-self.cfg.finger_tip_radius_m,gap),-1),outward,surfaces.gather(-1,index)

    def actuator_step(self,state,action,dt_s=None):
        """Free actuator motion, shared with the learned-only transition.

        Tip spacing changes by the command increment. An opening command is
        not equated to observed needle-tip separation. Object contact stalls
        closing motion separately in the physical constraint projection.
        """
        c=self.cfg;dt=c.dt_s if dt_s is None else float(dt_s)
        if action.ndim!=2 or action.shape!=(state.object_position_m.shape[0],5):
            raise ValueError('Expected [B,5] normalized action')
        if not torch.isfinite(action).all() or (action.abs()>1).any() or dt<=0:
            raise ValueError('Invalid normalized action or timestep')
        return self._actuator_step(state,action,dt)

    def _actuator_step(self,state,action,dt):
        c=self.cfg
        aperture=(state.commanded_aperture_m+action[:,4:5]*c.max_aperture_speed_m_s*dt).clamp(0,c.max_aperture_m)
        old_axis=state.finger_tip_m[:,1]-state.finger_tip_m[:,0]
        angle=action[:,3]*c.max_yaw_speed_rad_s*dt
        co,si=angle.cos(),angle.sin()
        axis=torch.stack((co*old_axis[:,0]-si*old_axis[:,1],
                          si*old_axis[:,0]+co*old_axis[:,1],old_axis[:,2]),-1)
        fallback=axis.new_tensor([1.,0.,0.]).expand_as(axis)
        axis=torch.where(old_axis.norm(dim=-1,keepdim=True)>1e-12,
                         axis/old_axis.norm(dim=-1,keepdim=True).clamp_min(1e-12),fallback)
        center=state.finger_tip_m.mean(1)+action[:,:3]*c.max_translation_speed_m_s*dt
        spacing=(old_axis.norm(dim=-1,keepdim=True)+aperture-state.commanded_aperture_m).clamp_min(2*c.finger_tip_radius_m)
        fingers=center[:,None]+torch.stack((-axis,axis),1)*spacing[:,None]/2
        return replace(state,finger_tip_m=fingers,finger_velocity_m_s=(fingers-state.finger_tip_m)/dt,
                       commanded_position_m=state.commanded_position_m+action[:,:3]*c.max_translation_speed_m_s*dt,
                       commanded_yaw_rad=state.commanded_yaw_rad+action[:,3:4]*c.max_yaw_speed_rad_s*dt,
                       commanded_aperture_m=aperture)

    def _contacts(self,state):
        c=self.cfg
        sdf,outward=_cube_sdf_quaternion(state.finger_tip_m,state.object_position_m[:,None],
                                        state.object_quaternion_wxyz,c.cube_half_side_m)
        finger_lever=state.finger_tip_m-outward*sdf[...,None]-state.object_position_m[:,None]
        vertices,vertex_lever=self._vertices(state)
        normal=torch.cat((-outward,state.object_position_m.new_tensor([0.,0.,1.]).expand(
            state.object_position_m.shape[0],8,3)),1)
        gap=torch.cat((sdf-c.finger_tip_radius_m,vertices[...,2]-self._surface(vertices,state)),-1)
        lever=torch.cat((finger_lever,vertex_lever),1)
        boundary_v=torch.cat((state.finger_velocity_m_s,torch.zeros_like(vertex_lever)),1)
        return gap,normal,lever,boundary_v

    def _project_positions(self,state):
        c=self.cfg
        for _ in range(c.contact_position_iterations):
            gaps,outward,_=self._gaps_complete(state)
            penetration=(-gaps[:,:2]).clamp_min(0)
            opposed=(outward[:,0]*outward[:,1]).sum(-1,keepdim=True)<-.8
            pinch=opposed&(penetration>0).all(-1,keepdim=True)
            # Approximate actuator backreaction for an infeasible commanded
            # pinch. No claim is made that commanded closure proves grasp.
            state=replace(state,finger_tip_m=state.finger_tip_m+outward*penetration[...,None]*pinch[...,None])
            gaps,normal,_,_=self._contacts(state)
            penetration=(-gaps).clamp_min(0)
            count=(penetration>0).to(gaps.dtype).sum(-1,keepdim=True).clamp_min(1)
            state=replace(state,object_position_m=state.object_position_m+(normal*penetration[...,None]).sum(1)/count)
        return state

    def _velocity_solve(self,state,dt,attraction):
        c=self.cfg
        gap,normal,lever,boundary_v=self._contacts(state)
        side=2*c.cube_half_side_m
        # Equivalent impulse/velocity coordinates prevent 1/I ~ 1e18 SI
        # intermediates from overflowing during multi-step FP32 backprop.
        # j = J/m, w = omega*side, r = lever/side; cube inertia becomes 1/6.
        lever=lever/side
        inv_mass,inv_inertia=1.,6.
        velocity=state.object_velocity_m_s
        omega=state.object_angular_velocity_rad_s*side
        relative=velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
        active=(gap<=c.contact_skin_m)|(gap+(relative*normal).sum(-1)*dt<=0)
        lowest=gap[:,2:].amin(-1,keepdim=True)
        active=torch.cat((active[:,:2],active[:,2:]&(gap[:,2:]<=lowest+c.contact_skin_m)),1)
        mu=gap.new_tensor([c.finger_friction]*2+[c.table_friction]*8)[None,:,None]
        moment=torch.cross(lever,normal,dim=-1)
        matrix=inv_mass*torch.einsum('bni,bmi->bnm',normal,normal)
        matrix=matrix+inv_inertia*torch.einsum('bni,bmi->bnm',moment,moment)
        matrix=matrix*active[:,:,None]*active[:,None,:]
        row_bound=matrix.abs().sum(-1).clamp_min(inv_mass)
        tangent_bound=((inv_mass+inv_inertia*lever.square().sum(-1))*active).sum(-1,keepdim=True).clamp_min(inv_mass)
        bias=gap.clamp_min(0)/dt
        adhesive_normal=(attraction/c.mass_kg).norm(dim=-1)
        opposed=(normal[:,0]*normal[:,1]).sum(-1)<-1+1e-6
        touching=(gap[:,:2].abs()<=c.contact_skin_m).all(-1)
        spacing=(state.finger_tip_m[:,1]-state.finger_tip_m[:,0]).norm(dim=-1)
        free_spacing=state.commanded_aperture_m[:,0]+c.finger_command_tip_offset_m
        # Force is determined by a declared mechanical compliance and command
        # error. The actuator force limit is NOT a source of arbitrary preload.
        load=(.5*c.finger_closure_stiffness_n_m*(spacing-free_spacing).clamp_min(0)).clamp_max(c.finger_max_force_n)
        load=load*(opposed&touching)
        preload=torch.cat((load[:,None].expand(-1,2),torch.zeros_like(gap[:,2:])),1)*dt/c.mass_kg
        normal_limit=gap.new_full(gap.shape,float('inf'))
        normal_limit=torch.cat(((c.finger_max_force_n*dt/c.mass_kg-preload[:,:2]).clamp_min(0),normal_limit[:,2:]),-1)
        normal_impulse=torch.zeros_like(gap)
        tangent_impulse=torch.zeros_like(lever)
        base_velocity,base_omega=velocity,omega
        def velocities(j):
            return (base_velocity+j.sum(1)*inv_mass,
                    base_omega+torch.cross(lever,j,dim=-1).sum(1)*inv_inertia)

        # Exact antipodal sticking is a feasible candidate only if the existing
        # declared preload can supply its tangential traction. Merely touching
        # a cube with zero squeezing force cannot make a dry grasp stick.
        distance=lever[:,1]-lever[:,0]
        distance2=distance.square().sum(-1,keepdim=True).clamp_min(1e-12)
        axis=F.normalize(distance,dim=-1,eps=1e-12)
        midpoint=(lever[:,0]+lever[:,1])/2
        boundary_delta=boundary_v[:,1]-boundary_v[:,0]
        contact_mean=(boundary_v[:,0]+boundary_v[:,1])/2
        inertia=1/inv_inertia
        mid_perp=midpoint-axis*(midpoint*axis).sum(-1,keepdim=True)
        conserved=(inertia*(base_omega*axis).sum(-1,keepdim=True)
                   -(torch.cross(midpoint,base_velocity-contact_mean,dim=-1)*axis).sum(-1,keepdim=True))
        twist=conserved/(inertia+mid_perp.square().sum(-1,keepdim=True))
        target_omega=torch.cross(distance,boundary_delta,dim=-1)/distance2+axis*twist
        target_velocity=contact_mean-torch.cross(target_omega,midpoint,dim=-1)
        linear=target_velocity-base_velocity
        angular=inertia*(target_omega-base_omega)-torch.cross(midpoint,linear,dim=-1)
        difference=-2*torch.cross(distance,angular,dim=-1)/distance2
        pair=torch.stack(((linear-difference)/2,(linear+difference)/2),1)
        pair_n=(pair*normal[:,:2]).sum(-1)
        pair_t=pair-pair_n[...,None]*normal[:,:2]
        total_n=pair_n+preload[:,:2]
        qualifies=touching&opposed&(~active[:,2:].any(-1))
        qualifies=qualifies&((axis*normal[:,0]).sum(-1).abs()>1-1e-6)
        qualifies=qualifies&((boundary_delta*axis).sum(-1).abs()<=1e-8)
        qualifies=qualifies&(total_n>=0).all(-1)&(total_n<=c.finger_max_force_n*dt/c.mass_kg).all(-1)
        qualifies=qualifies&(pair_t.norm(dim=-1)<=c.finger_friction*total_n+1e-25).all(-1)
        # Only compressive corrective impulses are used by the generic normal
        # solver. Balanced squeezing itself is carried in the preload budget.
        qualifies=qualifies&(pair_n.abs()<=preload[:,:2]+1e-25).all(-1)
        pair_full=torch.cat((pair,torch.zeros_like(lever[:,2:])),1)
        candidate=torch.where(qualifies[:,None,None],pair_full,torch.zeros_like(lever))
        velocity,omega=velocities(candidate)
        normal_impulse=torch.where(qualifies[:,None],
            torch.cat((pair_n,torch.zeros_like(gap[:,2:])),1),normal_impulse)
        tangent_impulse=torch.where(qualifies[:,None,None],
            torch.cat((pair_t,torch.zeros_like(lever[:,2:])),1),tangent_impulse)
        # Alternating unilateral normal and bounded tangent disk projections.
        # Tangential motion NEVER creates its own normal force, unlike an
        # unconstrained minimum-energy projection onto the full friction cone.
        for _ in range(c.contact_solver_iterations):
            relative=velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
            vn=(relative*normal).sum(-1)
            proposed=(normal_impulse-(vn+bias)/row_bound).clamp_min(0)
            proposed=torch.minimum(proposed,normal_limit)*active
            # Preserve the analytical balanced-force candidate; the generic
            # path is used when it is unavailable or a third boundary exists.
            proposed=torch.where(qualifies[:,None],normal_impulse,proposed)
            delta_n=proposed-normal_impulse
            delta=normal*delta_n[...,None]
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            normal_impulse=proposed
            relative=velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
            tangent_v=relative-(relative*normal).sum(-1,keepdim=True)*normal
            proposed_t=tangent_impulse-tangent_v/tangent_bound[...,None]
            capacity=mu*(normal_impulse+preload+adhesive_normal).clamp_min(0)[...,None]
            proposed_t=proposed_t*(capacity/proposed_t.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
            proposed_t=proposed_t*active[...,None]
            proposed_t=torch.where(qualifies[:,None,None],tangent_impulse,proposed_t)
            delta=proposed_t-tangent_impulse
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            tangent_impulse=proposed_t
        for _ in range(c.contact_normal_projection_iterations):
            relative=velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
            closing=((relative*normal).sum(-1)+bias).clamp_max(0)
            delta_n=(-closing/row_bound)*active
            delta_n=torch.minimum(delta_n,(normal_limit-normal_impulse).clamp_min(0))
            delta_n=torch.where(qualifies[:,None],torch.zeros_like(delta_n),delta_n)
            delta=normal*delta_n[...,None]
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            normal_impulse=normal_impulse+delta_n
        return replace(state,object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega/side)

    def step(self,state: PhysicalState,action: Tensor,local_impulse: Tensor | None=None):
        """One control period. Residual coordinates are [normal,tangent1,tangent2]."""
        c=self.cfg;state=self._complete(state)
        self.actuator_step(state,action)
        if local_impulse is not None and (local_impulse.shape!=(action.shape[0],3,3) or not torch.isfinite(local_impulse).all()):
            raise ValueError('Residual impulse must be finite [B,3 contacts,3]')
        count=max(1,math.ceil(c.dt_s/c.physics_max_substep_s));dt=c.dt_s/count
        used_total=torch.zeros(action.shape[0],3,3,device=action.device,dtype=state.object_position_m.dtype)
        for _ in range(count):
            old_fingers=state.finger_tip_m
            state=self._project_positions(self._actuator_step(state,action,dt))
            state=replace(state,finger_velocity_m_s=(state.finger_tip_m-old_fingers)/dt)
            gap,normal,lever,_=self._contacts(state)
            support_patch=(gap[:,2:]<=gap[:,2:].amin(-1,keepdim=True)+c.contact_skin_m).to(gap.dtype)
            support_patch=support_patch/support_patch.sum(-1,keepdim=True).clamp_min(1)
            probability=state.contact_probability.clamp(0,1)
            force=gap.new_tensor([c.finger_adhesion_peak_n]*2+[c.table_adhesion_peak_n]*8)[None]
            confidence=torch.cat((probability[:,:2],probability[:,2:3]*support_patch),-1)
            near=(gap>=-c.contact_skin_m)&(gap<=c.adhesion_range_m)
            decay=(1-gap.clamp_min(0)/max(c.adhesion_range_m,1e-20)).clamp(0,1).square()
            attraction=-normal*(force*confidence*near*decay*dt)[...,None]
            velocity=state.object_velocity_m_s+state.object_position_m.new_tensor([0.,0.,-c.gravity_m_s2*dt])+attraction.sum(1)/c.mass_kg
            side=2*c.cube_half_side_m
            omega=state.object_angular_velocity_rad_s+6*torch.cross(
                lever/side,attraction/c.mass_kg,dim=-1).sum(1)/side
            if local_impulse is not None:
                edge_normal=torch.cat((normal[:,:2],normal[:,2:3]),1)
                cap=c.mass_kg*c.residual_delta_v_cap_m_s
                coefficients=local_impulse.clamp(-cap,cap)/count
                coefficients=torch.cat((coefficients[...,:1].clamp_min(0),coefficients[...,1:]),-1)
                gate=torch.cat((gap[:,:2].abs(),gap[:,2:].abs().amin(-1,keepdim=True)),-1)<=c.contact_gate_m
                world=torch.einsum('bnij,bnj->bni',_contact_basis(edge_normal),coefficients)
                mu=coefficients.new_tensor([c.finger_friction]*2+[c.table_friction])[None,:,None]
                world=_project_friction_cone(world,edge_normal,mu)*gate[...,None]
                edge_lever=torch.cat((lever[:,:2],(lever[:,2:]*support_patch[...,None]).sum(1,keepdim=True)),1)
                velocity=velocity+world.sum(1)/c.mass_kg
                omega=omega+6*torch.cross(edge_lever/side,world/c.mass_kg,dim=-1).sum(1)/side
                used_total=used_total+world
            state=replace(state,object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega)
            state=self._velocity_solve(state,dt,attraction)
            state=replace(state,object_position_m=state.object_position_m+state.object_velocity_m_s*dt,
                          object_quaternion_wxyz=_quaternion_step(state.object_quaternion_wxyz,state.object_angular_velocity_rad_s,dt))
            state=self._project_positions(state)
            state=replace(state,object_yaw_rad=_yaw(state.object_quaternion_wxyz))
        gaps,_,_=self.gaps_and_normals(state)
        return replace(state,contact_probability=(gaps.abs()<=c.contact_gate_m).to(gaps.dtype)),used_total
