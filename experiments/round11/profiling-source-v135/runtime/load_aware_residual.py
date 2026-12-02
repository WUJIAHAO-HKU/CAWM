"""Bounded signed corrections around an existing model contact impulse.

All impulses are represented internally as J/m to avoid SI-square underflow.
The network does not create load or friction credit at an unloaded contact.
No straight-through derivative or smoothed cone apex is used. Normal and
friction feasibility are distinct from a maximum-dissipation constitutive law.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F

@dataclass(frozen=True)
class ResidualLimits:
    mass_kg:float
    cube_side_m:float
    impulse_cap_n_s:float
    actuator_force_limit_n:float=30e-9
    hard_normal_reaction_guard_n:float=3e-6
    loaded_fraction:float=.25

def contact_basis(normal):
    reference=F.one_hot(normal.abs().argmin(-1),3).to(normal.dtype)
    tangent=F.normalize(torch.cross(normal,reference,dim=-1),dim=-1,eps=1e-12)
    return torch.stack((normal,tangent,torch.cross(normal,tangent,dim=-1)),-1)

def _disk(vector,radius):
    length=vector.norm(dim=-1)
    denominator=torch.where(length>0,length,torch.ones_like(length))
    roundoff=torch.finfo(vector.dtype).eps*32*(length+radius.abs())
    return torch.where((length<=radius+roundoff)[...,None],vector,vector*(radius/denominator)[...,None])

def _body_delta(impulse_per_mass,lever,side):
    return impulse_per_mass.sum(1),6*torch.cross(lever,impulse_per_mass,dim=-1).sum(1)/(side*side)

def load_aware_proposal(*,normal,base_normal_impulse_n_s,base_tangent_impulse_n_s,
                        cohesive_impulse_n_s,model_contact_active,local_impulse_n_s,
                        mu,limits:ResidualLimits,dt_s):
    """Return10-contact total loads and increment before normal projection.

    First2 contacts are fingers; remaining contacts share the floor network
    edge by existing normal+cohesive load. The network has exactly3x3 local
    coordinates. Existing servo preload is already included in base_normal.
    """
    mass=limits.mass_kg;cap=limits.impulse_cap_n_s/mass
    n=base_normal_impulse_n_s/mass;t=base_tangent_impulse_n_s/mass;adh=cohesive_impulse_n_s/mass
    if normal.shape!=t.shape or n.shape!=normal.shape[:2] or local_impulse_n_s.shape!=(len(n),3,3):raise ValueError('Wrong contact/residual shapes')
    if normal.shape[1]<3:raise ValueError('Two fingers and at least one floor contact required')
    if cap<=0 or mass<=0:raise ValueError('Positive physical cap/mass required')
    if not all(bool(torch.isfinite(x).all()) for x in (normal,n,t,adh,local_impulse_n_s,mu)):raise ValueError('Nonfinite load-aware input')
    load=(n+adh).clamp_min(0)
    active=model_contact_active&(load>0)
    radius=mu*(n+adh)
    numerical=torch.finfo(n.dtype).eps*32*torch.maximum(load.abs(),n.new_full((),cap))
    cone_length=t.norm(dim=-1)
    cone_roundoff=torch.finfo(n.dtype).eps*32*(cone_length+radius.abs())
    base_feasible=(n>=0)&(adh>=0)&(cone_length<=radius+cone_roundoff)
    guard_per_mass=limits.hard_normal_reaction_guard_n*dt_s/mass
    base_feasible=torch.cat((base_feasible[:,:2]&(n[:,:2]<=guard_per_mass),base_feasible[:,2:]),-1)
    # No silent baseline repair: an infeasible supplied base load disables the
    # learned increment and is exposed to the caller in the returned audit.
    active=active&base_feasible.all(-1,keepdim=True)
    floor=load[:,2:]*active[:,2:];total=floor.sum(-1,keepdim=True)
    denominator=torch.where(total>0,total,torch.ones_like(total))
    weights=torch.cat((active[:,:2].to(n.dtype),floor/denominator),-1)
    groups=torch.cat((torch.arange(2,device=n.device),torch.full((n.shape[1]-2,),2,device=n.device,dtype=torch.long)))
    local=(local_impulse_n_s/mass).clamp(-cap,cap)[:,groups]*weights[...,None]
    change_bound=torch.minimum(n.new_full(n.shape,cap)*weights,limits.loaded_fraction*load)
    positive=change_bound
    upper_guard=n.new_full(n.shape,float('inf'))
    upper_guard[:,:2]=limits.hard_normal_reaction_guard_n*dt_s/mass
    positive=torch.minimum(positive,(upper_guard-n).clamp_min(0))
    negative=torch.minimum(change_bound,n)
    dn=torch.maximum(torch.minimum(local[...,0],positive),-negative)
    corrected_n=n+dn
    basis=contact_basis(normal)
    dtan=torch.einsum('bnij,bnj->bni',basis[...,1:],local[...,1:])
    proposed_t=t+dtan
    corrected_t=_disk(proposed_t,mu*(corrected_n+adh))
    # Disabled contacts retain the original load bitwise, even if its
    # feasibility audit failed; they do not receive a new fake contact force.
    corrected_n=torch.where(active,corrected_n,n)
    corrected_t=torch.where(active[...,None],corrected_t,t)
    increment=normal*(corrected_n-n)[...,None]+corrected_t-t
    return dict(normal_per_mass=corrected_n,tangent_per_mass=corrected_t,
                impulse_increment_per_mass=increment,base_normal_per_mass=n,
                base_tangent_per_mass=t,cohesive_per_mass=adh,
                baseline_cone_feasible=base_feasible,active_loaded=active,
                group_weights=weights,normal_change_per_mass=corrected_n-n,
                disk_inside=(proposed_t.norm(dim=-1)<=mu*(corrected_n+adh)))

def apply_load_aware_residual(*,baseline_velocity_m_s,baseline_omega_rad_s,gap_m,
                             normal,lever_m,boundary_velocity_m_s,
                             base_normal_impulse_n_s,base_tangent_impulse_n_s,
                             cohesive_impulse_n_s,model_contact_active,
                             local_impulse_n_s,mu,limits:ResidualLimits,dt_s,
                             normal_projection,baseline_normal_arithmetic_bound_m_s=None):
    """Correct total load, perform normal-only feasibility, cap extra work.

    normal_projection receives(v,w,total_n_per_mass) and must return
    (projected_v,projected_w,nonnegative_added_normal_per_mass,valid).
    It must not add gravity, attraction, motor preload or another friction
    solve. A final convex blend caps the TOTAL actual impulse increment.
    """
    proposal=load_aware_proposal(normal=normal,base_normal_impulse_n_s=base_normal_impulse_n_s,
        base_tangent_impulse_n_s=base_tangent_impulse_n_s,cohesive_impulse_n_s=cohesive_impulse_n_s,
        model_contact_active=model_contact_active,local_impulse_n_s=local_impulse_n_s,mu=mu,limits=limits,dt_s=dt_s)
    delta=proposal['impulse_increment_per_mass']
    dv,dw=_body_delta(delta,lever_m,limits.cube_side_m)
    candidate_v=baseline_velocity_m_s+dv;candidate_w=baseline_omega_rad_s+dw
    candidate_v,candidate_w,added_normal,valid=normal_projection(candidate_v,candidate_w,proposal['normal_per_mass'])
    if bool((added_normal<0).any()):raise ValueError('Final feasibility correction must add only compressive normal impulse')
    delta=delta+normal*added_normal[...,None]
    magnitude=delta.norm(dim=-1).sum(-1)
    # Bound derives from the original9 bounded residual coordinates, not a
    # tuned epsilon or an arbitrary new source of physical force.
    budget=magnitude.new_full(magnitude.shape,3*math.sqrt(3)*limits.impulse_cap_n_s/limits.mass_kg)
    budget=budget*proposal['active_loaded'].any(-1)
    safe=torch.where(magnitude>0,magnitude,torch.ones_like(magnitude))
    blend=torch.where(magnitude<=budget,torch.ones_like(magnitude),budget/safe)
    total_normal_change=proposal['normal_per_mass']+added_normal-proposal['base_normal_per_mass']
    positive_change=total_normal_change[:,:2].clamp_min(0)
    denominator=torch.where(positive_change>0,positive_change,torch.ones_like(positive_change))
    remaining=(limits.hard_normal_reaction_guard_n*dt_s/limits.mass_kg-proposal['base_normal_per_mass'][:,:2]).clamp_min(0)
    per_finger_blend=torch.where(positive_change<=remaining,torch.ones_like(positive_change),remaining/denominator)
    guard_blend=per_finger_blend.amin(-1)
    blend=torch.minimum(blend,guard_blend)
    blend=torch.where(valid,blend,torch.zeros_like(blend))
    delta=delta*blend[:,None,None]
    dv,dw=_body_delta(delta,lever_m,limits.cube_side_m)
    velocity=baseline_velocity_m_s+dv;omega=baseline_omega_rad_s+dw
    inertia=limits.mass_kg*limits.cube_side_m**2/6
    dE=limits.mass_kg*(baseline_velocity_m_s*dv).sum(-1)+inertia*(baseline_omega_rad_s*dw).sum(-1)
    dE=dE+.5*limits.mass_kg*dv.square().sum(-1)+.5*inertia*dw.square().sum(-1)
    boundary_work=limits.mass_kg*(delta*boundary_velocity_m_s).sum((-1,-2))
    relative=baseline_velocity_m_s[:,None]+torch.cross(baseline_omega_rad_s[:,None].expand_as(lever_m),lever_m,dim=-1)-boundary_velocity_m_s
    rmax=lever_m.norm(dim=-1).amax(-1)
    work_bound=limits.mass_kg*budget*relative.norm(dim=-1).amax(-1)
    work_bound=work_bound+.5*limits.mass_kg*budget.square()*(1+6*rmax.square()/limits.cube_side_m**2)
    qp_audit=getattr(normal_projection,'last_audit',None)
    qp_bound=torch.zeros_like(gap_m) if qp_audit is None else qp_audit.get('arithmetic_bound_m_s',torch.zeros_like(gap_m))
    baseline_bound=torch.zeros_like(gap_m) if baseline_normal_arithmetic_bound_m_s is None else baseline_normal_arithmetic_bound_m_s
    convex_v=baseline_velocity_m_s+blend[:,None]*(candidate_v-baseline_velocity_m_s)
    convex_w=baseline_omega_rad_s+blend[:,None]*(candidate_w-baseline_omega_rad_s)
    reconstruction=(normal.abs()*(velocity-convex_v).abs()[:,None]).sum(-1)
    reconstruction=reconstruction+(normal.abs()*torch.cross((omega-convex_w)[:,None].expand_as(lever_m),lever_m,dim=-1).abs()).sum(-1)
    feasibility_bound=(1-blend[:,None])*baseline_bound+blend[:,None]*qp_bound+reconstruction
    n_final=proposal['base_normal_per_mass']+blend[:,None]*(proposal['normal_per_mass']+added_normal-proposal['base_normal_per_mass'])
    t_final=proposal['base_tangent_per_mass']+blend[:,None,None]*(proposal['tangent_per_mass']-proposal['base_tangent_per_mass'])
    audit=dict(**proposal,normal_final_per_mass=n_final,tangent_final_per_mass=t_final,
        normal_projection_added_per_mass=added_normal,normal_projection_valid=valid,blend=blend,
        hard_guard_blend=guard_blend,normal_projection_arithmetic_bound_m_s=qp_bound,
        final_normal_arithmetic_bound_m_s=feasibility_bound,normal_reconstruction_bound_m_s=reconstruction,
        total_increment_per_mass=delta,total_increment_budget_per_mass=budget,
        positive_extra_work_j=(dE-boundary_work).clamp_min(0),kinetic_energy_increment_j=dE,
        boundary_work_j=boundary_work,extra_work_upper_bound_j=work_bound,
        work_regularization_numerator=(dE-boundary_work).clamp_min(0).square())
    return velocity,omega,audit
