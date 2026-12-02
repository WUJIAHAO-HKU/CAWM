"""One exact coupled total-normal completion of an already failed base solve.

Old corrective normals are removed before solving total corrective loads.
Gravity, adhesion, motor-drive and tangent impulses remain applied once.
No guard is clipped and the original complete contact audit remains decisive.
"""
import torch
from normal_feasibility import normal_project
from pressure_selection import prepare_pressure_geometry
from pressure_lower_bound import secondary_pressure_lower_bound
from coupled_repair import audit_feasible

def complete_total_normal(c,gap,normal,lever,boundary,velocity,omega,normal_Ns,drive_Ns,tangent_Ns,attraction_Ns,dt,*,initial_velocity=None,initial_omega=None):
    dtype=velocity.dtype;mass=c.mass_kg;side=2*c.cube_half_side_m
    gap64=gap.double();normal64=normal.double();lever64=lever.double();boundary64=boundary.double()
    v=velocity.double();w=omega.double();old=normal_Ns.double()/mass;drive=drive_Ns.double()/mass;tangent=tangent_Ns.double()/mass;adh=attraction_Ns.double().norm(dim=-1)/mass
    # Removing the actual old total corrective impulses is essential: this is
    # a replacement normal solution, never a second application of old load.
    removed=normal64*old[...,None]
    free_v=v-removed.sum(1);free_w=w-6*torch.cross(lever64,removed,dim=-1).sum(1)/(side*side)
    if (initial_velocity is None)!=(initial_omega is None):raise ValueError('Both current microstep input velocity fields are required')
    reconstruction_delta=None
    if initial_velocity is not None:
        # When an intermediate legacy block solve itself failed, reconstruct
        # from the actual current input and retained drive/tangent impulses.
        # The input already contains this microstep's gravity and attraction.
        retained=normal64*drive[...,None]+tangent
        direct_v=initial_velocity.double()+retained.sum(1)
        direct_w=initial_omega.double()+6*torch.cross(lever64,retained,dim=-1).sum(1)/(side*side)
        reconstruction_delta=torch.cat((direct_v-free_v,(direct_w-free_w)*side),-1)
        free_v,free_w=direct_v,direct_w
    projected_v,projected_w,total,qp_valid,qp=normal_project(free_v,free_w,gap=gap64,normal=normal64,lever=lever64,boundary=boundary64,side=side,dt=dt)
    pack=prepare_pressure_geometry(lever64[:,2:]/side);a=pack[0]
    resultant=torch.einsum('bni,bn->bi',a,total[:,2:])
    floor_y=torch.stack((projected_v[:,2],projected_w[:,0]*side,projected_w[:,1]*side),-1)
    bias=gap64[:,2:].clamp_min(0)/dt
    lower=torch.zeros_like(total[:,2:]) if c.table_friction==0 else (tangent[:,2:].norm(dim=-1)/c.table_friction-adh[:,2:]).clamp_min(0)
    floor,pressure_valid=secondary_pressure_lower_bound(resultant,floor_y,bias,pack,lower)
    total=torch.cat((total[:,:2],floor),-1)
    applied=normal64*total[...,None]
    corrected_v=free_v+applied.sum(1);corrected_w=free_w+6*torch.cross(lever64,applied,dim=-1).sum(1)/(side*side)
    final_v=corrected_v.to(dtype);final_w=corrected_w.to(dtype);final_n=(total*mass).to(dtype)
    valid,metrics,ntol,ctol,flags=audit_feasible(c,gap,normal,lever/side,boundary,final_v,final_w*side,final_n/mass,drive_Ns/mass,tangent_Ns/mass,attraction_Ns.norm(dim=-1)/mass,dt)
    valid=valid&qp_valid&pressure_valid
    kinetic=.5*((corrected_v.square()-free_v.square()).sum(-1)+(side*side/6)*(corrected_w.square()-free_w.square()).sum(-1))
    boundary_work=(normal64*total[...,None]*boundary64).sum((-1,-2))
    energy_scale=.5*(corrected_v.square().sum(-1)+free_v.square().sum(-1)+(side*side/6)*(corrected_w.square().sum(-1)+free_w.square().sum(-1)))+boundary_work.abs()
    energy_bound=256*torch.finfo(torch.float64).eps*energy_scale
    energy_valid=(kinetic-boundary_work)<=energy_bound
    valid=valid&energy_valid
    audit=dict(qp_valid=qp_valid,pressure_valid=pressure_valid,original_constraints_feasible=flags.all(-1),constraint_flags=flags,normal_projection=qp,
               normal_replacement_per_mass=total-old,normal_total_per_mass=total,normal_energy_minus_boundary_work_per_mass=kinetic-boundary_work,
               legacy_free_reconstruction_delta_normalized=reconstruction_delta,
               normal_energy_roundoff_bound_per_mass=energy_bound,energy_valid=energy_valid,valid=valid,
               force_convention='30nN motor impulse retained; total corrective normal checked against separate3uN guard, never clipped',
               scope='Single total-normal completion of a failed base; no repeated gravity/adhesion/drive/tangent solve')
    return final_v,final_w,final_n,tangent_Ns,valid,metrics,ntol,ctol,flags,audit
