"""Development candidate: jointly reconcile failed normal and tangent loads.

Used only in numerical replay until forward/AD and complete-window checks pass.
Retained impulses are reconstructed once from the actual substep input. All
original physical audits decide acceptance; no tolerance or guard is enlarged.
"""
import torch
from normal_feasibility import normal_project
from pressure_selection import prepare_pressure_geometry
from pressure_lower_bound import secondary_pressure_lower_bound
from coupled_repair import audit_feasible

def complete(c,gap,normal,lever,boundary,initial_v,initial_w,drive_Ns,tangent_Ns,attraction_Ns,dt,iterations=8):
    dtype=initial_v.dtype;mass=c.mass_kg;side=2*c.cube_half_side_m
    gap64=gap.double();n=normal.double();r=lever.double();bd=boundary.double()
    drive=drive_Ns.double()/mass;t=tangent_Ns.double()/mass
    adh=attraction_Ns.double().norm(dim=-1)/mass
    mu=n.new_tensor([c.finger_friction]*2+[c.table_friction]*8)[None]
    pack=prepare_pressure_geometry(r[:,2:]/side);history=[]
    for iteration in range(iterations):
        retained=n*drive[...,None]+t
        free_v=initial_v.double()+retained.sum(1)
        free_w=initial_w.double()+6*torch.cross(r,retained,dim=-1).sum(1)/(side*side)
        pv,pw,total,qp_valid,qp=normal_project(free_v,free_w,gap=gap64,normal=n,lever=r,boundary=bd,side=side,dt=dt)
        resultant=torch.einsum('bni,bn->bi',pack[0],total[:,2:])
        floor_y=torch.stack((pv[:,2],pw[:,0]*side,pw[:,1]*side),-1)
        lower=torch.zeros_like(total[:,2:]) if c.table_friction==0 else (t[:,2:].norm(dim=-1)/c.table_friction-adh[:,2:]).clamp_min(0)
        floor,pressure_valid=secondary_pressure_lower_bound(resultant,floor_y,gap64[:,2:].clamp_min(0)/dt,pack,lower)
        selected=torch.cat((total[:,:2],torch.where(pressure_valid[:,None],floor,total[:,2:])),1)
        applied=n*selected[...,None]
        v64=free_v+applied.sum(1)
        w64=free_w+6*torch.cross(r,applied,dim=-1).sum(1)/(side*side)
        v=v64.to(dtype);w=w64.to(dtype)
        normal_Ns=(selected*mass).to(dtype);tangent=(t*mass).to(dtype)
        feasible,metrics,ntol,ctol,flags=audit_feasible(c,gap,normal,lever/side,boundary,v,w*side,normal_Ns/mass,drive_Ns/mass,tangent/mass,attraction_Ns.norm(dim=-1)/mass,dt)
        kinetic=.5*((v64.square()-free_v.square()).sum(-1)+(side*side/6)*(w64.square()-free_w.square()).sum(-1))
        boundary_work=(applied*bd).sum((-1,-2))
        energy_scale=.5*(v64.square().sum(-1)+free_v.square().sum(-1)+(side*side/6)*(w64.square().sum(-1)+free_w.square().sum(-1)))+boundary_work.abs()
        energy_bound=256*torch.finfo(torch.float64).eps*energy_scale
        energy_valid=kinetic-boundary_work<=energy_bound
        valid=qp_valid&pressure_valid&feasible&energy_valid
        history.append(dict(iteration=iteration,valid=valid.detach(),qp_valid=qp_valid.detach(),pressure_valid=pressure_valid.detach(),constraint_flags=flags.detach(),metrics=metrics.detach(),energy_valid=energy_valid.detach()))
        if bool(valid.all()):break
        # Correct only infeasible tangent load. No second drive/gravity step.
        radius=mu*(total+drive+adh).clamp_min(0)
        length=t.norm(dim=-1,keepdim=True)
        denominator=torch.where(length>0,length,torch.ones_like(length))
        projected=t*torch.minimum(torch.ones_like(length),radius[...,None]/denominator)
        t=torch.where((~valid&qp_valid)[:,None,None],projected,t)
    return dict(velocity=v,omega=w,normal_Ns=normal_Ns,tangent_Ns=tangent,valid=valid,history=history,
        metrics=metrics,normal_tolerance=ntol,cone_tolerance=ctol,constraint_flags=flags,
        normal_projection=qp,energy_valid=energy_valid)

def install(model):
    """Extend failed completion only; accepted original solves stay bitwise."""
    import coupled_normal_completion as module
    if hasattr(module,'_joint_completion_counters'):return module._joint_completion_counters
    original=module.complete_total_normal
    counters=dict(calls=0,attempted_rows=0,rescued_rows=0,original_valid_rows_retained=0,
        physical_thresholds_changed=False,training_source_or_architecture_changed=False)
    def checked(c,gap,normal,lever,boundary,velocity,omega,normal_Ns,drive_Ns,tangent_Ns,attraction_Ns,dt,*,initial_velocity=None,initial_omega=None):
        old=original(c,gap,normal,lever,boundary,velocity,omega,normal_Ns,drive_Ns,tangent_Ns,attraction_Ns,dt,
            initial_velocity=initial_velocity,initial_omega=initial_omega)
        counters['calls']+=1;counters['original_valid_rows_retained']+=int(old[4].sum())
        ids=(~old[4]).nonzero(as_tuple=False).flatten()
        if not len(ids) or initial_velocity is None or initial_omega is None:return old
        counters['attempted_rows']+=len(ids)
        candidate=complete(c,gap[ids],normal[ids],lever[ids],boundary[ids],initial_velocity[ids],initial_omega[ids],
            drive_Ns[ids],tangent_Ns[ids],attraction_Ns[ids],dt)
        good=candidate['valid'];counters['rescued_rows']+=int(good.sum())
        result=list(old)
        for number,key in [(0,'velocity'),(1,'omega'),(2,'normal_Ns'),(3,'tangent_Ns'),(4,'valid'),
                           (5,'metrics'),(6,'normal_tolerance'),(7,'cone_tolerance'),(8,'constraint_flags')]:
            value=candidate[key];previous=result[number][ids]
            accepted=torch.where(good.reshape(-1,*([1]*(value.ndim-1))),value,previous)
            result[number]=result[number].index_copy(0,ids,accepted)
        result[9]=dict(old[9],valid=result[4],joint_normal_tangent_recovery=dict(indices=ids,accepted=good,history=candidate['history']))
        return tuple(result)
    module.complete_total_normal=checked
    module._joint_completion_counters=counters
    return counters
