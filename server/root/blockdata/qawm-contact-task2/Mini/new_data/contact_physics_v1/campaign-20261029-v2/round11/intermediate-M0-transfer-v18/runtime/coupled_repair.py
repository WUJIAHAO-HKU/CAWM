"""Separate bounded feasibility repair, not another physical force application.

The base's40 iterations remain intact. Already-feasible rows are identities.
Only the existing normal/tangent impulses are replaced, with delta impulses
applied to the current velocity. No mechanical preload is applied twice.
"""
import torch
from tiny_qp_tensors import constant,prepare_floor_geometry, floor_normal_prepared, prepare_finger_geometry, finger_normal_prepared
from pressure_lower_bound import secondary_pressure_lower_bound


def audit_feasible(c,gap,normal,r,boundary,v,w,n,drive,t,adh,dt):
    relative=v[:,None]+torch.cross(w[:,None].expand_as(r),r,dim=-1)-boundary
    bias=gap.clamp_min(0)/dt
    slack=(relative*normal).sum(-1)+bias
    actual_n=n+drive
    mu=constant([c.finger_friction]*2+[c.table_friction]*8,gap)[None]
    norm=t.norm(dim=-1);capacity=mu*(actual_n+adh).clamp_min(0)
    moment=torch.cross(r,normal,dim=-1)
    matrix=normal@normal.transpose(1,2)+6*(moment@moment.transpose(1,2))
    eps=torch.finfo(v.dtype).eps
    scale=v.norm(dim=-1)[:,None]+w.norm(dim=-1)[:,None]*r.norm(dim=-1)+boundary.norm(dim=-1)
    load=torch.einsum('bij,bj->bi',matrix.abs(),actual_n.abs())
    ntol=1e-10+32*eps*(scale+load)
    ctol=1e-10+32*eps*(norm+capacity)
    limit=c.hard_normal_reaction_guard_n*dt/c.mass_kg
    gtol=1e-10+32*eps*(actual_n[:,:2].abs()+limit)
    work=(n[:,2:]*slack[:,2:]).abs()
    wtol=n[:,2:].abs()*ntol[:,2:]+1e-20
    flags=torch.stack(((slack>=-ntol).all(-1),(norm-capacity<=ctol).all(-1),
        (actual_n>=-ctol).all(-1),(actual_n[:,:2]<=limit+gtol).all(-1),
        (work<=wtol).all(-1),torch.isfinite(v).all(-1)&torch.isfinite(w).all(-1)&torch.isfinite(n).all(-1)&torch.isfinite(t).all((-2,-1))),-1)
    metrics=torch.stack(((-slack).clamp_min(0).amax(-1),(norm-capacity).clamp_min(0).amax(-1),
        work.amax(-1),(actual_n[:,:2]-limit).clamp_min(0).amax(-1),(-actual_n).clamp_min(0).amax(-1)),-1)
    return flags.all(-1),metrics,ntol,ctol,flags


def make_repair_kernel(c):
    def repair(gap,normal,lever_m,boundary,initial_v,initial_w,working_v,working_w,
               normal_Ns,drive_Ns,tangent_Ns,qualifies,attraction_Ns,dt):
        side=2*c.cube_half_side_m;r=lever_m/side
        v=working_v;w=working_w*side;n=normal_Ns/c.mass_kg;drive=drive_Ns/c.mass_kg;t=tangent_Ns/c.mass_kg
        adh=(attraction_Ns/c.mass_kg).norm(dim=-1)
        initial_rel=initial_v[:,None]+torch.cross((initial_w*side)[:,None].expand_as(r),r,dim=-1)-boundary
        active=(gap<=c.contact_skin_m)|(gap+(initial_rel*normal).sum(-1)*dt<=0)
        moment=torch.cross(r,normal,dim=-1)
        matrix=normal@normal.transpose(1,2)+6*(moment@moment.transpose(1,2))
        matrix=matrix*active[:,:,None]*active[:,None,:]
        limit=(c.hard_normal_reaction_guard_n*dt/c.mass_kg-drive[:,:2]).clamp_min(0)
        finger_pack=prepare_finger_geometry(matrix[:,:2,:2]);floor_pack=prepare_floor_geometry(r[:,2:],gap[:,2:],dt)
        bias=gap.clamp_min(0)/dt
        mu=constant([c.finger_friction]*2+[c.table_friction]*8,gap)[None,:,None]
        done,_,_,_,_=audit_feasible(c,gap,normal,r,boundary,v,w,n,drive,t,adh,dt)
        valid=torch.ones_like(done);iterations=torch.zeros_like(done,dtype=torch.long)
        for _ in range(64):
            before_v,before_w,before_n,before_t=v,w,n,t
            iterations=iterations+(~done).to(iterations.dtype)
            rel=v[:,None]+torch.cross(w[:,None].expand_as(r),r,dim=-1)-boundary
            residual=((rel*normal).sum(-1)+bias)[:,:2]-torch.einsum('bij,bj->bi',matrix[:,:2,:2],n[:,:2])
            finger,finger_valid=finger_normal_prepared(finger_pack,residual,limit*active[:,:2])
            dn=torch.cat((finger-n[:,:2],torch.zeros_like(n[:,2:])),1)
            dn=torch.where(qualifies[:,None],torch.zeros_like(dn),dn)
            impulse=normal*dn[...,None]
            v=v+impulse.sum(1);w=w+6*torch.cross(r,impulse,dim=-1).sum(1);n=n+dn
            y=torch.stack((v[:,2],w[:,0],w[:,1]),-1)
            effect=torch.einsum('bni,bn->bi',floor_pack[0],n[:,2:].double())*floor_pack[2]
            free_y=y.double()-effect
            projected,floor,floor_valid=floor_normal_prepared(free_y,floor_pack)
            if c.table_friction>0:
                lower=(t[:,2:].norm(dim=-1)/c.table_friction-adh[:,2:]).clamp_min(0)
                resultant=(projected-free_y)/floor_pack[2]
                preserving,preserve_valid=secondary_pressure_lower_bound(resultant,projected,floor_pack[1],floor_pack[-1],lower)
                floor=torch.where(preserve_valid[:,None],preserving,floor)
            projected=projected.to(v.dtype);floor=floor.to(n.dtype)
            v=torch.cat((v[:,:2],projected[:,:1]),-1);w=torch.cat((projected[:,1:],w[:,2:3]),-1)
            n=torch.cat((n[:,:2],floor),-1)
            valid=valid&((finger_valid&floor_valid)|done)
            v=torch.where(done[:,None],before_v,v);w=torch.where(done[:,None],before_w,w)
            n=torch.where(done[:,None],before_n,n)
            feasible,_,_,_,_=audit_feasible(c,gap,normal,r,boundary,v,w,n,drive,t,adh,dt)
            done=done|(feasible&valid)
            # Feasibility projection of the existing tangent, not another
            # gradient/physical friction update. Apply only its change.
            capacity=mu*(n+drive+adh).clamp_min(0)[...,None]
            proposed=t*(capacity/t.norm(dim=-1,keepdim=True).clamp_min(1e-12)).clamp_max(1)
            proposed=torch.where(done[:,None,None],t,proposed)
            delta=proposed-t
            v=v+delta.sum(1);w=w+6*torch.cross(r,delta,dim=-1).sum(1);t=proposed
        feasible,metrics,ntol,ctol,flags=audit_feasible(c,gap,normal,r,boundary,v,w,n,drive,t,adh,dt)
        return v,w/side,n*c.mass_kg,t*c.mass_kg,feasible&valid,metrics,ntol,ctol,flags,iterations
    return repair
