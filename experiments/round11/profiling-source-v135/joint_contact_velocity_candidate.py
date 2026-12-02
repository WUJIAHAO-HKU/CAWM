"""Complete a failed contact solve with the shared jaw velocity coordinate.

This development candidate keeps the existing instantaneous post-contact
boundary-velocity convention. The contact projection includes finite declared
finger inertia, rather than treating incompatible closure as an immovable
boundary. It reconstructs from the microstep input and retained motor/tangent
impulses once. Original force, speed, friction and nonpenetration audits remain.
"""
import inspect, textwrap
import torch
from joint_velocity_boundary_candidate import joint_projection
from pressure_selection import prepare_pressure_geometry
from pressure_lower_bound import secondary_pressure_lower_bound
from coupled_repair import audit_feasible


def complete(physics, state, dt, gap, normal, lever, boundary, drive_Ns, tangent_Ns, attraction_Ns):
    c=physics.cfg; mass=c.mass_kg; side=2*c.cube_half_side_m
    dtype=gap.dtype; n=normal.double(); r=lever.double(); bd=boundary.double(); g=gap.double()
    axes,_,_=physics._position_axes_and_q(state); axes=axes.double()
    ratio=mass/sum(physics.position_specification.finger_mass_kg)
    drive=drive_Ns.double()/mass; tangent=tangent_Ns.double()/mass
    adh=attraction_Ns.double().norm(dim=-1)/mass
    mu=n.new_tensor([c.finger_friction]*2+[c.table_friction]*8)[None]
    pack=prepare_pressure_geometry(r[:,2:]/side)
    raw=state.finger_velocity_m_s.double()
    if state.finger_angular_velocity_rad_s is not None:
        raw=raw+torch.cross(state.finger_angular_velocity_rad_s.double(),
            state.object_position_m[:,None].double()+r[:,:2]-state.finger_tip_m.double(),dim=-1)
    ctx=physics._position_context
    free_q=((state.finger_joint_position_m.double()-ctx['q_before'].double())/dt).mean(-1)
    free_q=free_q+((bd[:,:2]-raw)*axes).sum(-1).mean(-1)
    history=[]
    for iteration in range(8):
        retained=n*drive[...,None]+tangent
        free_v=state.object_velocity_m_s.double()+retained.sum(1)
        free_w=state.object_angular_velocity_rad_s.double()+6*torch.cross(r,retained,dim=-1).sum(1)/(side*side)
        pv,pw,total,qp_valid,qp=joint_projection(free_v,free_w,gap=g,normal=n,lever=r,boundary=bd,
            side=side,dt=dt,joint_axes=axes,joint_inverse_mass_ratio=ratio)
        dq=qp['shared_joint_velocity_increment_m_s']
        resultant=torch.einsum('bni,bn->bi',pack[0],total[:,2:])
        floor_y=torch.stack((pv[:,2],pw[:,0]*side,pw[:,1]*side),-1)
        lower=torch.zeros_like(total[:,2:]) if c.table_friction==0 else (tangent[:,2:].norm(dim=-1)/c.table_friction-adh[:,2:]).clamp_min(0)
        floor,pressure_valid=secondary_pressure_lower_bound(resultant,floor_y,g[:,2:].clamp_min(0)/dt,pack,lower)
        selected=torch.cat((total[:,:2],torch.where(pressure_valid[:,None],floor,total[:,2:])),1)
        applied=n*selected[...,None]
        v64=free_v+applied.sum(1); w64=free_w+6*torch.cross(r,applied,dim=-1).sum(1)/(side*side)
        corrected_boundary=torch.cat((bd[:,:2]+axes*dq[:,None,None],bd[:,2:]),1).to(dtype)
        velocity=v64.to(dtype); omega=w64.to(dtype)
        normal_Ns=(selected*mass).to(dtype); final_tangent=(tangent*mass).to(dtype)
        feasible,metrics,ntol,ctol,flags=audit_feasible(c,gap,normal,lever/side,corrected_boundary,
            velocity,omega*side,normal_Ns/mass,drive_Ns/mass,final_tangent/mass,attraction_Ns.norm(dim=-1)/mass,dt)
        # Normal projection is a dissipative generalized-velocity projection.
        kinetic=.5*((v64.square()-free_v.square()).sum(-1)+(side*side/6)*(w64.square()-free_w.square()).sum(-1)+dq.square()/ratio)
        work=(applied*bd).sum((-1,-2))
        scale=.5*(v64.square().sum(-1)+free_v.square().sum(-1)+(side*side/6)*(w64.square().sum(-1)+free_w.square().sum(-1))+dq.square()/ratio)+work.abs()
        energy_valid=kinetic-work<=256*torch.finfo(torch.float64).eps*scale
        eps=torch.finfo(dtype).eps
        q_speed=free_q+dq
        speed_ok=q_speed.abs()<=physics.position_specification.maximum_joint_speed_m_s*(1+32*eps)
        valid=qp_valid&pressure_valid&feasible&energy_valid&speed_ok
        history.append(dict(iteration=iteration,valid=valid.detach(),QP_valid=qp_valid.detach(),pressure_valid=pressure_valid.detach(),
            constraints=flags.detach(),energy_valid=energy_valid.detach(),speed_valid=speed_ok.detach()))
        if bool(valid.all()):break
        # Reproject existing tangent loads; external forces are not repeated.
        radius=mu*(total+drive+adh).clamp_min(0)
        length=tangent.norm(dim=-1,keepdim=True)
        proposed=tangent*torch.minimum(torch.ones_like(length),radius[...,None]/torch.where(length>0,length,torch.ones_like(length)))
        tangent=torch.where((~valid&qp_valid)[:,None,None],proposed,tangent)
    return dict(velocity=velocity,omega=omega,normal_Ns=normal_Ns,tangent_Ns=final_tangent,boundary=corrected_boundary,
        valid=valid,metrics=metrics,normal_tolerance=ntol,cone_tolerance=ctol,flags=flags,
        audit=dict(history=history,normal_projection=qp,final_q_velocity_m_s=q_speed,
            joint_velocity_increment_m_s=dq,joint_inverse_mass_ratio=ratio,
            energy_minus_boundary_work_per_mass=kinetic-work,
            force_and_speed_limits_changed=False,external_impulses_reapplied=False))


def repair(physics,state,dt,gap,normal,lever,boundary,velocity,omega,normal_Ns,drive_Ns,tangent_Ns,attraction,
           valid,motor_valid,metrics,ntol,ctol,flags):
    ids=(~valid).nonzero(as_tuple=False).flatten()
    if not len(ids) or not getattr(physics,'_shared_joint_velocity_enabled',False):
        return velocity,omega,normal_Ns,tangent_Ns,boundary,valid,metrics,ntol,ctol,flags
    # Keep the real actuator projection context for the corresponding rows.
    from dataclasses import fields,replace
    ctx=physics._position_context
    sliced=replace(state,**{f.name:getattr(state,f.name)[ids] for f in fields(state) if torch.is_tensor(getattr(state,f.name))})
    physics._position_context={k:(v[ids] if torch.is_tensor(v) and v.ndim and len(v)==len(gap) else v) for k,v in ctx.items()}
    try:
        candidate=complete(physics,sliced,dt,gap[ids],normal[ids],lever[ids],boundary[ids],drive_Ns[ids],tangent_Ns[ids],attraction[ids])
    finally:
        physics._position_context=ctx
    good=candidate['valid']&motor_valid[ids]
    physics.last_joint_contact_response_audit=dict(candidate['audit'],indices=ids.detach(),accepted=good.detach())
    result=[]
    for old,key in [(velocity,'velocity'),(omega,'omega'),(normal_Ns,'normal_Ns'),(tangent_Ns,'tangent_Ns'),
                    (boundary,'boundary'),(valid,'valid'),(metrics,'metrics'),(ntol,'normal_tolerance'),
                    (ctol,'cone_tolerance'),(flags,'flags')]:
        new=candidate[key];mask=good.reshape(-1,*([1]*(new.ndim-1)))
        result.append(old.index_copy(0,ids,torch.where(mask,new,old[ids])))
    return tuple(result)


def install(model):
    import fast_predictor
    model.physics._shared_joint_velocity_enabled=True
    if getattr(fast_predictor,'_shared_joint_velocity_completion_installed',False):return
    s=textwrap.dedent(inspect.getsource(fast_predictor.AcceleratedCAD._velocity_solve))
    needle='    from canonical_contact_loads import canonicalize_unloaded_tangents'
    assert s.count(needle)==1
    s=s.replace(needle,"    velocity,omega,normal_j,tangent_j,boundary,valid,metrics,normal_tol,cone_tol,flags=repair_shared_joint_velocity(self,state,dt,gap,normal,lever,boundary,velocity,omega,normal_j,drive_j,tangent_j,attraction,valid,motor_solution_valid,metrics,normal_tol,cone_tol,flags)\n"+needle)
    namespace=dict(fast_predictor.AcceleratedCAD._velocity_solve.__globals__)
    namespace['repair_shared_joint_velocity']=repair
    exec(compile(s,'<full-contact-with-shared-finger-velocity-completion>','exec'),namespace)
    fast_predictor.AcceleratedCAD._velocity_solve=namespace['_velocity_solve']
    fast_predictor._shared_joint_velocity_completion_installed=True
