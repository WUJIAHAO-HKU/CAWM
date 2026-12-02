"""Pure Tensor contact solver extracted from frozen v2, with hoisted tiny-QPs.
No diagnostics, CPU reads, early stopping, or input mutation inside the kernel.
The fixed16friction+24normal iteration count and all physical priors are retained.
"""
import torch
import torch.nn.functional as F
from implicit_drive import implicit_drive
from tiny_qp_tensors import constant,prepare_floor_geometry,floor_normal_prepared,prepare_finger_geometry,finger_normal_prepared

def make_contact_kernel(cfg):
    def contact_kernel(gap,normal,lever,boundary_v,initial_velocity,initial_omega,finger_tip_m,commanded_aperture_m,attraction,dt):
        c=cfg
        valid_all=torch.ones(gap.shape[0],device=gap.device,dtype=torch.bool)
        side=2*c.cube_half_side_m
        # Equivalent impulse/velocity coordinates prevent 1/I ~ 1e18 SI
        # intermediates from overflowing during multi-step FP32 backprop.
        # j = J/m, w = omega*side, r = lever/side; cube inertia becomes 1/6.
        lever=lever/side
        inv_mass,inv_inertia=1.,6.
        velocity=initial_velocity
        omega=initial_omega*side
        relative=velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary_v
        active=(gap<=c.contact_skin_m)|(gap+(relative*normal).sum(-1)*dt<=0)
        friction_possible=active.clone()
        floor_physical_active=active[:,2:].any(-1)
        # All8 support inequalities enter the normal QP. Positive gap/dt bias
        # supplies slack; distant corners need no impulse and receive no dry
        # friction without compressive load. Adhesion stays on its patch.
        active=torch.cat((active[:,:2],torch.ones_like(active[:,2:])),1)
        mu=constant([c.finger_friction]*2+[c.table_friction]*8,gap)[None,:,None]
        moment=torch.cross(lever,normal,dim=-1)
        matrix=inv_mass*torch.einsum('bni,bmi->bnm',normal,normal)
        matrix=matrix+inv_inertia*torch.einsum('bni,bmi->bnm',moment,moment)
        matrix=matrix*active[:,:,None]*active[:,None,:]
        row_bound=matrix.abs().sum(-1).clamp_min(inv_mass)
        tangent_bound=((inv_mass+inv_inertia*lever.square().sum(-1))*friction_possible).sum(-1,keepdim=True).clamp_min(inv_mass)
        bias=gap.clamp_min(0)/dt
        adhesive_normal=(attraction/c.mass_kg).norm(dim=-1)
        opposed=(normal[:,0]*normal[:,1]).sum(-1)<-1+1e-6
        touching=(gap[:,:2].abs()<=c.contact_skin_m).all(-1)
        spacing=(finger_tip_m[:,1]-finger_tip_m[:,0]).norm(dim=-1)
        free_spacing=commanded_aperture_m[:,0]+c.finger_command_tip_offset_m
        # Force is determined by a declared mechanical compliance and command
        # error. The actuator force limit is NOT a source of arbitrary preload.
        closing_axis=F.normalize(finger_tip_m[:,1]-finger_tip_m[:,0],dim=-1,eps=1e-12)
        alignment=(normal[:,:2]*closing_axis[:,None]).sum(-1).abs()
        compression=(.5*(spacing-free_spacing).clamp_min(0))[:,None]*alignment
        normal_velocity=(relative*normal).sum(-1)[:,:2]
        drive,drive_valid=implicit_drive(matrix[:,:2,:2],normal_velocity,gap[:,:2],compression,
            gap[:,:2]<=c.contact_skin_m,mass_kg=c.mass_kg,stiffness_n_m=c.finger_closure_stiffness_n_m,
            max_force_n=c.actuator_force_limit_n,dt_s=dt)
        valid_all=valid_all&drive_valid
        preload=torch.cat((drive,torch.zeros_like(gap[:,2:])),1)
        # These are actual servo-generated contact impulses. Non-antipodal
        # geometry produces a real net force/torque, not free friction credit.
        driven=normal*preload[...,None]
        velocity=velocity+driven.sum(1)
        omega=omega+6*torch.cross(lever,driven,dim=-1).sum(1)
        normal_limit=gap.new_full(gap.shape,float('inf'))
        normal_limit=torch.cat(((c.hard_normal_reaction_guard_n*dt/c.mass_kg-preload[:,:2]).clamp_min(0),normal_limit[:,2:]),-1)
        normal_impulse=torch.zeros_like(gap)
        tangent_impulse=torch.zeros_like(lever)
        base_velocity,base_omega=velocity,omega
        def velocities(j):
            return (base_velocity+j.sum(1)*inv_mass,
                    base_omega+torch.cross(lever,j,dim=-1).sum(1)*inv_inertia)

        floor_pack=prepare_floor_geometry(lever[:,2:],gap[:,2:],dt)
        finger_pack=prepare_finger_geometry(matrix[:,:2,:2])
        def floor_project(v,w):
            nonlocal valid_all
            y=torch.stack((v[:,2],w[:,0],w[:,1]),-1)
            # Solve the total unilateral floor load, rather than repeatedly
            # adding nonnegative corrections to stale vertex pressures.
            old_effect=torch.einsum('bni,bn->bi',floor_pack[0],normal_impulse[:,2:].double())*floor_pack[2]
            free_y=y.double()-old_effect
            out,j,valid=floor_normal_prepared(free_y,floor_pack)
            out=out.to(v.dtype);j=j.to(gap.dtype)
            valid_all=valid_all&valid
            return (torch.cat((v[:,:2],out[:,:1]),-1),
                    torch.cat((out[:,1:],w[:,2:3]),-1),
                    j)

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
        qualifies=touching&(~floor_physical_active)
        qualifies=qualifies&((boundary_delta*axis).sum(-1).abs()<=1e-8)
        qualifies=qualifies&(total_n>=0).all(-1)&(total_n<=c.hard_normal_reaction_guard_n*dt/c.mass_kg).all(-1)
        qualifies=qualifies&(pair_t.norm(dim=-1)<=c.finger_friction*total_n+1e-25).all(-1)
        # Only compressive corrective impulses are used by the generic normal
        # solver. Balanced squeezing itself is carried in the preload budget.
        # General2-point sticking is accepted only after the actual force
        # budget/Coulomb tests above; an antipodal normal is not assumed.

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
            residual=(vn+bias)[:,:2]-torch.einsum('bij,bj->bi',matrix[:,:2,:2],normal_impulse[:,:2])
            finger,valid=finger_normal_prepared(finger_pack,residual,normal_limit[:,:2]*active[:,:2])
            valid_all=valid_all&valid
            proposed=torch.cat((finger,normal_impulse[:,2:]),-1)
            # Preserve the analytical balanced-force candidate; the generic
            # path is used when it is unavailable or a third boundary exists.
            proposed=torch.where(qualifies[:,None],normal_impulse,proposed)
            delta_n=proposed-normal_impulse
            delta=normal*delta_n[...,None]
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            normal_impulse=proposed
            velocity,omega,floor_j=floor_project(velocity,omega)
            normal_impulse=torch.cat((normal_impulse[:,:2],floor_j),-1)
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
            residual=((relative*normal).sum(-1)+bias)[:,:2]-torch.einsum('bij,bj->bi',matrix[:,:2,:2],normal_impulse[:,:2])
            finger,valid=finger_normal_prepared(finger_pack,residual,normal_limit[:,:2]*active[:,:2])
            valid_all=valid_all&valid
            delta_n=torch.cat((finger-normal_impulse[:,:2],torch.zeros_like(normal_impulse[:,2:])),1)
            delta_n=torch.where(qualifies[:,None],torch.zeros_like(delta_n),delta_n)
            delta=normal*delta_n[...,None]
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            normal_impulse=normal_impulse+delta_n
            velocity,omega,floor_j=floor_project(velocity,omega)
            normal_impulse=torch.cat((normal_impulse[:,:2],floor_j),-1)
        return velocity,omega/side,normal_impulse*c.mass_kg,preload*c.mass_kg,qualifies,total_n,pair_t.norm(dim=-1),(boundary_delta*axis).sum(-1),valid_all,tangent_impulse*c.mass_kg,drive_valid

    return contact_kernel
