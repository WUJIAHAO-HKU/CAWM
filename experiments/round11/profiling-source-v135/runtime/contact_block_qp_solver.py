"""Single-change diagnostic solver: preserve swept-active support vertices."""
import torch
import torch.nn.functional as F
from dataclasses import replace
from Mini.contact_physics_v1.native_model.physics import CubePhysics
from torch_floor_normal_qp import project_floor_normal
from torch_finger_normal_qp import solve_finger_normal

class BlockContactCubePhysics(CubePhysics):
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
        friction_possible=active.clone()
        floor_physical_active=active[:,2:].any(-1)
        # All8 support inequalities enter the normal QP. Positive gap/dt bias
        # supplies slack; distant corners need no impulse and receive no dry
        # friction without compressive load. Adhesion stays on its patch.
        active=torch.cat((active[:,:2],torch.ones_like(active[:,2:])),1)
        mu=gap.new_tensor([c.finger_friction]*2+[c.table_friction]*8)[None,:,None]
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
        spacing=(state.finger_tip_m[:,1]-state.finger_tip_m[:,0]).norm(dim=-1)
        free_spacing=state.commanded_aperture_m[:,0]+c.finger_command_tip_offset_m
        # Force is determined by a declared mechanical compliance and command
        # error. The actuator force limit is NOT a source of arbitrary preload.
        closing_axis=F.normalize(state.finger_tip_m[:,1]-state.finger_tip_m[:,0],dim=-1,eps=1e-12)
        alignment=(normal[:,:2]*closing_axis[:,None]).sum(-1).abs()
        load=(.5*c.finger_closure_stiffness_n_m*(spacing-free_spacing).clamp_min(0))[:,None]*alignment
        load=load.clamp_max(c.finger_max_force_n)*(gap[:,:2]<=c.contact_skin_m)
        preload=torch.cat((load,torch.zeros_like(gap[:,2:])),1)*dt/c.mass_kg
        # These are actual servo-generated contact impulses. Non-antipodal
        # geometry produces a real net force/torque, not free friction credit.
        driven=normal*preload[...,None]
        velocity=velocity+driven.sum(1)
        omega=omega+6*torch.cross(lever,driven,dim=-1).sum(1)
        self.last_servo_drive_impulse_n_s=preload.detach()*c.mass_kg
        normal_limit=gap.new_full(gap.shape,float('inf'))
        normal_limit=torch.cat(((c.finger_max_force_n*dt/c.mass_kg-preload[:,:2]).clamp_min(0),normal_limit[:,2:]),-1)
        normal_impulse=torch.zeros_like(gap)
        tangent_impulse=torch.zeros_like(lever)
        base_velocity,base_omega=velocity,omega
        def velocities(j):
            return (base_velocity+j.sum(1)*inv_mass,
                    base_omega+torch.cross(lever,j,dim=-1).sum(1)*inv_inertia)

        def floor_project(v,w):
            y=torch.stack((v[:,2],w[:,0],w[:,1]),-1)
            out,j=project_floor_normal(y,lever[:,2:],gap[:,2:],dt)
            return (torch.cat((v[:,:2],out[:,:1]),-1),
                    torch.cat((out[:,1:],w[:,2:3]),-1),
                    torch.cat((torch.zeros_like(gap[:,:2]),j),-1))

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
        qualifies=qualifies&(total_n>=0).all(-1)&(total_n<=c.finger_max_force_n*dt/c.mass_kg).all(-1)
        qualifies=qualifies&(pair_t.norm(dim=-1)<=c.finger_friction*total_n+1e-25).all(-1)
        # Only compressive corrective impulses are used by the generic normal
        # solver. Balanced squeezing itself is carried in the preload budget.
        # General2-point sticking is accepted only after the actual force
        # budget/Coulomb tests above; an antipodal normal is not assumed.
        self.last_sticking_candidate_accepted=qualifies.detach()
        self.last_contact_audit=dict(gap=gap[:,:2].detach(),normal=normal[:,:2].detach(),
            touching=touching.detach(),preload=preload[:,:2].detach(),
            total_n=total_n.detach(),pair_t=pair_t.norm(dim=-1).detach(),
            compatible=(boundary_delta*axis).sum(-1).detach(),qualifies=qualifies.detach(),
            cap=c.finger_max_force_n*dt/c.mass_kg,mu=c.finger_friction)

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
            finger=solve_finger_normal(matrix[:,:2,:2],residual,normal_limit[:,:2]*active[:,:2])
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
            normal_impulse=normal_impulse+floor_j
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
            finger=solve_finger_normal(matrix[:,:2,:2],residual,normal_limit[:,:2]*active[:,:2])
            delta_n=torch.cat((finger-normal_impulse[:,:2],torch.zeros_like(normal_impulse[:,2:])),1)
            delta_n=torch.where(qualifies[:,None],torch.zeros_like(delta_n),delta_n)
            delta=normal*delta_n[...,None]
            velocity=velocity+delta.sum(1)*inv_mass
            omega=omega+torch.cross(lever,delta,dim=-1).sum(1)*inv_inertia
            normal_impulse=normal_impulse+delta_n
            velocity,omega,floor_j=floor_project(velocity,omega)
            normal_impulse=normal_impulse+floor_j
        self.last_corrective_normal_impulse_n_s=normal_impulse.detach()*c.mass_kg
        return replace(state,object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega/side)
