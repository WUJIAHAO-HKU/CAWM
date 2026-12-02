"""Install post-baseline load-aware residuals without repeating external forces.

The frozen integrator receives local_impulse=None, so its original pre-contact
cone-apex residual block is absent. Its one baseline solve still applies the
usual gravity, adhesion, actuator drive and friction exactly once. This mixin
adds the new local correction only after that baseline velocity solve.
"""
from dataclasses import replace
import torch
from load_aware_residual import ResidualLimits,apply_load_aware_residual
from normal_feasibility import make_normal_projector

class LoadAwareResidualMixin:
    def step(self,state,action,local_impulse=None):
        if not hasattr(self.cfg,'actuator_force_limit_n') or self.cfg.actuator_force_limit_n!=30e-9:
            raise ValueError('Install the explicit matched30nN motor / separate reaction-guard profile first')
        if local_impulse is not None and not callable(local_impulse) and (local_impulse.shape!=(len(action),3,3) or not bool(torch.isfinite(local_impulse).all())):
            raise ValueError('Bounded control residual must be finite[B,3,3]')
        self._load_aware_control_impulse=local_impulse
        self._load_aware_used=torch.zeros(len(action),10,3,device=action.device,dtype=state.object_position_m.dtype)
        self.last_load_aware_residual_audit=None;self.last_load_aware_solution_live=None
        self._load_aware_microsteps=0
        self._load_aware_callback_calls=0
        self.last_control_residual_callback_audit=None
        # No old standalone residual cone and no second gravity/adhesion/drive.
        final,_=super().step(state,action,None)
        used=torch.cat((self._load_aware_used[:,:2],self._load_aware_used[:,2:].sum(1,keepdim=True)),1)
        return final,used

    def _velocity_solve(self,state,dt,attraction):
        baseline=super()._velocity_solve(state,dt,attraction)
        if not hasattr(self,'last_contact_solution_live'):
            raise RuntimeError('Load-aware residual requires real baseline tangent/normal impulse outputs')
        s=self.last_contact_solution_live;c=self.cfg;mass=c.mass_kg
        n=s['actual_normal_impulse_Ns'];t=s['actual_tangent_impulse_world_Ns'];normal=s['normal']
        lever=s['lever_m'];boundary=s['boundary_v'];gap=s['gap'];adh=s['attraction_impulse_world_Ns'].norm(dim=-1)
        relative=state.object_velocity_m_s[:,None]+torch.cross(state.object_angular_velocity_rad_s[:,None].expand_as(lever),lever,dim=-1)-boundary
        physical_active=(gap<=c.contact_skin_m)|(gap+(relative*normal).sum(-1)*dt<=0)|(adh>0)
        mu=gap.new_tensor([c.finger_friction]*2+[c.table_friction]*8)[None].expand_as(gap)
        limits=ResidualLimits(mass,2*c.cube_half_side_m,mass*c.residual_delta_v_cap_m_s*dt/self.load_aware_control_period_s,
            actuator_force_limit_n=c.actuator_force_limit_n,hard_normal_reaction_guard_n=c.hard_normal_reaction_guard_n)
        control=self._load_aware_control_impulse
        callback_used=callable(control)
        if callback_used:
            # The model closes over current belief/action context. This live
            # solution is the model's current physical prediction, never
            # simulator force/contact truth. Return CONTROL-budget SI Ns.
            control=control(s,dt)
            if (not torch.is_tensor(control) or control.shape!=(len(gap),3,3)
                or control.device!=gap.device or control.dtype!=gap.dtype
                or not bool(torch.isfinite(control).all())):
                raise ValueError('Residual callback must return finite control-budget Ns[B,3,3] on the physical state device/dtype')
            self._load_aware_callback_calls+=1
            self.last_control_residual_callback_audit=dict(calls=self._load_aware_callback_calls,
                output_units='control-period impulse Ns',microstep_s=dt,
                control_period_s=self.load_aware_control_period_s,
                runtime_scaling_applied_once=dt/self.load_aware_control_period_s,
                input_source='current model baseline actual Jn/Jt/gaps/adhesion; no simulator contact truth')
        local=torch.zeros(len(gap),3,3,device=gap.device,dtype=gap.dtype) if control is None else control*(dt/self.load_aware_control_period_s)
        projector=make_normal_projector(gap=gap,normal=normal,lever=lever,boundary=boundary,side=limits.cube_side_m,dt=dt)
        velocity,omega,audit=apply_load_aware_residual(baseline_velocity_m_s=baseline.object_velocity_m_s,
            baseline_omega_rad_s=baseline.object_angular_velocity_rad_s,gap_m=gap,normal=normal,lever_m=lever,
            boundary_velocity_m_s=boundary,base_normal_impulse_n_s=n,base_tangent_impulse_n_s=t,
            cohesive_impulse_n_s=adh,model_contact_active=physical_active,local_impulse_n_s=local,mu=mu,
            limits=limits,dt_s=dt,normal_projection=projector,
            baseline_normal_arithmetic_bound_m_s=self.last_pressure_audit['normal_velocity_tolerance_m_s'])
        increment=audit['total_increment_per_mass']*mass
        self._load_aware_used=self._load_aware_used+increment;self._load_aware_microsteps+=1
        normal_margin=((velocity[:,None]+torch.cross(omega[:,None].expand_as(lever),lever,dim=-1)-boundary)*normal).sum(-1)+gap.clamp_min(0)/dt
        eps=torch.finfo(gap.dtype).eps
        margin_bound=eps*192*((velocity[:,None].abs()*normal.abs()).sum(-1)+
            torch.cross(omega[:,None].expand_as(lever),lever,dim=-1).abs().sum(-1)+
            (boundary.abs()*normal.abs()).sum(-1)+gap.clamp_min(0)/dt)
        margin_bound=margin_bound+audit['final_normal_arithmetic_bound_m_s']
        cone_radius=mu*(audit['normal_final_per_mass']+audit['cohesive_per_mass'])
        cone_violation=(audit['tangent_final_per_mass'].norm(dim=-1)-cone_radius).clamp_min(0)
        cone_roundoff=eps*64*torch.maximum(cone_radius,audit['tangent_final_per_mass'].norm(dim=-1))
        motor=s['drive_j'][:,:2]/dt
        motor_ok=(motor<=c.actuator_force_limit_n*(1+eps*32)).all(-1)
        guard_ok=(audit['normal_final_per_mass'][:,:2]*mass/dt<=c.hard_normal_reaction_guard_n*(1+eps*32)).all(-1)
        zero=local.flatten(1).eq(0).all(-1)
        zero_identity=(velocity==baseline.object_velocity_m_s).all(-1)&(omega==baseline.object_angular_velocity_rad_s).all(-1)
        work_extra=audit['positive_extra_work_j'];work_bound=audit['extra_work_upper_bound_j']
        work_ok=work_extra<=work_bound+eps*64*(work_extra.abs()+work_bound.abs())
        finite=torch.isfinite(velocity).all(-1)&torch.isfinite(omega).all(-1)&torch.isfinite(increment).flatten(1).all(-1)
        valid=(audit['baseline_cone_feasible'].all(-1)&audit['normal_projection_valid']&
            (normal_margin>=-margin_bound).all(-1)&(cone_violation<=cone_roundoff).all(-1)&
            motor_ok&guard_ok&work_ok&finite&((~zero)|zero_identity))
        current=dict(valid=valid,baseline_cone_feasible=audit['baseline_cone_feasible'].all(-1),
            baseline_cone_invalid_contacts=(~audit['baseline_cone_feasible']).sum(-1),
            normal_projection_valid=audit['normal_projection_valid'],normal_margin_min_m_s=normal_margin.amin(-1),
            normal_margin_numerical_bound_m_s=margin_bound.amax(-1),
            final_cone_violation_per_mass=cone_violation.amax(-1),motor_force_n=motor.amax(-1),
            normal_reaction_force_n=(audit['normal_final_per_mass'][:,:2]*mass/dt).amax(-1),
            positive_extra_work_j=work_extra,extra_work_upper_bound_j=work_bound,
            increment_sum_per_mass=audit['total_increment_per_mass'].norm(dim=-1).sum(-1),
            increment_budget_per_mass=audit['total_increment_budget_per_mass'],
            active_loaded_contacts=audit['active_loaded'].sum(-1),zero_raw=zero,zero_identity=zero_identity,
            microsteps=torch.ones_like(valid,dtype=torch.int64))
        old=self.last_load_aware_residual_audit
        if old is not None:
            current['valid']=old['valid']&current['valid']
            for key in ('baseline_cone_feasible','normal_projection_valid','zero_identity'):current[key]=old[key]&current[key]
            for key in ('baseline_cone_invalid_contacts','final_cone_violation_per_mass','motor_force_n','normal_reaction_force_n','increment_sum_per_mass','active_loaded_contacts'):
                current[key]=torch.maximum(old[key],current[key])
            current['normal_margin_min_m_s']=torch.minimum(old['normal_margin_min_m_s'],current['normal_margin_min_m_s'])
            for key in ('positive_extra_work_j','extra_work_upper_bound_j','microsteps'):current[key]=old[key]+current[key]
        self.last_load_aware_residual_audit={k:v.detach() for k,v in current.items()}
        self.last_load_aware_solution_live=dict(**audit,increment_impulse_world_Ns=increment,
            normal_QP_audit=projector.last_audit,valid=valid)
        return replace(baseline,object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega)

def install_load_aware_residual(physics):
    if isinstance(physics,LoadAwareResidualMixin):return physics
    candidate=type('LoadAware'+type(physics).__name__,(LoadAwareResidualMixin,type(physics)),{})
    physics.__class__=candidate
    physics.load_aware_control_period_s=float(physics.cfg.dt_s)
    if physics.load_aware_control_period_s<=0:raise ValueError('Positive residual control period required')
    return physics
