"""Drop-in contact predictor; network weights and native MPPI stay unchanged.

Compiled math is an inference backend. Frozen-v2 training is preserved. A
checkpoint restore must explicitly reinstall this versioned physics adapter.
"""
from dataclasses import replace,fields
import hashlib
from pathlib import Path
import torch
from cad_contact_physics import CADNeedleCubePhysics as FrozenCAD
from contact_math_kernel import make_contact_kernel
from Mini.contact_physics_v1.native_model.physics import quaternion_matrix
from tiny_qp_tensors import constant
from coupled_repair import audit_feasible,make_repair_kernel

class GeometryCaptureReference(FrozenCAD):
    def _vertices(self,state):
        signs=constant(((-1,-1,-1),(-1,-1,1),(-1,1,-1),(-1,1,1),
                        (1,-1,-1),(1,-1,1),(1,1,-1),(1,1,1)),state.object_position_m)
        lever=torch.einsum('bij,nj->bni',quaternion_matrix(state.object_quaternion_wxyz),signs*self.cfg.cube_half_side_m)
        return lever+state.object_position_m[:,None],lever



class AcceleratedCAD(FrozenCAD):
    def __init__(self,cfg,cad_path,backend='inductor',compile_geometry=False,strict=True):
        super().__init__(cfg,cad_path)
        if backend not in ('inductor','tensor','cudagraph'):raise ValueError('Unknown physics backend')
        self.backend=backend;self._core=None;self._core_signature=None
        self.strict=strict;self._repair_core=None;self._repair_signature=None
        self._valid_during_step=None
        self.compile_geometry=compile_geometry;self._geometry_core=None
        self._geometry_reference=GeometryCaptureReference(cfg,cad_path)
        self._contact_cache=None;self._vertex_cache=None
        self.integration_policy=dict(near_substep_s=.0005,far_substep_s=.01,
            contact_solver_iterations=self.cfg.contact_solver_iterations,
            normal_projection_iterations=self.cfg.contact_normal_projection_iterations,
            scope='same conservative500us/far10ms selector; implicit normal spring; prepared small-QP40iteration kernel')

    @staticmethod
    def _matches(entry,tensors,half):
        if entry is None or entry[0]!=half:return False
        try:return all(a is b and version==b._version for (a,version),b in zip(entry[1],tensors))
        except RuntimeError:return False # inference tensors have no version counter

    @staticmethod
    def _cache_value(tensors,half,result):
        try:return half,tuple((v,v._version) for v in tensors),result
        except RuntimeError:return None

    def _vertices(self,state):
        if torch.is_grad_enabled():return super()._vertices(state)
        args=(state.object_position_m,state.object_quaternion_wxyz)
        if self._matches(self._vertex_cache,args,self.cfg.cube_half_side_m):return self._vertex_cache[2]
        result=super()._vertices(state)
        self._vertex_cache=self._cache_value(args,self.cfg.cube_half_side_m,result)
        return result

    def _finger_contact(self,state):
        if torch.is_grad_enabled():return super()._finger_contact(state)
        args=(state.object_position_m,state.object_quaternion_wxyz,state.finger_tip_m,state.finger_rotation_m)
        if self._matches(self._contact_cache,args,self.cfg.cube_half_side_m):return self._contact_cache[2]
        if self.compile_geometry:
            if self._geometry_core is None:
                reference=self._geometry_reference;template=state
                def geometry(position,quaternion,tips,rotations):
                    return reference._finger_contact(replace(template,object_position_m=position,
                        object_quaternion_wxyz=quaternion,finger_tip_m=tips,finger_rotation_m=rotations))
                geometry(*args) # populate only immutable CAD constants
                if self.backend=='cudagraph':
                    from cuda_graph_kernel import CapturedContactKernel
                    self._geometry_core=CapturedContactKernel(geometry)
                else:self._geometry_core=torch.compile(geometry,fullgraph=True,dynamic=False,mode='reduce-overhead')
            result=tuple(v.clone() for v in self._geometry_core(*args))
        else:result=super()._finger_contact(state)
        self._contact_cache=self._cache_value(args,self.cfg.cube_half_side_m,result)
        return result

    def _mathematical_core(self):
        c=self.cfg
        signature=(c.cube_half_side_m,c.cube_density_kg_m3,c.contact_skin_m,c.finger_friction,c.table_friction,
            c.finger_max_force_n,c.finger_closure_stiffness_n_m,c.finger_command_tip_offset_m,
            c.contact_solver_iterations,c.contact_normal_projection_iterations,
            c.actuator_force_limit_n,c.hard_normal_reaction_guard_n)
        if self._core is None or self._core_signature!=signature:
            raw=make_contact_kernel(c)
            if self.backend=='inductor':self._core=torch.compile(raw,fullgraph=True,dynamic=False,mode='reduce-overhead')
            elif self.backend=='cudagraph':
                from cuda_graph_kernel import CapturedContactKernel
                self._core=CapturedContactKernel(raw)
            else:self._core=raw
            self._core_signature=signature
        return self._core

    def _repair_mathematical_core(self):
        signature=self._core_signature
        if self._repair_core is None or self._repair_signature!=signature:
            raw=make_repair_kernel(self.cfg)
            if self.backend=='tensor':self._repair_core=raw
            else:
                from cuda_graph_kernel import CapturedContactKernel
                self._repair_core=CapturedContactKernel(raw)
            self._repair_signature=signature
        return self._repair_core

    def _velocity_solve(self,state,dt,attraction):
        if torch.is_grad_enabled() and self.backend in ('inductor','cudagraph'):
            raise RuntimeError('Compiled contact backend is inference-only; use frozen-v2 for training')
        gap,normal,lever,boundary=self._contacts(state)
        args=(gap,normal,lever,boundary,state.object_velocity_m_s,state.object_angular_velocity_rad_s,
              state.finger_tip_m,state.commanded_aperture_m,attraction,dt)
        # CUDA-graph output workspaces can be overwritten by the next call.
        # Preserve each physical state/trajectory tensor before another step.
        out=tuple(value.clone() for value in self._mathematical_core()(*args))
        velocity,omega,normal_j,drive_j,qualifies,total_n,pair_t,compatible,valid=out[:9]
        tangent_j=out[9]
        motor_solution_valid=out[10]
        completion_used=torch.zeros_like(valid);completion_audit=None
        base_valid=valid
        c=self.cfg;side=2*c.cube_half_side_m
        baseline_feasible,metrics,normal_tol,cone_tol,flags=audit_feasible(c,gap,normal,lever/side,boundary,
            velocity,omega*side,normal_j/c.mass_kg,drive_j/c.mass_kg,tangent_j/c.mass_kg,(attraction/c.mass_kg).norm(dim=-1),dt)
        repair_iterations=torch.zeros_like(valid,dtype=torch.long)
        # Explicit host branch outside either captured mathematical kernel.
        # Already-feasible base output tensors are never rewritten.
        repair_called=bool((~baseline_feasible).any())
        if repair_called:
            repaired=tuple(value.clone() for value in self._repair_mathematical_core()(
                gap,normal,lever,boundary,state.object_velocity_m_s,state.object_angular_velocity_rad_s,
                velocity,omega,normal_j,drive_j,tangent_j,qualifies,attraction,dt))
            repaired_v,repaired_w,repaired_n,repaired_t,repair_valid,metrics,normal_tol,cone_tol,flags,repair_iterations=repaired
            completion_needed=(~baseline_feasible)&(~repair_valid)
            if bool(completion_needed.any()):
                from coupled_normal_completion import complete_total_normal
                ids=completion_needed.nonzero(as_tuple=False).flatten()
                completed=complete_total_normal(c,gap[ids],normal[ids],lever[ids],boundary[ids],
                    repaired_v[ids],repaired_w[ids],repaired_n[ids],drive_j[ids],repaired_t[ids],attraction[ids],dt,
                    initial_velocity=state.object_velocity_m_s[ids],initial_omega=state.object_angular_velocity_rad_s[ids])
                cv,cw,cn,ct,ok,cm,nt,cl,cf,completion_audit=completed
                take=ok&motor_solution_valid[ids]
                def corrected(original,value):
                    target=original[ids]
                    mask=take.reshape(-1,*([1]*(target.ndim-1)))
                    return original.index_copy(0,ids,torch.where(mask,value,target))
                repaired_v=corrected(repaired_v,cv);repaired_w=corrected(repaired_w,cw)
                repaired_n=corrected(repaired_n,cn);repaired_t=corrected(repaired_t,ct)
                metrics=corrected(metrics,cm);normal_tol=corrected(normal_tol,nt);cone_tol=corrected(cone_tol,cl);flags=corrected(flags,cf)
                completion_used=completion_used.index_copy(0,ids,take)
                repair_valid=repair_valid|completion_used
            velocity=torch.where(baseline_feasible[:,None],velocity,repaired_v)
            omega=torch.where(baseline_feasible[:,None],omega,repaired_w)
            normal_j=torch.where(baseline_feasible[:,None],normal_j,repaired_n)
            tangent_j=torch.where(baseline_feasible[:,None,None],tangent_j,repaired_t)
            valid=(base_valid&repair_valid)|(completion_used&motor_solution_valid)
        else:valid=base_valid&baseline_feasible
        from canonical_contact_loads import canonicalize_unloaded_tangents
        velocity,omega,tangent_j,canonical_audit=canonicalize_unloaded_tangents(
            c,normal,lever,normal_j,drive_j,tangent_j,attraction,velocity,omega)
        post_feasible,metrics,normal_tol,cone_tol,flags=audit_feasible(c,gap,normal,lever/side,boundary,
            velocity,omega*side,normal_j/c.mass_kg,drive_j/c.mass_kg,tangent_j/c.mass_kg,(attraction/c.mass_kg).norm(dim=-1),dt)
        valid=valid&post_feasible
        self.last_zero_load_canonicalization=canonical_audit
        self.last_normal_completion_audit=completion_audit
        self.last_pressure_audit=dict(baseline_feasible=baseline_feasible,feasible=valid,
            metrics=metrics,normal_velocity_tolerance_m_s=normal_tol,cone_tolerance_over_mass_m_s=cone_tol,
            constraint_flags=flags,repair_called=repair_called,repair_iterations=repair_iterations,extra_coupled_budget=64,
            legacy_subsolve_valid=base_valid,motor_solution_valid=motor_solution_valid,total_normal_completion_used=completion_used)
        self.last_contact_solution_live=dict(
            normal_j=normal_j,drive_j=drive_j,tangent_j=tangent_j,
            actual_normal_impulse_Ns=normal_j+drive_j,
            actual_tangent_impulse_world_Ns=tangent_j,
            gap=gap,normal=normal,lever_m=lever,boundary_v=boundary,
            attraction_impulse_world_Ns=attraction,
            friction_normal_capacity_Ns=(normal_j+drive_j+attraction.norm(dim=-1)).clamp_min(0),
            dt_s=dt,mass_kg=self.cfg.mass_kg,baseline_feasible=baseline_feasible,final_feasible=valid,final_metrics=metrics,
            final_object_velocity_m_s=velocity,final_object_angular_velocity_rad_s=omega,
            pressure_convention="total_floor_minL2_equal_point_compliance_v3",
            scope="live current solve tensors; not force truth or hard-force qualification")
        if self._valid_during_step is None:self._valid_during_step=torch.ones_like(valid)
        self._valid_during_step=self._valid_during_step&valid
        self._guard_hit_during_step=self._guard_hit_during_step|((normal_j[:,:2]+drive_j[:,:2])>=self.cfg.hard_normal_reaction_guard_n*dt*(1-1e-6)).any(-1).detach()
        self.last_corrective_normal_impulse_n_s=normal_j.detach()
        self.last_servo_drive_impulse_n_s=drive_j.detach()
        self.last_sticking_candidate_accepted=qualifies.detach()
        self.last_contact_audit=dict(gap=gap[:,:2].detach(),normal=normal[:,:2].detach(),
            touching=(gap[:,:2].abs()<=self.cfg.contact_skin_m).all(-1).detach(),preload=(drive_j[:,:2]/self.cfg.mass_kg).detach(),
            total_n=total_n.detach(),pair_t=pair_t.detach(),compatible=compatible.detach(),
            qualifies=qualifies.detach(),valid=valid.detach(),cap=self.cfg.finger_max_force_n*dt/self.cfg.mass_kg,
            mu=self.cfg.finger_friction)
        safe=self._valid_during_step&torch.isfinite(velocity).all(-1)&torch.isfinite(omega).all(-1)
        self._valid_during_step=self._valid_during_step&safe
        self.last_contact_solution_live['usable_for_residual']=safe
        self.last_contact_solution_live['legacy_subsolve_valid']=base_valid
        self.last_contact_solution_live['motor_solution_valid']=motor_solution_valid
        velocity=torch.where(safe[:,None],velocity,state.object_velocity_m_s)
        omega=torch.where(safe[:,None],omega,state.object_angular_velocity_rad_s)
        self.last_contact_solution_live['returned_baseline_velocity_m_s']=velocity
        self.last_contact_solution_live['returned_baseline_angular_velocity_rad_s']=omega
        return replace(state,object_velocity_m_s=velocity,object_angular_velocity_rad_s=omega)

    def step(self,state,action,local_impulse=None):
        self._valid_during_step=torch.ones(len(action),device=action.device,dtype=torch.bool)
        self._guard_hit_during_step=torch.zeros(len(action),device=action.device,dtype=torch.bool)
        result=super().step(state,action,local_impulse)
        self.last_physics_feasible=self._valid_during_step.clone()
        self.last_pressure_feasible=self.last_physics_feasible
        self.last_pressure_audit['feasible_across_control_microsteps']=self.last_physics_feasible
        if bool(self.last_physics_feasible.all()):return result
        if self.strict:raise RuntimeError('Contact final feasibility failed; per-batch last_physics_feasible is retained')
        predicted,used=result
        replacements={}
        for field in fields(predicted):
            value=getattr(predicted,field.name);previous=getattr(state,field.name)
            if torch.is_tensor(value) and torch.is_tensor(previous) and value.shape==previous.shape and value.ndim and value.shape[0]==len(action):
                mask=self.last_physics_feasible.reshape(-1,*([1]*(value.ndim-1)))
                replacements[field.name]=torch.where(mask,value,previous)
        predicted=replace(predicted,**replacements)
        used=torch.where(self.last_physics_feasible[:,None,None],used,torch.zeros_like(used))
        return predicted,used


def prepare_fast_model(model,*,backend='inductor',cad_path=None,compile_geometry=False,strict=True):
    if isinstance(model.physics,AcceleratedCAD) and model.physics.backend==backend and model.physics.compile_geometry==compile_geometry and model.physics.strict==strict:return model
    if cad_path is None:
        from cad_needle_physics import __file__ as base_file
        cad_path=Path(base_file).parent/'declared-robot-colliders.json'
    model.physics=AcceleratedCAD(model.cfg,cad_path,backend,compile_geometry,strict=strict)
    model.transition_geometry_semantics='declared_cad_24slab_sat_implicit_spring_total_floor_minL2_v3'
    return model
