"""Full learned development package; actual measured receipts gate execution.

This package intentionally does not call the formal-complete checkpoint guard:
an explicitly identified intermediate model may run development after measured
component readiness. It never promotes the model's global qualification flags.
The MPPI sampling/update/scoring/returned-mean check is the frozen formal code.
"""
from pathlib import Path
import hashlib,importlib.util,json,sys,time

FIXED_BUDGET=dict(horizon=5,candidates=16,iterations=1,noise_std=.35,
    temperature=1.,discount=.99,profile='FP32')
DEVELOPMENT_SEEDS=[202610901,202610902]

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def verify_file(binding):
    if not isinstance(binding,dict) or not binding.get('path') or not binding.get('sha256'):
        raise RuntimeError('needs_bindings: immutable file and SHA required')
    p=Path(binding['path']).resolve()
    if sha(p)!=binding['sha256']:raise RuntimeError('File binding changed:'+str(p))
    return p

def verify_source(binding):
    root=Path(binding['path']).resolve()
    if sha(root/'source-manifest.json')!=binding['sha256']:raise RuntimeError('Source manifest changed')
    doc=json.loads((root/'source-manifest.json').read_text())
    for name,digest in doc.get('files',doc).items():
        p=(root/name).resolve()
        if not p.is_relative_to(root) or sha(p)!=digest:raise RuntimeError('Source file changed:'+name)
    return root

def import_file(name,binding):
    p=verify_file(binding)
    if name in sys.modules:raise RuntimeError('Fresh package process required:'+name)
    spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module

def diagnostic_execution_receipt(plan):
    expected_budget=dict(FIXED_BUDGET,profile=plan.get('quantization',{}).get('profile','FP32'))
    if plan.get('budget')!=expected_budget:raise RuntimeError('Common search budget changed')
    contract=json.loads(verify_file(plan['fixed10_campaign_contract']).read_text())
    training=json.loads(verify_file(plan['uniform_training_protocol']).read_text())
    if contract['schema']!='qawm-fixed10-rigid-position-evaluation-v182':raise RuntimeError('Wrong evaluation version')
    if training['schema']!='qawm-uniform-rigid-position600-v182':raise RuntimeError('Wrong training version')
    r=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    variant=plan['variant'];stage=plan['trained_horizon'];actual=r['actual_phase_updates']
    if variant not in contract['variants'] or r['variant_id']!=variant:raise RuntimeError('Wrong actual trained variant')
    if r['training_episodes']!=10 or r['snapshot_sha256']!=contract['snapshot_sha256']:raise RuntimeError('Wrong10-episode dataset')
    if set(actual)!=set(['grounding','H1','H5','H10']) or actual['grounding']!=0:raise RuntimeError('Incorrect new-data counters')
    if any(type(actual['H'+str(h)]) is not int or not 100<=actual['H'+str(h)]<=200 for h in [1,5,10]):raise RuntimeError('Invalid actual repaired continuation counts')
    if stage not in [1,5,10] or actual['H'+str(stage)]<200:raise RuntimeError('Selected repaired stage has not completed')
    for h in [1,5,10]:
        if h<stage and actual['H'+str(h)]!=200:raise RuntimeError('Complete preceding repaired stages first')
    if r['training_protocol_sha256']!=plan['uniform_training_protocol']['sha256']:raise RuntimeError('Unbound training recipe')
    if r['position_solver']!=training['position_solver']:raise RuntimeError('Training physics sources differ')
    final=all(actual['H'+str(h)]==200 for h in [1,5,10])
    if r['checkpoint_sha256']!=plan['checkpoint']['sha256']:raise RuntimeError('Checkpoint receipt mismatch')
    if plan['split']=='final_test':
        if not final or stage!=10 or plan['episode_seeds']!=contract['test_seeds']:raise RuntimeError('Final test requires the frozen200/200/200 model and registered fresh resets')
    elif plan['split']=='development':
        if plan['episode_seeds']!=contract['development_seeds']:raise RuntimeError('Unregistered development resets')
    else:raise RuntimeError('Invalid evaluation split')
    if r['world_optimizer_steps']<sum(actual.values()):raise RuntimeError('Actual optimizer buffer mismatch')
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=r['logical_parameters'],actual_phase_updates=actual,
        actual_model_counters={'world_optimizer_steps':r['world_optimizer_steps']},global_qualification_flags=r['global_qualification_flags'],
        known_development_accuracy=None,completed_training_budget=final,formal_qualification=False,formal_SR=None,
        variant_id=variant,prediction_mode='hybrid',fixed10_small_data_study=True,
        registered_repaired_experiment=True,position_solver=training['position_solver'])

class DiagnosticPolicy:
    def __init__(self,plan,*,device='cuda:0'):
        report=diagnostic_execution_receipt(plan)
        source=verify_source(plan['model_source']);runtime=verify_source(plan['runtime'])
        framework=verify_source(plan['framework'])
        sys.path[:0]=[str(source),str(framework),str(runtime)]
        if any(name in sys.modules for name in ('full_model','joint_data','joint_losses','joint_objective')):
            raise RuntimeError('Use a fresh full-model process')
        import torch
        from full_model import ARCHITECTURE,restore_full_model
        if sha(sys.modules['full_model'].__file__)!=sha(source/'full_model.py'):
            raise RuntimeError('Stale full neural model import')
        payload=torch.load(verify_file(plan['checkpoint']),map_location='cpu',weights_only=True)
        if payload.get('training_protocol',{}).get('variant_id','M0')!=plan['variant']:
            raise RuntimeError('The loaded checkpoint is not the declared trained variant')
        if payload['resume']['phase_updates']!=report['actual_phase_updates']:
            raise RuntimeError('Actual trained phase counters differ from the receipt')
        from variant_inference_factory_v2 import restore as restore_registered_variant
        self.model,self._registered_variant_inventory=restore_registered_variant(payload,
            runtime_path=str(runtime),runtime_sha256=plan['runtime']['sha256'],
            variant_helper_path=str(verify_file(plan['ablation_helper'])),variant_helper_sha256=plan['ablation_helper']['sha256'],
            expected_variant=plan['variant'],device=device,backend=plan.get('inference_backend','cudagraph'),quantization=plan.get('quantization'),
            allow_observer_migration=plan.get('allow_observer_migration') is True)
        if sum(p.numel() for p in self.model.parameters())!=report['logical_parameters']:raise RuntimeError('Full learned model parameter inventory changed')
        from infeasible_prefix_pruning_v1 import install_model as prune_model
        self._prefix_pruning=prune_model(self.model)
        import copy as executor_copy
        if plan.get('contact_recovery_executor'):
            from coupled_friction_completion_candidate import install as install_contact_recovery
            from normal_projection_history_candidate import install as install_arithmetic_history
            self._contact_recovery_counters=install_contact_recovery(self.model)
            self._history_projection_counters=install_arithmetic_history(self.model)
            if 'consistent_residual_certificate_candidate.py' in plan['contact_recovery_source_bindings']:
                from consistent_residual_certificate_candidate import install as install_cone_certificate
                self._cone_certificate_counters=install_cone_certificate(self.model)
            if 'joint_contact_velocity_candidate.py' in plan['contact_recovery_source_bindings']:
                from joint_contact_velocity_candidate import install as install_joint_response
                install_joint_response(self.model)
        profile=json.loads(verify_file(plan['geometry_acceptance_contract']).read_text())
        from reprojection_acceptance_v1 import install as install_geometry_acceptance
        self._geometry_acceptance=install_geometry_acceptance(profile['max_object_reprojection_px'])
        from temporal_rgb_keypoint_candidate import install as temporal_RGB
        self._temporal_RGB_tracker=temporal_RGB(self.model)
        from pixel_likelihood_goal_plane_candidate import install as pixel_goal
        self._pixel_goal_estimator=pixel_goal(self.model)
        from independent_adaptive_inference_v2 import install as adaptive_numerics
        self._adaptive_integration=adaptive_numerics(self.model.physics,plan['numerical_development']['selected_coarse_substep_s'])
        from visual_task_potential_v1 import install as task_potential
        self._task_potential=task_potential(self.model)
        from support_consistent_rgb_geometry_v1 import install as support_RGB
        self._support_RGB_geometry=support_RGB(self.model)
        self._support_RGB_geometry.update(original_visibility_parallax_conditioning_and3px_limits_retained=False,explicit_reprojection_profile=self._geometry_acceptance)
        from oriented_support_observer_v2 import install as oriented_support
        self._oriented_support=oriented_support(self.model,maximum_reprojection_px=profile['max_object_reprojection_px'])
        from contact_consistent_rgb_observer_candidate import install as contact_RGB
        pose_profile=json.loads(verify_file(plan['measurement_pose_tolerance_contract']).read_text())
        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker,negative_gap_tolerance_m=pose_profile['estimated_pose_negative_gap_tolerance_m'])
        self._contact_RGB_observer.update(original_stereo_visibility_and3px_gates_retained=False,explicit_reprojection_profile=self._geometry_acceptance)
        self._reference_physics=executor_copy.deepcopy(self.model.physics)
        graph_source=Path(plan['normal_projection_graph_source']['path'])
        verify_file(plan['normal_projection_graph_source']['manifest'])
        graph_manifest=json.loads((graph_source/'SOURCE_MANIFEST.json').read_text())
        for name,digest in graph_manifest['files'].items():
            if Path(name).name!=name or sha(graph_source/name)!=digest:
                raise RuntimeError('Complete normal projection executor changed:'+name)
        sys.path.append(str(graph_source))
        from normal_projection_graph_candidate import install
        self._normal_graph_handle=install(self.model)
        self._optimization_counters=dict(complete_original_normal_KKT_graph=True,
            partial_core_fusion=False,all_active_bases_retained=True,
            actual_signature_checks=self._normal_graph_handle.receipts)
        from exact_geometry_execution import install as install_geometry
        self._optimization_counters['geometry_execution']=install_geometry(self.model,capture=True)

        self.model.training_abort_on_invalid_chain=False
        for name,value in report['actual_model_counters'].items():
            if int(getattr(self.model,name))!=value:raise RuntimeError('Actual restored counter differs:'+name)
        self.global_flags={k:bool(getattr(self.model,k)) for k in report['global_qualification_flags']}
        if self.global_flags!=report['global_qualification_flags']:raise RuntimeError('Restored global flags differ from measured package')
        mppi=import_file('measured_development_full_mppi',plan['planner'])
        # Only scope/readiness validation differs; inherited plan() is unchanged.
        class MeasuredDevelopmentMPPI(mppi.FormalMPPI):
            def _check_ready(inner,belief):
                if inner.model.training or len(belief.hidden)!=1:raise RuntimeError('One eval-mode native robot required')
                if int(inner.model.world_optimizer_steps)<=0:raise RuntimeError('No actual world updates')
                if inner.qualification.get('scope')!='development_diagnostic_execution' or inner.qualification.get('decision')!='allow_attempt':
                    raise RuntimeError('Explicit measured development readiness required')
                if not bool(belief.geometry_valid.all()):raise RuntimeError('Actual model geometry_valid is false')
                gate=inner.model.cfg.geometry_confidence_gate
                confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
                if not bool(torch.isfinite(confidence).all() and (confidence>=gate).all()):
                    raise RuntimeError('Current learned visual geometry invalid')
                if not bool(belief.velocity_valid.all()):
                    raise RuntimeError('Actual visual measurement-time velocity is unavailable')
        self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**plan['budget']),mode=plan.get('prediction_mode','hybrid'),qualification=report,profile_setter=getattr(self.model,'_qat_shared_profile_setter',None))
        from correlated_mppi_candidate import install as install_correlated_proposal
        self._correlated_proposal=install_correlated_proposal(self.planner,rho=.8)
        from return_scale_mppi import install as install_return_scaling
        self._return_scale_records=install_return_scaling(self.planner)
        from warm_reference_mppi_v1 import install as warm_reference
        self._warm_reference=warm_reference(self.planner,alpha=.05)
        from feasible_mppi_backtracking import install as feasible_update
        self._feasible_update=feasible_update(self.planner)
        from visual_observability_mppi import install as visual_observability
        self._observability=visual_observability(self,margin_px=8.,robot_domain=plan['declared_robot_command_domain']['limits'])
        from feasibility_restart_mppi import install as restart_search
        self._search_restart=restart_search(self.planner,maximum_restarts=1,diagnostics=lambda:dict(constraints=self._observability.records[-1:]))
        from infeasible_prefix_pruning_v1 import install_scores as prune_scores
        prune_scores(self.planner)
        from first_plan_executor_agreement_memory_safe import install as install_first_check
        from inference_static_residual_cache_candidate import install as reuse_static_residual
        self._static_residual_cache=reuse_static_residual(self.model,reference_physics=self._reference_physics) if hasattr(self.model,'residual_head') else dict(active=False,reason='A3_has_no_residual_module')
        from grasp_dynamics_repair_v22 import install as repair_grasp_dynamics
        self._grasp_dynamics_repair=repair_grasp_dynamics(self.model,self._reference_physics,native_condition_path=Path(plan['runtime']['path'])/'full-condition.json')
        from position_inference_binding_v182 import install_pair
        self._rigid_position=install_pair(self.model,self._reference_physics,payload,plan,verify_file)
        from instance_position_early_exit_v186 import install as accelerate_position_QP
        self._position_QP_acceleration=accelerate_position_QP(self.model,self._reference_physics,verify_file(plan['position_QP_acceleration']),plan['position_QP_acceleration']['sha256'])
        self.model.integrated_physics_provenance['position_QP_early_KKT']=self._position_QP_acceleration

        from planner_transient_io_v146 import install as planning_IO_resilience
        io_spec=json.loads(verify_file(plan['planning_io_contract']).read_text())
        self._planning_IO_resilience=planning_IO_resilience(self.planner,maximum_retries=io_spec['maximum_retries'])
        install_first_check(self,self._reference_physics,plan['executor_agreement_receipt'])
        from Mini.contact_physics_v1.native_model.contracts import PublicObservation
        self.PublicObservation=PublicObservation;self.torch=torch;self.device=device;self.plan=plan
        self.belief=None;self.generator=torch.Generator(device=device);self.records=[]
        self.sync=lambda:torch.cuda.synchronize(device) if str(device).startswith('cuda') else None
        self.parameter_inventory=dict(logical_parameters=sum(p.numel() for p in self.model.parameters()),
            resident_PyTorch_parameters=sum(p.numel() for p in self.model.parameters()),
            resident_parameter_bytes=sum(p.numel()*p.element_size() for p in self.model.parameters()),
            resident_buffer_bytes=sum(p.numel()*p.element_size() for p in self.model.buffers()),
            per_module={k:sum(p.numel() for p in v.parameters()) for k,v in self.model.named_children()},
            precision=plan['budget']['profile'],batch=1)
        self.checkpoint_lineage=dict(architecture_in_checkpoint=payload.get('architecture'),loaded_architecture=ARCHITECTURE,
            actual_registered_variant=self._registered_variant_inventory,
            explicit_observer_migration=self.model.observer_migration_report,
            actual_phase_counts=payload.get('resume',{}).get('phase_updates'),
            completed_training_budget=report['completed_training_budget'],formal_complete_claimed=False,diagnostic_execution_receipt_sha256=plan['diagnostic_execution_receipt']['sha256'],
            formal_precision_target_met=False,known_development_accuracy=report['known_development_accuracy'])

    def reset(self,seed):
        if int(seed) not in self.plan['episode_seeds']:raise RuntimeError('Unregistered fixed10 independent reset')
        self.belief=None;self.planner.reset();self.records=[];self.generator.manual_seed(int(seed))

    def act(self,observation):
        values=observation if isinstance(observation,dict) else observation.__dict__
        if set(values)!=set(self.PublicObservation.__dataclass_fields__):raise RuntimeError('Strict public observation whitelist')
        o=self.PublicObservation.from_dict({k:v.to(self.device) for k,v in values.items()},self.model.cfg.image_size)
        self._observability.update(o)
        first=self.belief is None;self.sync();start=time.perf_counter();encoded=None;error=None
        try:
            with self.torch.no_grad():
                self.belief=self.model.observe(o,self.belief,initial_velocity_is_known_zero=bool(first and self.plan.get('declared_stationary_reset_prior') is True))
                self.sync();encoded=time.perf_counter();action,record=self.planner.plan(self.belief,generator=self.generator)
        except Exception as caught:error=caught
        self.sync();finish=time.perf_counter()
        timing=dict(policy_ms=1000*(finish-start),observe_ms=1000*((encoded or finish)-start),
            planning_ms=None if encoded is None else 1000*(finish-encoded),first_in_episode=first,batch=1,
            scope='CUDA-synchronized permitted GPU-ready input to GPU-ready learned-MPPI action; excludes bridge/sim/storage/H2D',
            budget=dict(self.planner.budget.__dict__),device=self.device,deadline_ms=100,deadline_missed=1000*(finish-start)>100,
            call_succeeded=error is None,development_only=True,first_only_declared_stationary_reset_prior=bool(first and self.plan.get('declared_stationary_reset_prior')),
            later_missing_velocity_zero_filled=False,executor_agreement_preflight_included=bool(self._executor_agreement_ran))
        self.records.append(timing)
        after={k:bool(getattr(self.model,k)) for k in self.global_flags}
        if after!=self.global_flags:raise RuntimeError('Planning modified global qualification flags')
        if error is not None:error.policy_timing=timing;raise error
        record['predicted_return_scaling']=self._return_scale_records[-1:]
        self._optimization_counters['normal_projection_graph_calls']=self._normal_graph_handle.calls
        record['visual_observability']=__import__('copy').deepcopy(self._observability.records)
        record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)
        record['warm_gaussian_reference']=dict(self._warm_reference)
        record['exact_invalid_prefix_pruning']=dict(self._prefix_pruning)
        record['temporal_RGB_measurement']=__import__('copy').deepcopy(self._temporal_RGB_tracker.records[-1:])
        record['visual_task_potential']=__import__('copy').deepcopy(self._task_potential)
        record['support_RGB_geometry']=__import__('copy').deepcopy(self._support_RGB_geometry['records'][-1:])
        record['geometry_acceptance']=dict(self._geometry_acceptance)
        record['contact_consistent_RGB_observer']=__import__('copy').deepcopy(self._contact_RGB_observer['records'][-1:])
        record['oriented_support_observation']=__import__('copy').deepcopy(self._oriented_support['records'][-1:])
        record['grasp_dynamics_repair']=self._grasp_dynamics_repair
        record['rigid_position_v182']=self._rigid_position
        record['static_residual_context_cache']=dict(self._static_residual_cache)
        record['physics_optimization']=dict(self._optimization_counters)
        record['authorization_scope']=record.pop('qualification_scope')
        return action,dict(timing=timing,planner=record)


class DiagnosticPolicy(DiagnosticPolicy):
    # Preserve the original complete physical executor and learned model.
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        spec=json.loads(verify_file(plan['declared_tool_static_constraint']).read_text())
        native=json.loads((Path(plan['runtime']['path'])/'full-condition.json').read_text())
        if native['settings']['declared_config']['contact_offset_m']!=spec['contact_offset_m']:
            raise RuntimeError('Static collision envelope differs from native declared contact offsets')
        from declared_tool_static_clearance_v65 import install as static_constraint
        self._static_tool_constraint=static_constraint(self,
            finger_bounds_m=spec['finger_joint_bounds_m'],contact_offset_m=spec['contact_offset_m'],
            tracking_guard_m=spec['tracking_guard_m'],roundoff_m=spec['roundoff_m'])


class DiagnosticPolicy(DiagnosticPolicy):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        spec=json.loads(verify_file(plan['inference_executor_contract']).read_text())
        if str(device).startswith('cuda') and spec['fused_original_tiny_QP_enabled']:
            from qualified_fused_executor_v114 import install
            self._qualified_fused_execution=install(self,spec['native_numerical_proof'],verify_file)


class DiagnosticPolicy(DiagnosticPolicy):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        from transport_retention_cost_v137 import RetentionCost,install
        spec=json.loads(verify_file(plan['transport_retention_contract']).read_text())
        expected=dict(weight=10.,height_scale_m=5e-6,transport_xy_scale_m=25e-6,near_contact_scale_m=5e-6,minimum_lift_m=5e-6)
        if spec['settings']!=expected:raise RuntimeError('Frozen common transport cost differs')
        self._transport_retention=install(self,RetentionCost(**expected))

    def act(self,observation):
        action,record=super().act(observation)
        record['planner']['transport_retention_cost']=dict(self._transport_retention)
        return action,record


class DiagnosticPolicy(DiagnosticPolicy):
    def __init__(self,plan,*,device='cuda:0'):
        super().__init__(plan,device=device)
        from transport_horizon_allocator_v140 import HorizonSettings,install
        spec=json.loads(verify_file(plan['horizon_allocator_contract']).read_text())
        self._horizon_allocator=install(self,HorizonSettings(**spec['settings']))

    def act(self,observation):
        action,record=super().act(observation)
        timing=record['timing']
        timing['nominal_budget']=dict(timing['budget'])
        timing['budget']=dict(record['planner']['budget'])
        timing['budget_allocation']=dict(record['planner']['budget_allocation'])
        return action,record
