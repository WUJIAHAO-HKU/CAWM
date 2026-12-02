"""Bind the actual complete v18 teacher to measured native implementation fixes.

The teacher weights/counters are never changed. Planner feasibility uses the
declared public camera and robot domain; all4kHz independent QA is retained.
Numerical integration is calibrated on this actual teacher before execution.
"""
from pathlib import Path
import ast,hashlib,json,shutil
HERE=Path(__file__).resolve().parent
text=(HERE/'bind_completed_native_v10.py').read_text()
text=text.replace('matched-M0-transfer-v10','matched-M0-transfer-v17').replace('matched-M0-native-v10','matched-M0-native-v17')
exec(compile(text,'<complete-teacher-measured-RGB-and-exact-physics-base>','exec'))

admission=json.loads((HERE/'COMPLETED_NATIVE_IMPLEMENTATION_V17_ADMISSION.json').read_text())
for key,value in admission['source_files'].items():
    assert sha(HERE/key)==value,key
for key,value in admission['implementation_proofs'].items():
    assert sha(value['path'])==value['sha256'],key
assert admission['full_model_parameters']==1098888
assert admission['actual_native_executed_prefix_controls']>=2
assert admission['authoritative_original_contact_reference_frames']>=0
assert admission['captured_contact_equivalence_claimed'] is False
assert admission['formal_Task2_success_claimed'] is False
package=out/'package'
helpers=['full_task_rgb_recording.py','correlated_mppi_candidate.py','feasible_mppi_backtracking.py','visual_observability_robot_domain.py',
    'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py','native_implementation_patch_v13.py','support_consistent_rgb_geometry_v1.py','visual_task_potential_v1.py','static_native_properties_v1.py','visual-task-formal-mppi.py','native_implementation_patch_v14.py','batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py','inference_static_residual_cache_candidate.py','quiesce_native_CPU_training.py']
for name in helpers:shutil.copy2(HERE/name,package/name)

plan=json.loads((out/'plan.json').read_text())
source=Path(plan['native_scene']['path'])/'source/contact_physics_v1/operating_envelope.py'
constants={}
for node in ast.parse(source.read_text()).body:
    if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
        key=node.targets[0].id
        if key in ['APERTURE_FLOOR_M','APERTURE_CEILING_M','DECLARED_DOWN_EXTENT_M','SUPPORT_CLEARANCE_M']:
            constants[key]=ast.literal_eval(node.value)
assert len(constants)==4
limits=dict(aperture_min_m=constants['APERTURE_FLOOR_M'],aperture_max_m=constants['APERTURE_CEILING_M'],
    command_height_above_support_min_m=constants['DECLARED_DOWN_EXTENT_M']+constants['SUPPORT_CLEARANCE_M'],float32_command_guard_m=20e-9)
assert limits==admission['measured_public_robot_command_domain'],'Actual completed-teacher scene domain differs'

from native_implementation_patch_v17 import policy_source,driver_source
policy=package/'diagnostic_policy.py';policy.write_text(policy_source(policy.read_text()))
runner=package/'run_diagnostic_native.py';runner.write_text(driver_source(runner.read_text()))
shutil.copy2(HERE/'success_priority_episode_runner.py',package/'episode_runner.py')
manifest=json.loads((package/'source-manifest.json').read_text())
for name in [*helpers,policy.name,runner.name,'episode_runner.py']:manifest['files'][name]=sha(package/name)
save(package/'source-manifest.json',manifest)
plan.update(declared_robot_command_domain=dict(limits=limits,source=binding(source),
        scope='Known acquisition operating domain; candidate feasibility only, no action postprojection'),
    visual_observability=dict(source=binding(package/'visual_observability_robot_domain.py'),corner_margin_px=8.,
        original_physical_validity_flags_unchanged=True,occlusion_prediction_claimed=False),
    optimizer_proposal=dict(type='stationary full-rank AR1 Gaussian',rho=.8,source=binding(package/'correlated_mppi_candidate.py')),
    optimizer_feasibility_update=dict(source=binding(package/'feasible_mppi_backtracking.py'),each_trial_full_model_re_evaluated=True),
    native_QA_execution=dict(source=binding(package/'buffered_native_geometry_qa_v2.py'),batch_geometry=binding(package/'batched_phase_geometry.py'),
        physics_hz=4000,all400_states_retained=True,live_reference_shadow_checks_required=True,
        contact_positive_frames='original_actual_live_reference_geometry_and_contact_snapshot',
        captured_contact_buffers_are_not_authoritative_on_reference_frames=True),
    native_implementation_admission=admission,numerical_preflight_required=True,
    numerical_preflight_scope='Actual complete teacher, fixed public TRAIN calibration, original fine fallback if coarse candidates do not qualify',
    execution_scope='Actual complete teacher DEVELOPMENT; measured RGB, camera/robot-domain MPPI and buffered full-rate QA; no formal SR authorization')
plan['planner']=binding(package/'visual-task-formal-mppi.py')
plan['native_QA_evaluation_amendment']=admission['success_priority_protocol']
plan['native_QA_termination']='diagnostic_only; actual failed flags retained; fixed complete-task endpoint unchanged'

plan['matched_contact_observer']=dict(operator=binding(package/'contact_consistent_rgb_observer_v5.py'),batched_tracking=binding(package/'batched_temporal_rgb_keypoint_candidate.py'),posterior_H1_physics_microbatch=1,effective_training_batch=4,same_operator_required_in_float_QAT_and_ablations=True,current_measurement_rejection_not_contact_label=True)

plan['support_RGB_geometry']=dict(source=binding(package/'support_consistent_rgb_geometry_v1.py'),original3px_and_visibility_limits_retained=True,contact_truth_or_contact_labels_not_used=True)
plan['visual_task_potential']=dict(source=binding(package/'visual_task_potential_v1.py'),learned_reward_retained=True,scripted_actions=False,same_score_required_in_QAT_and_compared_variants=True)
plan['native_static_properties']=dict(source=binding(package/'static_native_properties_v1.py'),actual_immutable_properties_rechecked_each_control=True,live_state_and_contacts_never_cached=True)
for name in ['package','development_source']:plan[name]=dict(path=str(package),sha256=sha(package/'source-manifest.json'))
plan['diagnostic_execution_receipt']=binding(policy)
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='completed_teacher_implementation_bound_awaiting_numerical_calibration',
    plan_sha256=sha(out/'plan.json'),actual_training_required=dict(grounding=5000,H1=100,H5=100,H10=100),
    full_architecture=True,formal_SR=None))
print(out/'plan.json')
