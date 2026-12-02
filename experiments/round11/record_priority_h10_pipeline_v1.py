"""Record actual committed counters and live resource/data/teacher handoffs."""
import concurrent.futures
import datetime
import json
from pathlib import Path
import shlex
import sys
import time

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'

A100_CODE=r'''from pathlib import Path
import hashlib,json,torch
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
read=lambda p:json.loads(p.read_text()) if p.exists() else None
value={'training':{}}
for role in ['M0','A2']:
 run=T/'runs'/role/'seed0'
 root=next((run/phase for phase in ['H10','H5','H1'] if (run/phase/'checkpoint.pt').exists()))
 p=root/'checkpoint.pt';x=torch.load(p,map_location='cpu',weights_only=True)
 value['training'][role]=dict(actual_committed_updates=x['resume']['phase_updates'],checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
  checkpoint=str(p),pending_effective_batch=x['resume']['pending'],worker_status=read(root/'status.json'),
  backend=x.get('training_backend_provenance'),neural_parameters=x['training_protocol']['logical_parameters'])
value['H10_phase']=read(T/'phase-H10/STATUS.json')
value['H10_READY_exists']=(T/'phase-H10/READY.json').exists()
value['H10_READY']=read(T/'phase-H10/READY.json')
value['H10_resource_cutoff']=read(T/'phase-H10/DATA_CUTOFF_20261102.json')
value['QAT_owner']=read(T/'operations/QAT-owner-status.json')
value['verified_mainline_processes']=[]
for proc in Path('/proc').iterdir():
 if not proc.name.isdigit():continue
 try:args=[v.decode() for v in (proc/'cmdline').read_bytes().split(b'\0') if v]
 except (FileNotFoundError,PermissionError,ProcessLookupError):continue
 if not any(str(T) in arg or 'remaining-ablations-shared-pretraining-v1' in arg for arg in args):continue
 if not any(arg.endswith('/train_full_joint.py') or (arg.endswith('.py') and '/qat_owner_v' in arg) or arg.endswith('/remaining_ablation_owner.py') for arg in args):continue
 value['verified_mainline_processes'].append(dict(pid=int(proc.name),command=args))
value['QAT_fit_status']=read(T/'QAT/seed0/fit/status.json')
value['formal_QAT_updates_by_recipe']=(value['QAT_fit_status'] or {}).get('actual_qat_optimizer_updates',dict(ordinary=0,contact=0))
value['QAT_deployment']=read(T/'operations/QAT-owner-v12-deployment.json') or read(T/'operations/QAT-owner-v11-deployment.json') or read(T/'operations/QAT-owner-v10-deployment.json') or read(T/'operations/QAT-owner-v9-deployment.json') or read(T/'operations/QAT-owner-v7-deployment.json') or read(T/'operations/QAT-owner-v6-deployment.json')
value['additional_seed_joint_queues']={str(gpu):read(B/'round11/additional-seeds-joint-handoff-v1'/('GPU'+str(gpu)+'-STATUS.json')) for gpu in [0,1]}
value['actual_QAT_teacher_entry_binding_proof']=read(T/'QAT/source-v8-float-entry-binding/ACTUAL_ENTRY_BINDING_PROOF.json')
value['Task2_success_priority_QA_amendment']=read(T/'operations/TASK2_SUCCESS_PRIORITY_QA_AMENDMENT.json')
value['stable_RGB_likelihood_admission']=read(B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/ADMISSION.json')
adjoint=next(B/'round11'/name for name in ['selected-normal-adjoint-full-B4-v2','selected-normal-adjoint-full-B4-v1'] if (B/'round11'/name/'OWNER.json').exists())
value['selected_normal_adjoint_full_B4_owner']=read(adjoint/'OWNER.json')
value['selected_normal_adjoint_full_B4_admission']=read(adjoint/'FULL_B4_ADMISSION.json')
value['selected_normal_adjoint_reference_status']=read(adjoint/'reference/status.json')
value['selected_normal_adjoint_candidate_status']=read(adjoint/'candidate/status.json')
value['selected_normal_adjoint_performance_decision']=read(adjoint/'PERFORMANCE_DECISION.json')
value['selected_normal_adjoint_backend19_admission']=read(B/'round11/canonical-runtime-v19-selected-normal-adjoint/ADMISSION.json')
activation=next((B/'round11'/name/'ACTIVATION.json' for name in ['selected-adjoint-adoption-v19-r2','selected-adjoint-adoption-v19'] if (B/'round11'/name/'ACTIVATION.json').exists()),None)
value['selected_normal_adjoint_backend19_activation']=None if activation is None else read(activation)
value['full_MPPI_agreement']=read(B/'round11/exact-native-and-stable-loss-v1/full-MPPI/FULL_MPPI_AGREEMENT.json')
value['cohort_transfer']={name:read(B/'round11'/name/'STAGING_STATUS.json') for name in ['release-rgb-data-v1','contact-motion-rgb-data-v1']}
value['incoming_H10_readiness']=read(B/'round11/incoming-H10-readiness-v1/status.json')
value['normal_rank_cache_CPU_check']=read(B/'round11/normal-rank-cache-v1/source/CPU_PROOF.json')
remaining=B/'round11/remaining-ablations-shared-pretraining-v1'
value['remaining_ablation_initialization']=read(remaining/'READY.json')
value['remaining_ablation_queue']=read(remaining/'QUEUE_STATUS.json')
value['remaining_ablation_own_training']={}
quota=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');period=quota.with_name('cpu.cfs_period_us')
value['actual_container_CPU_quota_cores']=int(quota.read_text())/int(period.read_text()) if quota.exists() and period.exists() and int(quota.read_text())>0 else None
value['additional_seed_CPU_quota_owner']=read(B/'round11/additional-seeds-CPU-grounding-v3-quota-aware/STATUS.json')
value['additional_seed_preserved_checkpoint_counts']=read(B/'round11/additional-seeds-CPU-grounding-v2/PRESERVED_CHECKPOINT_COUNTS.json')
value['additional_seed_CPU_deferral']=read(B/'round11/additional-seeds-CPU-grounding-v2/RESOURCE_DEFERRAL_CPU_QUOTA.json')
for role in ['A1','A3']:
 run=T/'runs'/role/'seed0'
 checkpoint=next((run/phase/'checkpoint.pt' for phase in ['H10','H5','H1'] if (run/phase/'checkpoint.pt').exists()),None)
 entry=dict(shared_grounding_updates_inherited=5000,own_grounding_optimizer_updates=0,
  own_joint_optimizer_updates=dict(H1=0,H5=0,H10=0),owner=read(T/'operations'/(role+'-owner-status.json')))
 if checkpoint is not None:
  payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
  entry.update(checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
   own_joint_optimizer_updates={k:payload['resume']['phase_updates'][k] for k in ['H1','H5','H10']})
 value['remaining_ablation_own_training'][role]=entry
print(json.dumps(value))
'''

NATIVE_CODE=r'''from pathlib import Path
import json
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
read=lambda p:json.loads(p.read_text()) if p.exists() else None
value=dict(resource_priority=read(R/'operations/USER_PRIORITY_PREEMPTION_20261101.json'),
 io_recovery=read(R/'operations/cohort-io-resume-v3/DEPLOY_RECEIPT.json'),
 current_cohort_owner=read(Path('/tmp/qawm-contact-cohort-resume-v3.json')),
 recovered_public_prefix=read(R/'contact-motion-excitation-train-v1/io-recovered-public-v2/2026112001/STATUS.json'))
value['attempts']={name:[read(p) for p in sorted((R/name).glob('attempts/*/STATUS.json'))]
 for name in ['contact-motion-excitation-train-v1','contact-wide-aperture-train-v1']}
value['rank_reuse_GPU_check_queue']=read(Path('/tmp/qawm-normal-rank-cache-queue-v1.json'))
value['combined_core_speed_check']=read(R/'combined-native-core-rank-v2/result/status.json')
value['combined_core_full_MPPI_agreement']=read(R/'combined-native-core-rank-v2/result/FULL_MPPI_AGREEMENT.json')
value['combined_speed_priority']=read(Path('/tmp/qawm-combined-speed-priority-v2.json'))
value['optional_collection_deferral']=read(R/'operations/OPTIONAL_COLLECTION_DEFERRED_20261102.json')
value['predictor_substep_queue']=read(R/'predictor-substep-sweep-v2/queue-status.json')
value['predictor_substep_sweep']=read(R/'predictor-substep-sweep-v2/status.json')
value['no_FMA_queue']=read(R/'combined-native-core-no-fma-v4/queue-status.json')
value['no_FMA_result']=read(R/'combined-native-core-no-fma-v4/result/status.json')
value['no_FMA_resource_deferral']=read(R/'combined-native-core-no-fma-v4/RESOURCE_DEFERRAL.json')
value['adaptive_predictor_queue']=read(R/'adaptive-predictor-sweep-v1/queue-status.json')
value['adaptive_predictor_result']=read(R/'adaptive-predictor-sweep-v1/status.json')
value['intermediate_H5_native_owner']=read(R/'intermediate-M0-H5-native-v20-adaptive/OWNER.json')
value['intermediate_H5_native_status']=read(R/'intermediate-M0-H5-native-v20-adaptive/seed202610901/status.json')
value['intermediate_H5_executor_agreement']=read(R/'intermediate-M0-H5-native-v20-adaptive/FIRST_EXECUTOR_AGREEMENT.json')
value['pixel_goal_geometry_tests']=read(R/'pixel-goal-plane-candidate-v1/GEOMETRY_TESTS.json')
value['pixel_goal_visual_replay']=read(R/'pixel-goal-plane-candidate-v1/RESULT.json')
value['pixel_goal_native_owner']=read(R/'intermediate-M0-H5-native-v21-pixel-goal/OWNER.json')
value['pixel_goal_native_status']=read(R/'intermediate-M0-H5-native-v21-pixel-goal/seed202610901/status.json')
value['pixel_goal_executor_agreement']=read(R/'intermediate-M0-H5-native-v21-pixel-goal/FIRST_EXECUTOR_AGREEMENT.json')
value['output_IO_tests']=read(R/'intermediate-M0-H5-native-v22-output-io/IO_RECOVERY_TESTS.json')
value['output_IO_native_status']=read(R/'intermediate-M0-H5-native-v22-output-io/seed202610901/status.json')
value['output_IO_executor_agreement']=read(R/'intermediate-M0-H5-native-v22-output-io/FIRST_EXECUTOR_AGREEMENT.json')
value['memory_safe_native_owner']=read(R/'intermediate-M0-H5-native-v23-r2-memory-safe/OWNER.json')
value['memory_safe_native_status']=read(R/'intermediate-M0-H5-native-v23-r2-memory-safe/seed202610901/status.json')
value['memory_safe_executor_agreement']=read(R/'intermediate-M0-H5-native-v23-r2-memory-safe/FIRST_EXECUTOR_AGREEMENT.json')
current=R/'intermediate-M0-H5-complete-native-v24-temporal-RGB'
value['temporal_RGB_measurement_tests']=read(R/'temporal-RGB-geometry-candidate-v2/MEASUREMENT_TESTS.json')
value['temporal_RGB_development_replay']=read(R/'temporal-RGB-geometry-candidate-v2/RESULT.json')
value['completed_H5_numerical_qualification']=read(R/'adaptive-predictor-H5-complete-v2-r2/status.json')
value['completed_H5_temporal_native_owner']=read(current/'OWNER.json')
value['completed_H5_temporal_native_status']=read(current/'seed202610902/status.json')
value['completed_H5_temporal_executor_agreement']=read(current/'FIRST_EXECUTOR_AGREEMENT.json')
ar1=R/'intermediate-M0-H5-complete-native-v25-AR1-MPPI'
value['AR1_probability_tests']=read(R/'correlated-MPPI-candidate-v1/PROBABILITY_TESTS.json')
value['AR1_original_loop_tests']=read(R/'correlated-MPPI-candidate-v1/LOOP_EQUIVALENCE_TESTS.json')
value['AR1_native_owner']=read(ar1/'OWNER.json')
value['AR1_native_status']=read(ar1/'seed202610902/status.json')
value['AR1_executor_agreement']=read(ar1/'FIRST_EXECUTOR_AGREEMENT.json')
v26=R/'intermediate-M0-H5-complete-native-v26-feasible-MPPI'
v27=R/'intermediate-M0-H5-complete-native-v27-observable-MPPI'
v28=R/'intermediate-M0-H5-complete-native-v28-robot-domain'
v29=R/'intermediate-M0-H5-complete-native-v29-buffered-QA'
v30=R/'intermediate-M0-H5-complete-native-v30-contact-reference-QA'
v31=R/'intermediate-M0-H5-complete-native-v31-visual-task-score'
v32=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB'
for name,root in [('feasible_v26',v26),('observable_v27',v27),('robot_domain_v28',v28),('buffered_QA_v29',v29),('contact_reference_v30',v30),('visual_task_score_v31',v31),('support_consistent_RGB_v32',v32)]:
 value[name+'_owner']=read(root/'OWNER.json')
 value[name+'_status']=read(root/'seed202610902/status.json')
 check=read(root/'FIRST_EXECUTOR_AGREEMENT.json')
 value[name+'_executor_agreement']=None if check is None else {k:check.get(k) for k in
  ['phase','reference_wall_s','accelerated_wall_s','max_action_difference','candidate_and_mean_feasibility_equal']}
value['contact_reference_v30_full_rate_QA']=read(v30/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
value['contact_reference_v30_previous_failure']=read(v30/'PREVIOUS_CAPTURE_FAILURE.json')
value['contact_reference_v30_handoff_prefix']=read(v30/'COMPLETE_TEACHER_CONTACT_REFERENCE_PREFIX_V13.json')
value['contact_reference_v30_development_cutoff']=read(v30/'DEVELOPMENT_TASK_SCORE_RESOURCE_CUTOFF.json')
progress=read(R/'native-v30-public-progress-v1/status.json')
value['contact_reference_v30_public_progress']=None if progress is None else {k:v for k,v in progress.items() if k!='rows'}
if progress and progress.get('rows'):
 value['contact_reference_v30_public_progress']['first_estimate']=progress['rows'][0]
 value['contact_reference_v30_public_progress']['last_estimate']=progress['rows'][-1]
value['visual_task_score_v31_full_rate_QA']=read(v31/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
value['visual_task_score_v31_task_score_units']=read(v31/'TASK_SCORE_UNIT_CHECK.json')
value['visual_task_score_v31_handoff']=read(v31/'TASK_SCORE_HANDOFF.json')
value['visual_task_score_v31_development_cutoff']=read(v31/'DEVELOPMENT_RGB_SUPPORT_RESOURCE_CUTOFF.json')
support_replay=read(R/'support-consistent-RGB-v1/status.json')
value['support_consistent_RGB_replay']=None if support_replay is None else {k:v for k,v in support_replay.items() if k!='rows'}
value['support_consistent_RGB_v32_static_properties']=read(v32/'seed202610902/native/STATIC_NATIVE_PROPERTIES.json')
value['support_consistent_RGB_v32_full_rate_QA']=read(v32/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
value['support_consistent_RGB_v32_handoff']=read(v32/'TASK_SCORE_HANDOFF.json')
public32=read(R/'native-v32-public-progress-v1/status.json')
value['native32_completed_public_progress']=None if public32 is None else {k:v for k,v in public32.items() if k!='rows'}
if public32 and public32.get('rows'):
 value['native32_completed_public_progress'].update(first_estimate=public32['rows'][0],last_estimate=public32['rows'][-1])
a2_native=R/'A2-H5-native-development-v1'
value['actual_A2_native_current_RGB_CPU_proof']=read(R/'registered-variant-native-factory-v2-CPU-tensor/status.json')
value['actual_A2_native_owner']=read(a2_native/'OWNER.json')
value['actual_A2_native_status']=read(a2_native/'seed202610902/status.json')
value['actual_A2_native_processes']={}
for role,key in [('owner','pid'),('worker','worker_pid')]:
 pid=(value['actual_A2_native_owner'] or {}).get(key);args=[]
 if pid:
  try:args=[v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 value['actual_A2_native_processes'][role]=dict(pid=pid,live=any(str(a2_native) in arg for arg in args),command=args)
value['actual_A2_native_executor_agreement']=read(a2_native/'FIRST_EXECUTOR_AGREEMENT.json')
value['actual_A2_numerical_calibration']=read(a2_native/'numerical/status.json')
value['actual_A2_original_fine_fallback']=read(a2_native/'ORIGINAL_FINE_FALLBACK.json')
cpu_offload=R/'native-CPU-grounding-offload-v1'
value['native_CPU_offload_owner']=read(cpu_offload/'STATUS.json')
value['native_CPU_offload_mirror']=read(cpu_offload/'MIRROR_READY.json')
value['native_CPU_patch_equivalence']=read(cpu_offload/'CPU_EXECUTION_EQUIVALENCE.json')
value['native_CPU_restart_priority_deferral']=read(cpu_offload/'PRIORITY_M0_RESTART_TRIAL_DEFERRAL.json')
restart_trial=R/'M0-H5-feasibility-restart-native-v1'
value['bounded_restart_coordinator']=read(restart_trial/'COORDINATOR.json')
value['bounded_restart_CPU_construction']=read(restart_trial/'CPU_CONSTRUCTION_PROOF.json')
cpu_restart=read(restart_trial/'CPU_REPLAY.json')
gpu_restart=read(restart_trial/'REPLAY.json')
for key,entry in [('bounded_restart_CPU_replay',cpu_restart),('bounded_restart_GPU_replay',gpu_restart)]:
 value[key]=None if entry is None else {k:v for k,v in entry.items() if k not in ['planning_record','traceback']}
 if entry and entry.get('planning_record'):
  record=entry['planning_record'];restart=record.get('bounded_search_restart',{})
  value[key]['search_bank_outcomes']=[dict(outcome=b['record'].get('outcome'),work=b['work'],wall_s=b['wall_s'],constraint_diagnostics=b.get('constraint_diagnostics')) for b in restart.get('banks',[])]
  value[key]['actual_candidate_sequences']=restart.get('actual_candidate_sequences')
  value[key]['returned_feasible']=record.get('returned_feasible')
value['bounded_restart_native_status']=read(restart_trial/'seed202610902/status.json')
value['bounded_restart_CPU_resumption']=read(restart_trial/'CPU_COHORT_RESTART_HANDOFF.json')
value['bounded_restart_negative_CPU_cutoff']=read(restart_trial/'NEGATIVE_CPU_REPLAY_RESOURCE_CUTOFF.json')
first_control=read(restart_trial/'FIRST_CONTROL_DIAGNOSIS.json')
value['terminal_first_control_diagnosis']=None if first_control is None else {k:first_control.get(k) for k in
 ['phase','initial_gaps_m','physical_step_validity','predicted_object_position_m','predicted_object_velocity_m_s','error']}
value['terminal_position_only_RGB_fit']=read(restart_trial/'RGB_CONTACT_FIT.json')
contact_replay=read(restart_trial/'CONTACT_OBSERVER_REPLAY.json')
value['contact_consistent_observer_CPU_replay']=None if contact_replay is None else {k:v for k,v in contact_replay.items() if k not in ['rows','traceback']}
if contact_replay and contact_replay.get('rows'):
 value['contact_consistent_observer_CPU_replay']['rejected_rows']=[r for r in contact_replay['rows'] if r['contact_gate']['rejected_current_RGB_pose'][0][0]]
value['static_residual_context_cache_CPU']=read(restart_trial/'STATIC_RESIDUAL_CACHE_CPU.json')
contact_trial=R/'M0-H5-contact-consistent-native-v1'
value['contact_consistent_trial_owner']=read(contact_trial/'COORDINATOR.json')
value['contact_consistent_trial_native']=read(contact_trial/'seed202610902/status.json')
value['contact_consistent_trial_first_executor']=read(contact_trial/'FIRST_EXECUTOR_AGREEMENT.json')
contact_gpu=read(contact_trial/'REPLAY.json')
value['contact_consistent_trial_GPU_replay']=None if contact_gpu is None else {k:v for k,v in contact_gpu.items() if k not in ['planning_record','traceback','contact_consistent_observer']}
if contact_gpu and contact_gpu.get('planning_record'):
 r=contact_gpu['planning_record'];value['contact_consistent_trial_GPU_replay'].update(returned_feasible=r.get('returned_feasible'),
  banks=[dict(outcome=b['record'].get('outcome'),work=b['work'],wall_s=b['wall_s']) for b in r.get('bounded_search_restart',{}).get('banks',[])])
value['static_residual_cache_pending_native_activation']=read(contact_trial/'STATIC_CONTEXT_CACHE_ACTIVATION.json')
value['formal_nominal_final_reset_catalogue']=read(R/'formal-nominal-final-reset-catalogue-v1/READY.json')
value['native_CPU_offload_seed_statuses']={}
for role in ['M0','A2']:
 for seed in [1,2]:
  entry=read(Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/runs')/role/('seed'+str(seed))/'grounding/status.json')
  value['native_CPU_offload_seed_statuses'][role+'-seed'+str(seed)]=None if entry is None else {k:entry.get(k) for k in ['phase','pid','phase_updates','complete','error']}
replay=read(R/'native-v26-visual-replay-v2/RESULT.json')
value['v26_retained_RGB_replay']=None if replay is None else {k:replay.get(k) for k in
 ['phase','frames','fresh_valid_frames','optimizer_updates','checkpoint_sha256','formal_admitted']}
value['camera_observability_public_motion_proof']=read(R/'visual-observability-MPPI-v1/CAMERA_MOTION_PROOF.json')
fusion=R/'resolved-accuracy-core-fusion-v2'
value['resolved_accuracy_fusion_owner']=read(fusion/'OWNER.json')
value['resolved_accuracy_fusion_admission']=read(fusion/'ADMISSION.json')
value['resolved_accuracy_fusion_reference']=read(fusion/'reference/status.json')
value['resolved_accuracy_fusion_candidate']=read(fusion/'candidate/status.json')
value['actual_A2_native_restore']=read(R/'variant-native-factory-v1/A2_RESTORE_QA.json')
value['actual_A2_native_development_cutoff']=read(a2_native/'DEVELOPMENT_PRIMARY_MODEL_RESOURCE_CUTOFF.json')
value['native_CPU_execution_manifest']=read(cpu_offload/'EXECUTION_MANIFEST.json')
value['native_CPU_current_deployment']=read(cpu_offload/'CPU_V2_DEPLOY.json')
value['native_CPU_formal_quiescence_request']=read(cpu_offload/'FORMAL_GPU_QUIESCENCE_REQUEST.json')
value['contact_native_CPU_contention_disclosure']=read(contact_trial/'CPU_RESOURCE_CONTENTION.json')
value['batched_contact_observer_operator']=read(R/'batched-contact-observer-CPU-v4/STATUS.json')
value['batched_contact_observer_previous_failures']={name:read(R/name/'STATUS.json') for name in ['batched-contact-observer-CPU-v2','batched-contact-observer-CPU-v3']}
value['matched_contact_operator_admission']=read(contact_trial/'MATCHED_CONTACT_OPERATOR_ADMISSION.json')
success_trial=R/'M0-H5-success-priority-native-v1'
value['success_priority_native_owner']=read(success_trial/'OWNER.json')
value['success_priority_native_status']=read(success_trial/'seed202610902/status.json')
value['success_priority_protocol']=read(success_trial/'SUCCESS_PRIORITY_PROTOCOL.json')
value['success_priority_native_processes']={}
for role,key in [('owner','pid'),('worker','worker_pid')]:
 pid=(value['success_priority_native_owner'] or {}).get(key);args=[]
 if pid:
  try:args=[v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(bytes([0])) if v]
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 value['success_priority_native_processes'][role]=dict(pid=pid,live=any(str(success_trial) in arg for arg in args),command=args)
value['physics_baseline_separation']=read(R/'physics-baseline-separation-v1/status.json')
value['CPU_full_rate_geometry_thread_profile']=read(R/'full-rate-geometry-CPU-threads-v2/RESULT.json')
value['known_robot_domain_failure_regression']=read(v28/'ROBOT_DOMAIN_REGRESSION.json')
value['buffered_QA_v29_advance']=read(v29/'ADVANCE.json')
value['buffered_QA_v29_live_shadow']=read(v29/'seed202610902/native/BUFFERED_FULL_RATE_QA.json')
value['buffered_all800_tick_geometry_admission']=read(R/'batched-full-rate-geometry-v5/ADMISSION.json')
value['IID_development_resource_cutoff']=read(current/'PAIRED_DEVELOPMENT_RESOURCE_CUTOFF.json')
value['public_progress_CPU_measurement']=read(R/'native-v24-public-progress-v1/RESULT.json')
value['completed_H5_temporal_native_processes']={}
owner=value['completed_H5_temporal_native_owner'] or {}
for name,key in [('owner','pid'),('worker','worker_pid')]:
 pid=owner.get(key);args=[]
 if pid:
  try:args=[v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
  except (FileNotFoundError,PermissionError,ProcessLookupError):pass
 value['completed_H5_temporal_native_processes'][name]=dict(pid=pid,live=any(str(current) in arg for arg in args),command=args)
value['owned_processes']={name:dict(pid=pid,live=(Path('/proc',str(pid),'cmdline').exists())) for name,pid in
 [('old_optional_collection_owner',26652),('predictor_resolution_queue',51562),('no_FMA_queue',51580),
  ('intermediate_H5_native_owner',58857),('intermediate_H5_native_worker',58877),('pixel_goal_native_owner',61829),
  ('memory_safe_native_owner',1868),('memory_safe_native_worker',1888)]}
value['user_speed_priority']=read(Path('/opt/data/private/qawm_assembly/Mini/doc/experiment_20261102_user_speed_priority.json'))
print(json.dumps(value))
'''


def probe(host,port,code,python='python3'):
    c=connection(host,port)
    try:
        return json.loads(execute(c,"env CUDA_VISIBLE_DEVICES='' "+python+' -c '+shlex.quote(code)))
    finally:
        c.close()


def main():
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        af=pool.submit(probe,'10.103.9.37',50791,A100_CODE,'/opt/qawm-contact/envs/train/bin/python')
        nf=pool.submit(probe,'219.223.181.7',25118,NATIVE_CODE)
        a100,native=af.result(),nf.result()
    date=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
    watcher_file=next((HERE/('COMPLETED_NATIVE_V'+str(version)+'_TRANSFER_STATUS.json') for version in [16,15,14,13,12,11,10,9]
        if (HERE/('COMPLETED_NATIVE_V'+str(version)+'_TRANSFER_STATUS.json')).exists()))
    value=dict(schema='qawm-priority-H10-pipeline-audit-v1',recorded_at=date,epoch=time.time(),
        A100=a100,native=native,native_full_teacher_watcher=json.loads(watcher_file.read_text(encoding='utf-8')),
        complete_neural_architecture_preserved=True,simulator_pose_or_contact_training_targets_added=False,
        formal_QAT_results_complete=bool((a100['QAT_fit_status'] or {}).get('complete')),Task2_formal_success_rate=None,
        next_actions=['Use the already frozen H10 dataset; remaining optional acquisition is outside this run and never silently merged',
            'Continue actual full-model M0/A2 updates in the same frozen H10 phase',
            'Continue own optimizer and committed counts through100 actual H10 updates',
            'Automatically calibrate/fit ordinary and contact FP16/W8A8 QAT from the actual completed M0',
            'Run the fixed completed-H5 development milestone with qualified current-RGB tracking and numerical integration; retain actual native outcomes',
            'Automatically bind the completed teacher to matched Task2 development, then fresh independent evaluation'])
    adoption=HERE/'SELECTED_ADJOINT_ADOPTION_QUEUE.json'
    value['conditional_adjoint_backend_adoption']=json.loads(adoption.read_text(encoding='utf-8')) if adoption.exists() else None
    raw=json.dumps(value,indent=2)+'\n'
    (HERE/'PRIORITY_H10_PIPELINE_20261102.json').write_text(raw,encoding='utf-8')
    (HERE/'ROUND11_LATEST.json').write_text(raw,encoding='utf-8')
    counts={role:entry['actual_committed_updates'] for role,entry in a100['training'].items()}
    owner_live=native['owned_processes']['old_optional_collection_owner']['live']
    collection_phase=('optional_acquisition_deferred_outside_frozen_dataset'
        if native.get('optional_collection_deferral') and not owner_live else native['current_cohort_owner']['phase'])
    heading='## 2026-11-02 frozen available H10 data removes extra acquisition from the critical path'
    note='\n\n'+heading+'\n\n'
    note+='User-authorized native RTX4090 priority preemption retained; source/output files of competing work were not deleted. '
    note+='Both A100 jobs continue unchanged full-model training. Actual checkpoint counters: '+json.dumps(counts)+'. '
    note+='Full B4/H10 stable any-finger RGB likelihood check completed one development optimizer update with18 active neural groups; '
    note+='normal graph full MPPI agreement is exact in action, with2008 actual graph calls. These are engineering qualifications, not Task2 SR. '
    note+='Transient shared-storage rename errors caused two collection coordinators to exit; an I/O-only bounded retry layer and fixed-seed resumption owner were installed without restarting the active SDK worker. '
    note+='The strengthened I/O handler accepts an ambiguous network rename only after comparing its destination with the source SHA retained before the operation. '
    note+='Offline receipt-chain recovery retained22 completed QA-passed controls from failed TRAIN seed2026112001;14 of23 RGB frames fitted, yielding2 weak any-finger co-motion windows. Original failed status and diagnostics are unchanged; no simulator was restarted. '
    note+='An independent TRAIN-only CPU readiness run on an actual full M0 H5 snapshot admitted all18 sampled new H10 neural geometry/velocity windows. Its first recovered co-motion window completed all10 image-free physical predictions with every step valid. This is readiness evidence, not an optimizer update, test accuracy or Task2 success. '
    note+='A new detached-rank reuse candidate preserves the complete normal KKT program and compares all geometry values before cache reuse. FP32/FP64 CPU checks atB1/B4/B16 passed, including mutation invalidation. A leased full H5/K16/I1 MPPI equality check is queued after all fixed training-data attempts; this candidate has not been installed in main training, QAT or native control. '
    note+='The shared expanded-RGB H10 dataset is now frozen at the explicit user-priority resource cutoff, with413 real RGB frames and158 structural ten-step windows. All already transferred checked TRAIN episodes and safe failed prefixes were included; five not-yet-transferred IDs were explicitly deferred. No acquisition is now a gate for H10. Original budgets and architecture remain unchanged. '
    note+='The one optional causal-gap positive proposal was not admitted or applied. Original RGB event rules and unchanged RGB marker-reference fitting remain in force. Each variant binds its own completed H5 parent, retaining Adam moments and counters. No simulator contact/pose training targets added. '
    note+='The tensor-only rank-reuse numerical probe was explicitly stopped and retained. The subsequent whole-core fusion with complete KKT graphs completed but failed its strict full-MPPI action agreement check; physical feasibility flags agreed, but the action difference was0.000370733. It was not admitted or installed. A separately versioned TRAIN-only prediction sweep now compares0.5/1/2ms near-contact integration resolution while retaining all physical laws, solver iterations and learned modules. No numerical-resolution change has yet been admitted. '
    note+='Formal QAT ownerv6 now requires the actual final H10 data/campaign and v18 numerical backend; native transfer watcher v8 carries those same bindings and actual teacher physical helpers. '
    note+='Formal QAT updates remain0; complete Task2 success has not been established. See experiment_20261102_priority_h10_pipeline.json for hashes and live statuses.\n'
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        doc='/opt/data/private/qawm_assembly/Mini/doc/experiment_20261102_priority_h10_pipeline.json'
        with s.open(doc,'w') as stream:
            stream.write(raw)
        journal='/opt/data/private/qawm_assembly/Mini/doc/past_experiment.md'
        current=s.open(journal).read().decode()
        if heading not in current:
            with s.open(journal,'a') as stream:
                stream.write(note)
    finally:
        s.close();c.close()
    print(json.dumps(dict(actual_committed_updates=counts,native_collection_owner=native['current_cohort_owner']['pid'],
        native_collection_owner_live=owner_live,native_collection_phase=collection_phase,
        formal_QAT_updates_by_recipe=a100['formal_QAT_updates_by_recipe'],
        formal_Task2_SR=None,record=str(HERE/'PRIORITY_H10_PIPELINE_20261102.json')),ensure_ascii=False))


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
