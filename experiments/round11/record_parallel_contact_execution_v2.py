"""Record actual training, restored execution and matched prospective QAT."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
snapshot=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'));a=snapshot['A100'];n=snapshot['native']
value=dict(schema='qawm-actual-parallel-contact-execution-v2',recorded_at=datetime.datetime.now().astimezone().isoformat(),
 actual_float_counts={k:v['actual_committed_updates'] for k,v in a['training'].items()},
 extra_own_seed_grounding=n['native_CPU_offload_seed_statuses'],CPU_execution_equivalence=n['native_CPU_patch_equivalence'],
 CPU_resource_execution=n['native_CPU_execution_manifest'],CPU_owner=n['native_CPU_offload_owner'],
 actual_Task2_development=n['contact_consistent_trial_native'],actual_native_owner=n['contact_consistent_trial_owner'],
 actual_GPU_recovery=n['contact_consistent_trial_GPU_replay'],first_native_executor=n['contact_consistent_trial_first_executor'],
 actual_operator_equivalence=n['batched_contact_observer_operator'],preserved_failed_operator_checks=n['batched_contact_observer_previous_failures'],
 current_formal_QAT_owner=a['QAT_owner'],formal_QAT_updates=a['formal_QAT_updates_by_recipe'],
 formal_handoffs=json.loads((HERE/'MATCHED_CONTACT_PIPELINE_V15_ACTIVATED.json').read_text(encoding='utf-8')),
 A2_development_cutoff=n['actual_A2_native_development_cutoff'],native_timing_contention=n['contact_native_CPU_contention_disclosure'],
 formal_Task2_SR=None,complete_Task2_success_not_yet_established=True,
 frozen_float_source_and_recipe_retained=True,direct_positive_label_gate_added=False,
 fake_labels_or_optimizer_updates_or_successes_added=False)
raw=json.dumps(value,indent=2)+chr(10);(HERE/'PARALLEL_CONTACT_EXECUTION_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 doc='/opt/data/private/qawm_assembly/Mini/doc'
 with s.open(doc+'/experiment_20261102_parallel_contact_execution.json','w') as f:f.write(raw)
 heading='### 2 November 2026: actual same-bank GPU recovery, ongoing native actions and parallel own-seed CPU training'
 note=(heading+'\n\n'
  'The known-tool-CAD RGB measurement rejection recovered a complete feasible plan from the exact original CUDA candidate bank: 8/16 candidates were feasible and the returned weighted sequence was valid; no optimizer restart was needed. The full first reference/accelerated native MPPI comparison agreed exactly in action and candidate/mean feasibility before execution. The current M0-H5 checkpoint has5000grounding/100H1/100H5/0H10updates and1098888neural parameters. Its300-control native development trial has actually executed '+str(value['actual_Task2_development']['executed_controls'])+' controls. It has passed the former26-control failure point, but a complete grasp, transport, release and stable-placement success has not been established. These development actions are not a formal success-rate result.\n\n'
  'The own A2-H5 development run was deliberately interrupted after27completed controls to prioritize the primary model repair. Its unfinished next call, status and observations are preserved in the resource-cutoff record. The A100 A2 trainer was not interrupted. Current M0/A2development numerics/observer conditions differ, so their native prefixes are not a matched ablation comparison.\n\n'
  'The first batched observer check uncovered a planner-only camera broadcast applied to a subset of missing-measurement rows; the posterior now calls the full physical world model without candidate-only decorators. A subsequent batched physical prior had differing validity, and its per-row execution repaired those flags. The preserved next check still failed the original10nmposition tolerance, with a maximum47.03179nmposition difference and matching flags. Rather than relaxing that criterion, the complete posterior is now executed per row and concatenated with autograd intact. Current RGB/CNN, GRU, full graph, physical/residual model and all constraints remain active. The effective training batch remains4; this is an explicit posterior microbatch1 execution amendment. The final seven fresh-process runs passed27B1history comparisons and44B4/standalone row comparisons, with zero maximum keypoint/position difference and identical validity/freshness/rejection flags. Original failed checks are retained. This operator comparison does not establish QAT backward support or task accuracy.\n\n'
  'The idle completed-teacher native watcher was upgraded tov15 and the idle QAT owner tov11. Neither actual float trainer nor the current native trial was restarted. Actual full M0counts5000/100/100/100 remain required; ordinary/contactQATretain300real paired transactions, bothFP16/W8A8profiles and effectiveB4. Native/calibration/teacher/student use the same causal RGB tracking, pixel-space goal-plane fit, known-support filter and tool-CAD observation rejection. OpenCV4.11.0.86was installed offline in the A100 environment with--no-depsafter its DNS prevented normal installation; existing NumPy/Torch were not replaced. QAT fitting completion now means its actual300optimizer transactions; event/ranking support and mechanism verification remain separate recorded fields, and qualification_promoted remainsfalse. Unobserved event classes do not become invented labels or verified mechanisms. Formal QATupdates are still0until the actual complete teacher.\n\n'
  'The A100container has a real2-core CPUquota and cannot currently be expanded. Four own additional-seed visual-grounding jobs were resumed on native CPU after an actual same-checkpoint/B16numerical comparison betweenTorch2.7.1and2.7.0 found identical loss terms, gradients and post-AdamWparameters. They preserve their own optimizer/sampler/RNG state and unchanged5000groundingbudget, with no joint updates claimed. The native container has20CPUcores;4workers use3threads each and reserve8cores plus8GiBmemory. CPU-only training creates no CUDA context or native GPU lease. It may overlap this explicitly development-only native trial, so contended wall times are excluded from formal inference benchmarks. Actual completed-teacher export or a quiescence request stops/saves these owned CPU workers before exclusive completed-teacher calibration/profiling. The completed-teacher preflight checks actual process exit rather than trusting a status flag.\n\n'
  'Actual current float checkpoint counts are '+json.dumps(value['actual_float_counts'])+'. Current extra-seed counts are '+json.dumps({k:v['phase_updates'] for k,v in value['extra_own_seed_grounding'].items()})+'. Only real completed5000-update own-seed checkpoints can return to the quiescent canonical A100run paths. The frozen nominal final128ungrasped reset catalogue remains unexecuted; no inspected developer/prediction episode was promoted to fresh final testing. See companion JSONfor source hashes, workers, counter evidence and retained failures.\n')
 code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(doc+'/past_experiment.md',heading,note)
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
finally:s.close();c.close()
print(json.dumps(dict(actual_counts=value['actual_float_counts'],extra_seed_grounding={k:v['phase_updates']['grounding'] for k,v in value['extra_own_seed_grounding'].items()},
 actual_development_controls=value['actual_Task2_development']['executed_controls'],formal_QAT_updates=value['formal_QAT_updates'],formal_Task2_SR=None)))
