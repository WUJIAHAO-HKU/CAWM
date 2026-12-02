"""Record the actual trajectory, qualified speed work, and the queued handoff."""
from pathlib import Path
import concurrent.futures,json,shlex,time
from transfer_public_targets import connection
from transfer_completed_native import execute
from controller_status_io_v72 import atomic_json

HERE=Path(__file__).resolve().parent
NATIVE=r'''
from pathlib import Path
import json,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
s=read(S/'EVALUATION_STATUS.json');family=read(S/'ACTIVE_EVALUATION_FAMILY.json');D=S/'fused-tiny-QP-native-v94'
out=dict(epoch=time.time(),evaluation={k:s.get(k) for k in ['pid','phase','job','worker_pid','seed','error']},controls=s.get('current',{}).get('executed_controls'),
 active_family=family,handoff=read(D/'STATUS.json'),prepared_precision=read(S/'precision-score-v89/PREPARED.json'),
 objective_CPU=read(S/'precision-score-v89/CPU_VALIDATION.json'),full_model_CPU=read(S/'precision-score-v89/FULL_MODEL_CPU_INTEGRATION.json'),processes={})
for label,pid in [('evaluation_owner',s.get('pid')),('task_worker',s.get('worker_pid')),('handoff_worker',out['handoff']['pid'])]:
 p=Path('/proc')/str(pid)/'cmdline';out['processes'][label]=dict(pid=pid,cmdline=p.read_bytes().decode(errors='replace').replace('\x00',' ') if p.exists() else None)
p=S/'precision-executor-v90/START.json'
if p.exists():out['activated_precision_family']=read(p)
p=D/'POST_PROOF_ACTIVATION_ERROR.json'
if p.exists():out['handoff_error']=read(p)
out['new_formal_assignments']=[str(p) for pattern in ['*-release-aligned-v39-H10/ASSIGNED-*.json','*-precision-executor-v90-H10/ASSIGNED-*.json'] for p in (S/'jobs').glob(pattern)]
print(json.dumps(out))
'''
A100=r'''
from pathlib import Path
import json,time
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44');v=json.loads((Q/'OWNER_STATUS.json').read_text());a=v.get('actual_status',{})
out=dict(epoch=time.time(),owner={k:v.get(k) for k in ['pid','phase','worker_pid','gpu','stage','error']},
 actual={k:a.get(k) for k in ['phase','actual_qat_optimizer_updates','profile_updates','rank_support','complete','error']},processes={})
for label,pid in [('owner',v.get('pid')),('worker',v.get('worker_pid'))]:
 p=Path('/proc')/str(pid)/'cmdline';out['processes'][label]=dict(pid=pid,cmdline=p.read_bytes().decode(errors='replace').replace('\x00',' ') if p.exists() else None)
print(json.dumps(out))
'''
def query(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=40))
 finally:c.close()
def main():
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  fs={'native':pool.submit(query,'219.223.181.7',25118,NATIVE),'A100':pool.submit(query,'10.103.9.37',50791,A100)}
  live={k:f.result() for k,f in fs.items()}
 proof=json.loads((HERE/'FUSED_TINY_QP_COMPLETE_OR_LIVE_V81.json').read_text())['status']
 exact=json.loads((HERE/'EXACT_FIXED_POINT_FINAL_OR_LIVE_V86.json').read_text())
 assert proof['phase']=='complete' and len(proof['rows'])==10 and all(r['all_forward_tensors_bitwise_equal'] for r in proof['rows'])
 raw=[r['seconds'] for r in proof['steady'] if r['executor']=='reference'];fused=[r['seconds'] for r in proof['steady'] if r['executor']=='fused']
 bad=[r['seconds'] for r in exact['steady'] if r['executor']=='fused'];bad_ref=[r['seconds'] for r in exact['steady'] if r['executor']=='reference']
 record=dict(schema='qawm-active-three-part-goal-progress-v97',epoch=time.time(),goal_status='active',goal_complete=False,
  previous_goal_turn_classification='Progress: completed matched exports, repaired collision feasibility and automatic evaluation ordering',
  this_turn_classification='Progress: isolated compiler operational, full-output equivalent speedup measured, task-stage evidence obtained, precision score fixed and CPU-qualified, automatic native handoff queued',
  live=live,trajectory_prefix=json.loads((HERE/'DEVELOPMENT_PREFIX_ENDPOINT_AUDIT_V88.json').read_text()),
  qualified_A100_fusion=dict(all10_complete_predictions_bitwise_equal=True,logical_parameters=1098888,
   NN_weights_unchanged=proof['NN_weights_unchanged'],original_physical_equations_constraints_substeps_and_iterations_retained=True,
   baseline_steady_seconds=raw,fused_steady_seconds=fused,mean_speedup=sum(raw)/sum(fused),
   scope='B16H5 world-model prediction only; shared2CPU quota with QAT; engineering evidence, not standalone publication latency'),
  declined_exact_fixed_point=dict(all10_predictions_bitwise_equal=True,mean_speedup=sum(bad_ref)/sum(bad),
   disposition='Not deployed: host-loop exact-equality checks make inference slower',training_unchanged=True),
  score_amendment=dict(added='Explicit terminalXY precision at existing5um scale',existing3D_goal_and_four_weights_retained=True,
   no_neural_retraining_or_new_training_data=True,success_endpoint_unchanged=True,
   qualification='Mathematical geometry checks plus actual full1098888-parameter CPU integration passed',
   deployed=False if 'activated_precision_family' not in live['native'] else True,
   source_package=live['native']['prepared_precision']['package']),
  pipeline=dict(continuation='Native4090 qualification queues behind the active trial. While holding its lease after proof, freeze one common precision-score package, validate actual CPU restore, publish2development trials, then original32independent tests per float variant',
   mathematical_optimizer_failure='Preserve the rejected optimization and retain the original complete executor; do not weaken task/physics thresholds',
   QAT_training='Registered ordinary/contact task+ranking objectives continue unchanged; deployments share the new terminal cost and will evaluate ordering for that actual score',
   independent_tests='Original32paired seeds retained, no new formal assignment',
   monitor='paper_results_goal_monitor_dynamic_v96.py',quantized_export_relay='relay_qat_deployments_dynamic_v93.py',
   native_handoff='fused-tiny-QP-native-v94/qualify_native_precision_handoff_v91.py',target_family='precision-executor-v90'),
  unmet=['Full300step successful development under the new score','Frozen32full M0 independent results with at least26successes',
   'Matched32each A1/A2/A3 independent results','Ordinary/contact QAT300real commits per recipe and matchedFP16/W8A8 deployment results',
   'Independent contact/ranking metrics and standalone deployment timing/engine disclosure'],
  formal_main_SR=None,formal_ablation_SR=None,formal_QAT_SR=None)
 atomic_json(HERE/'GOAL_PROGRESS_V97.json',record);atomic_json(HERE/'CURRENT_EXPERIMENT_STATE.json',record)
 actions=dict(goal_status='active',epoch=time.time(),native=live['native']['evaluation'],QAT=live['A100']['actual'],
  immediate='Inspect the native-v94 actual process and the current old-package trial. Do not rerun assigned episodes. When the lease becomes free, v94must compute its proof and automatically activate precision-executor-v90.',
  if_callback_fails='Inspect native-v94/POST_PROOF_ACTIVATION_ERROR.json and precision-handoff.log. Preserve source/partial artifacts; repair/version the CPU finalizer. The superseded unassigned old pilot and publisher are deliberately held.',
  monitor=record['pipeline']['monitor'],relay=record['pipeline']['quantized_export_relay'],
  source_notes='Precision score addsXY term using existing5um scale; all NN weights/physics/endpoints unchanged. Do not deploy the slower uncaptured fixed-point candidate. Tiny-QP fusion has actual1.54x engineering gain and10bitwise equivalent A100cases, native proof pending.',
  queued_source_files=['finalize_precision_pipeline_v90.py','qualified_fused_executor_v90.py','fused_tiny_qp_candidate_v76.py'],
  optional_future_speed_work='GPU0 is free after completed inference qualifications. Any further training execution optimization must validate real VJPs and resume only at a clean bounded-block boundary. Do not privately change substeps/forces/models.',
  unmet=record['unmet'])
 atomic_json(HERE/'CONTINUATION_NEXT_ACTIONS_V97.json',actions)
 doc=Path.cwd()/'work/qawm-contact-experiments-20261029/source/Mini/doc';name='round11_goal_progress_20261103_v97.json'
 atomic_json(doc/name,record)
 counts=live['A100']['actual'].get('actual_qat_optimizer_updates')
 text=('\n\n### 2026-11-03 Full-model speed proof and task-precision handoff V89/V90\n'
  'All four float models remain complete100/100/100 on frozen10TRAIN trajectories. '
  'The active old-package M0 development prefix has actual37.005um peak lift, transfer and release, with the last10 observed states supported, still and tool-clear. '
  'Its XY error is8.7748um, above the unchanged5um criterion; this is a prefix diagnostic, not a300step success or formal SR. Diagnostic truth was never supplied to a policy. '
  'The old3D goal distance can prefer a lateral offset while lifted because lift reward cancels near-goal lateral preference. '
  'Add an explicitXY log penalty at the existing5um scale while retaining the old3D goal, all four weights, reach/lift/release terms and success endpoint. '
  'Mathematical checks and actual1098888-parameter CPU restore/physics/MPPI integration passed. No data, NN weights, learned modules or physical equations were changed. '
  'An isolated mirrored Ubuntu20 compiler enables Torch/Triton fusion without installing system packages or changing running training libraries. '
  'All10 A100complete-model comparisons across5causal histories and B1H1/B16H5 are bitwise equal, including every predicted state/validity. '
  'B16H5 stable reference times15.3653/15.2498/15.3570s become9.9289/9.9158/9.9957s, mean1.5406x. These share2CPU quota with QAT and are engineering measurements, not publication deployment latency. '
  'Exact fixed-point early exits also preserve all10predictions but slow steady inference to29.94-30.04s; reject that execution candidate. '
  'The native4090 proof and atomic precision-family finalizer are queued as native-v94 behind the live trial. '
  'A completed native proof selects fusion only with reliable exactness/gain; otherwise the original complete executor remains. '
  'The finalizer CPU-validates one immutable common package, queues the two fixed development trials, then publishes the same32fresh seeds for each float model only after acceptance. '
  'Only unassigned old pilot/publisher and owned GPU-waiting proof processes were superseded. Active trial and all failures remain. '
  'Dynamic family pointers now keep export, quantized followup and actual-process monitoring synchronized across this handoff. '
  f'Latest paired QAT counts: {json.dumps(counts)}. Registered QAT objectives continue unchanged; the new deployed terminal score will be evaluated separately for ranking preservation. '
  'Formal main/ablation/QAT success rates remain unavailable and the goal remains active.\n')
 with (doc/'past_experiment.md').open('a',encoding='utf8') as f:f.write(text)
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  remote='/opt/data/private/qawm_assembly/Mini/doc';s.put(str(doc/name),remote+'/'+name)
  with s.open(remote+'/past_experiment.md','a') as f:f.write(text)
 finally:s.close();c.close()
 print(json.dumps(dict(goal_active=True,QAT=counts,native_controls=live['native']['controls'],native_job=live['native']['evaluation']['job'],
  handoff_phase=live['native']['handoff']['phase'],mean_A100_fusion_speedup=record['qualified_A100_fusion']['mean_speedup'],
  formal_SR=None,record=str(HERE/'GOAL_PROGRESS_V97.json')),indent=2))
if __name__=='__main__':main()
