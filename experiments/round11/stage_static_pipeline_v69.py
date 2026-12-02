"""Prospectively queue the proven common CAD constraint, without changing a live trial."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
CODE=r'''
from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time,py_compile
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,v):
 p=Path(p);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
F=S/'static-clearance-v68';old=S/'release-pruning-v42';P=S/'package-static-clearance-v68'
assert not (F/'EVALUATION_SETUP_READY.json').exists(),'Already committed: inspect instead of rerun'
proof=read(F/'FULL_MODEL_CPU_INTEGRATION.json');pkg=proof['package']
assert sha(P/'source-manifest.json')==pkg['sha256']
assert all(proof[k] for k in ['NN_weights_unchanged','actual_physical_transition_computed','static_flags_enter_actual_MPPI_scores','reward_values_unchanged'])
assert proof['logical_parameters']==1098888 and proof['actual_optimizer_updates']==0
assert not read(old/'PUBLISHER_STATUS.json').get('published')
assert not any((S/'jobs').glob('*-release-aligned-v39-H10/plan.json'))
cancelled=[]
def stop_owned(pid,token,reason):
 p=Path('/proc')/str(pid)/'cmdline'
 if not p.exists():return
 cmd=p.read_bytes();assert token.encode() in cmd,(pid,token,cmd)
 os.kill(pid,signal.SIGTERM);cancelled.append(dict(pid=pid,cmdline=cmd.decode(errors='replace').replace('\x00',' '),reason=reason,epoch=time.time()))
stop_owned(read(old/'START.json')['publisher_pid'],'release_pruning_publisher_v43.py','Superseded before any final tests; active episode preserved')
follow=read(S/'QAT_FOLLOWUP_STATUS_V52.json')
assert follow['phase']=='waiting_registered_float_and_ablation_comparison'
stop_owned(follow['pid'],'native_qat_followup_v52.py','Use the same static constraint for float and quantized deployments')
# Cancel only two owned diagnostics still waiting before GPU use.
D=S/'native-diagnostics-v55';status=read(D/'OWNER_STATUS.json')
assert status['phase']=='waiting_shared_lease_no_assigned_trial_interrupted'
stop_owned(status['pid'],'native_servo_replay_owner_v55.py','CAD proves tool/platform collision; fix candidate feasibility instead of altering servo')
save(D/'CANCELLED_BEFORE_GPU_V69.json',dict(reason=cancelled[-1]['reason'],old_status=status,epoch=time.time(),formal_SR=None))
D=S/'deferred-sync-qualification-v62';gpu=read(D/'GPU_RESULT.json');status=read(D/'OWNER_STATUS.json')
assert gpu['phase']=='waiting_shared_GPU_lease_no_trial_interrupted'
stop_owned(status['pid'],'deferred_qualification_owner_v57.py','A100 equivalence passed but no stable speed gain; original executor retained')
stop_owned(status['worker_pid'],'qualify_deferred_residual_v57.py','Cancel unstarted redundant GPU qualification; preserve A100 proof')
save(D/'CANCELLED_BEFORE_GPU_V69.json',dict(reason='No stable speed gain in completed A100 proof; original executor chosen',old_status=status,gpu_wait_status=gpu,epoch=time.time(),formal_SR=None))

for name in ['CAMPAIGN_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json']:
 assert not (F/name).exists();shutil.copy2(old/name,F/name)
base=read(old/'BASE_PLAN.json')
base.update(package=pkg,development_source=pkg,policy=bind(P/'diagnostic_policy.py'),diagnostic_policy=bind(P/'diagnostic_policy.py'),
 fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),declared_tool_static_constraint=bind(F/'CONSTRAINT_CONTRACT.json'),
 static_constraint_integration_proof=bind(F/'FULL_MODEL_CPU_INTEGRATION.json'),inference_backend='cudagraph')
base['visual_task_potential']['source']=bind(P/'visual_task_potential_v1.py')
save(F/'BASE_PLAN.json',base)
protocol=read(old/'PROTOCOL.json');protocol.update(schema='qawm-prospective-static-collision-development-pipeline-v69',
 epoch=time.time(),parent_protocol=bind(old/'PROTOCOL.json'),source_package=pkg,
 development_job='M0-static-clearance-v68-development-H10',static_collision_contract=bind(F/'CONSTRAINT_CONTRACT.json'),
 integration_proof=bind(F/'FULL_MODEL_CPU_INTEGRATION.json'),same_constraint_all_float_ablation_precision_profiles=True,
 numerical_executor='Original complete executor; no finite-check deferral',
 no_current_assigned_trial_interrupted=True,original_fresh_test_seeds_retained=True,all_these_test_seeds_unconsumed=True,
 formal_job_naming_retains_score_revision='release-aligned-v39',formal_SR=None)
save(F/'PROTOCOL.json',protocol)

J=S/'jobs/M0-static-clearance-v68-development-H10';J.mkdir(exist_ok=False)
trained=S/'jobs/M0-synchronous-H10';pilot=dict(base)
for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
 if (trained/name).exists():shutil.copy2(trained/name,J/name)
pilot.update(variant='M0',deployment_id='M0',split='development',episode_seeds=read(F/'CAMPAIGN_CONTRACT.json')['development_seeds'],
 reset_catalogue=bind(S/'development-reset-catalogue.json'),reset_contract=bind(S/'development-reset-contract.json'),
 checkpoint=bind(J/'checkpoint.pt'),frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
 repaired_training_provenance=read(trained/'plan.json')['repaired_training_provenance'],trained_horizon=10,
 interim_training_progress=False,full_training_stage_complete=True,executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'))
assert pilot['checkpoint']['sha256']==proof['package'].get('checkpoint_sha256',pilot['checkpoint']['sha256'])
assert all(read(J/'training-receipt.json')['actual_phase_updates']['H'+str(h)]==100 for h in [1,5,10])
save(J/'plan.json',pilot)

# Existing precision plans are unassigned. Rebind only implementation/static-contract fields.
rebased=[]
for target in (S/'jobs').glob('M0-PTQ-*-H10'):
 assert not list(target.glob('ASSIGNED-*.json')) and not list(target.glob('seed*/ATTEMPT_STARTED.json'))
 p=read(target/'plan.json');save(target/'PLAN_BEFORE_STATIC_V68.json',p)
 for key in ['package','development_source','policy','diagnostic_policy','visual_task_potential','fixed10_campaign_contract','declared_tool_static_constraint','static_constraint_integration_proof','inference_backend']:
  p[key]=base[key]
 p.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
 save(target/'plan.json',p);rebased.append(target.name)
save(S/'UNIFIED_NATIVE_PACKAGE_V68.json',dict(package=pkg,static_constraint=base['declared_tool_static_constraint'],
 CPU_integration=base['static_constraint_integration_proof'],same_float_ablation_QAT_PTQ_package=True,epoch=time.time()))

publisher=(S/'release_pruning_publisher_v43.py').read_text().replace("F=S/'release-pruning-v42'","F=S/'static-clearance-v68'").replace("S/'jobs/M0-release-pruning-v42-development-H10'","S/'jobs/M0-static-clearance-v68-development-H10'")
publisher=publisher.replace('qawm-release-score-test-publisher-v41','qawm-static-collision-test-publisher-v69')
publisher_path=S/'static_clearance_publisher_v69.py';compile(publisher,str(publisher_path),'exec');publisher_path.write_text(publisher)
followup=(S/'native_qat_followup_v52.py').read_text().replace('QAT_FOLLOWUP_STATUS_V52','QAT_FOLLOWUP_STATUS_V69').replace('QAT_CLOSED_LOOP_RESULTS_V52','QAT_CLOSED_LOOP_RESULTS_V69').replace('NATIVE_QAT_PACKAGE_V48.json','UNIFIED_NATIVE_PACKAGE_V68.json')
follow_path=S/'native_qat_followup_v69.py';compile(followup,str(follow_path),'exec');follow_path.write_text(followup)
save(F/'PREVIOUS_REQUIRED_PROFILE.json',read(S/'REQUIRED_PHYSICS_PROFILE.json'))
save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=pkg,formal_test_requires_repaired_training_provenance=True,
 reason='Common declared CAD tool/platform feasibility; preserve current assigned episode',protocol=bind(F/'PROTOCOL.json')))
ready=dict(epoch=time.time(),package=pkg,protocol=bind(F/'PROTOCOL.json'),development_job=J.name,
 preserved_live_evaluation=read(S/'EVALUATION_STATUS.json').get('worker_pid'),cancelled_owned_waiters=cancelled,
 rebased_unassigned_precision_plans=rebased,formal_SR=None)
save(F/'EVALUATION_SETUP_READY.json',ready)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1');env.pop('QAWM_DEVELOPMENT_LEASE_FD',None)
env['QAWM_NATIVE_PYTHON']='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
p=subprocess.Popen(['python3','-u',str(publisher_path)],env=env,cwd=str(S),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
f=subprocess.Popen(['python3','-u',str(follow_path)],env=env,cwd=str(S),stdout=(F/'qat-followup.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
ready.update(publisher_pid=p.pid,precision_followup_pid=f.pid);save(F/'START.json',ready)
print(json.dumps(ready))
'''

if __name__=='__main__':
 compile(CODE,'stage-static-collision-v69','exec')
 c=connection('219.223.181.7',25118)
 try:result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(CODE),timeout=40))
 finally:c.close()
 (HERE/'STATIC_CLEARANCE_PIPELINE_START_V69.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 print(json.dumps(result,indent=2))
