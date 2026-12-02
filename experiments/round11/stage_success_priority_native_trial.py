"""Launch a full learned trial under the explicit revised QA termination rule."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/M0-H5-success-priority-native-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import hashlib,json,shutil,time
R=Path(%r);D=Path(%r);parent=R/'M0-H5-contact-consistent-native-v1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();read=lambda p:json.loads(Path(p).read_text())
assert not D.exists();D.mkdir();plan=read(parent/'plan.json');pkg=D/'package'
assert read(parent/'seed202610902/status.json')['phase']=='complete_diagnostic_attempt'
shutil.copytree(Path(plan['package']['path']),pkg)
old=plan['package']['path']
def relocate(v):
 if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
 if isinstance(v,list):return [relocate(x) for x in v]
 if isinstance(v,str) and v.startswith(old+'/'):return str(pkg)+v[len(old):]
 return v
plan=relocate(plan)
for name in ['checkpoint.pt','training-receipt.json','TEMPORAL_RGB_BINDING.json','VISUAL_GEOMETRY_BINDING.json','TRAINING_PROTOCOL.json']:
 if (parent/name).exists():shutil.copy2(parent/name,D/name)
for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json')]:plan[key]=dict(path=str(D/name),sha256=sha(D/name))
plan['executor_agreement_receipt']=str(D/'FIRST_EXECUTOR_AGREEMENT.json')
(D/'base-plan.json').write_text(json.dumps(plan,indent=2))
protocol=dict(schema='qawm-Task2-success-priority-QA-amendment-20261102-v1',created_epoch=time.time(),
 user_instruction='Penetration is acceptable as a recorded simulation diagnostic; prioritize complete main-model task success rate',
 native_QA_termination='Record every actual failed QA, continue the learned closed loop; never promote passed flags',
 model_architecture_or_physical_constraints_changed=False,native_simulator_physics_changed=False,
 success_endpoint_changed=False,endpoint_protocol=plan['endpoint_protocol'],fixed_decisions=300,
 camera_or_action_contract_failures_and_SDK_exceptions_still_fail=True,
 old_attempts_retained_and_not_reclassified=True,same_rule_required_for_all_future_Task2_methods_and_fitting_seeds=True,
 development_attempt_is_not_formal_full_teacher_SR=True,formal_SR=None)
(D/'SUCCESS_PRIORITY_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
print('prepared')
'''%(R,D)
 execute(c,'python3 -c '+shlex.quote(code),timeout=30)
 s.put(str(HERE/'success_priority_episode_runner.py'),D+'/package/episode_runner.py')
 s.put(str(HERE/'actual-H5-native-owner.py'),D+'/run_H5_native_development_owner.py')
 code=r'''from pathlib import Path
import hashlib,json,os,subprocess,time
D=Path(%r);P=Path(%r);pkg=D/'package';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=pkg/'episode_runner.py';compile(p.read_text(),str(p),'exec')
manifest=json.loads((pkg/'source-manifest.json').read_text());manifest['files']['episode_runner.py']=sha(p);(pkg/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10))
plan=json.loads((D/'base-plan.json').read_text())
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['native_QA_evaluation_amendment']=dict(path=str(D/'SUCCESS_PRIORITY_PROTOCOL.json'),sha256=sha(D/'SUCCESS_PRIORITY_PROTOCOL.json'))
plan['execution_scope']='Intermediate full-architecture M0 DEVELOPMENT, complete-task endpoint priority; native QA diagnostics do not terminate; no formal SR claim'
plan['CPU_training_overlap']=dict(development_only=True,formal_inference_benchmark_eligible=False)
(D/'plan.json').write_text(json.dumps(plan,indent=2));owner=D/'run_H5_native_development_owner.py';compile(owner.read_text(),str(owner),'exec')
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'exec "$QAWM_NATIVE_PYTHON" -u "'+str(owner)+'"'])
child=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=child.pid,root=str(D),plan_sha256=sha(D/'plan.json'),protocol_sha256=sha(D/'SUCCESS_PRIORITY_PROTOCOL.json'),
 original_actual_QA_flags_preserved=True,formal_Task2_SR=None,actual_checkpoint_world_updates=200,epoch=time.time())
(D/'DEPLOY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%(D,P)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
 (HERE/'SUCCESS_PRIORITY_NATIVE_V1_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
