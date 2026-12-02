"""Queue complete learned grasp/place recording behind the running trial."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/M0-H5-full-task-recording-native-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 code=r'''from pathlib import Path
import json,shutil
R=Path(%r);D=Path(%r);parent=R/'M0-H5-success-priority-native-v1'
assert not D.exists();D.mkdir();plan=json.loads((parent/'plan.json').read_text());pkg=D/'package';old=plan['package']['path']
shutil.copytree(old,pkg)
def relocate(v):
 if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
 if isinstance(v,list):return [relocate(x) for x in v]
 if isinstance(v,str) and v.startswith(old+'/'):return str(pkg)+v[len(old):]
 return v
plan=relocate(plan);plan['executor_agreement_receipt']=str(D/'FIRST_EXECUTOR_AGREEMENT.json')
(D/'base-plan.json').write_text(json.dumps(plan,indent=2))
owner=(parent/'run_H5_native_development_owner.py').read_text().replace('seed202610902','seed202610901').replace("'202610902'","'202610901'")
owner=owner.replace('deadline=time.time()+3600','deadline=time.time()+24*3600')
compile(owner,'run_full_task_recording_owner.py','exec');(D/'run_full_task_recording_owner.py').write_text(owner)
print('prepared')
'''%(R,D)
 execute(c,'python3 -c '+shlex.quote(code),timeout=30)
 s.put(str(HERE/'full_task_rgb_recording.py'),D+'/package/full_task_rgb_recording.py')
 code=r'''from pathlib import Path
import hashlib,json,subprocess,time
D=Path(%r);P=Path(%r);pkg=D/'package';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
driver=pkg/'run_diagnostic_native.py';text=driver.read_text()
anchor='        real_step=bridge.step';assert text.count(anchor)==1
text=text.replace(anchor,"        from full_task_rgb_recording import install as full_task_recording\n        bridge._full_task_recording=full_task_recording(bridge,out/'full-task-recording',decisions=300)\n"+anchor,1)
anchor='        record=run_episode(bridge,package,evaluator,seed=a.seed,decisions=300)';assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n        bridge._full_task_recording['finalize'](record)",1)
compile(text,str(driver),'exec');driver.write_text(text)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['full_task_rgb_recording.py','run_diagnostic_native.py']:manifest['files'][name]=sha(pkg/name)
(pkg/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10))
plan=json.loads((D/'base-plan.json').read_text())
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['full_task_recording']=dict(source=dict(path=str(pkg/'full_task_rgb_recording.py'),sha256=sha(pkg/'full_task_rgb_recording.py')),
 controls=300,expected_RGB_frames=301,cameras=['global','wrist'],original_frames_only=True,
 scope='Complete actual development task attempts; frozen TRAIN data and final test groups are not relabelled',
 success_claim_requires_actual_endpoint=True,local_exploration_fragments_are_auxiliary_data_only=True)
(D/'plan.json').write_text(json.dumps(plan,indent=2))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'exec "$QAWM_NATIVE_PYTHON" -u "'+str(D/'run_full_task_recording_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=p.pid,root=str(D),plan_sha256=sha(D/'plan.json'),episode_seed=202610901,
 complete_task_controls=300,expected_RGB_frames=301,current_active_trial_interrupted=False,
 actual_task_success_not_yet_established=True,formal_Task2_SR=None,epoch=time.time())
(D/'DEPLOY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%(D,P)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(HERE/'FULL_TASK_RECORDING_NATIVE_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
