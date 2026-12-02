"""Use a frozen, actual full-architecture H5 snapshot for native development.

The final-teacher watcher and formal training/QAT remain untouched. This pilot
is explicitly intermediate and yields the GPU when the final teacher arrives.
"""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/adaptive-predictor-H5-complete-v2-r2'
D=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB'
OLD=R+'/intermediate-M0-native-v19-exact-projection'


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        goal_root=R+'/pixel-goal-plane-candidate-v1'
        goal_tests=read(s,goal_root+'/GEOMETRY_TESTS.json')
        if goal_tests.get('phase')!='passed_geometric_roundtrip_and_incompatible_views_rejection':
            raise RuntimeError('Image metric solver requires its actual geometric qualification')
        goal_raw=s.open(goal_root+'/pixel_likelihood_goal_plane_candidate.py').read()
        if hashlib.sha256(goal_raw).hexdigest()!=goal_tests['source_sha256']:
            raise RuntimeError('Qualified goal-plane solver changed')
        result=read(s,S+'/status.json')
        if result.get('phase') not in ('complete','failed'):raise RuntimeError('Wait for actual numerical qualification terminal state')
        valid=[v for v in result.get('results',[]) if v.get('prediction_resolution_criteria_passed')]
        baseline=result.get('results',[{}])[0] if result.get('results') else {}
        valid=valid or [dict(near_substep_s=.0005,forecast_wall_s_including_shape_checks=float('inf'),scope='Original declared fine solver, no coarse admission')]
        fastest=min(valid,key=lambda v:v['forecast_wall_s_including_shape_checks'])
        try:s.stat(D)
        except IOError:pass
        else:raise RuntimeError('Preserve an existing native development trial')
        mkdir(s,D)
        output_io=(HERE/'native_output_io.py').read_bytes()
        compile(output_io,'native_output_io.py','exec')
        with s.open(D+'/native_output_io.py','wb') as stream:stream.write(output_io)
        agreement=(HERE/'first_plan_executor_agreement_memory_safe.py').read_bytes()
        compile(agreement,'first_plan_executor_agreement_memory_safe.py','exec')
        with s.open(D+'/first_plan_executor_agreement_memory_safe.py','wb') as stream:stream.write(agreement)
        qualification=dict(scope='intermediate_full_architecture_native_development_only',
            prediction_result=dict(path=S+'/status.json',sha256=hashlib.sha256(s.open(S+'/status.json').read()).hexdigest()),
            selected_coarse_substep_s=fastest['near_substep_s'],fine_fallback_s=.0005,
            candidate=fastest,selection_uses_only_TRAIN_numerical_calibration=True,
            formal_training_QAT_or_final_evaluation_admitted=False)
        with s.open(D+'/NUMERICAL_DEVELOPMENT_BINDING.json','w') as stream:stream.write(json.dumps(qualification,indent=2))
        goal_binding=dict(path=goal_root+'/pixel_likelihood_goal_plane_candidate.py',sha256=goal_tests['source_sha256'],
            actual_geometric_tests=dict(path=goal_root+'/GEOMETRY_TESTS.json',sha256=hashlib.sha256(s.open(goal_root+'/GEOMETRY_TESTS.json').read()).hexdigest()),
            public_RGB_replay=dict(path=goal_root+'/RESULT.json',sha256=hashlib.sha256(s.open(goal_root+'/RESULT.json').read()).hexdigest()),
            all_visible_views_and_original3px_limits_retained=True,scope='Image likelihood estimator correction; no new pose input or neural module removed')
        with s.open(D+'/VISUAL_GEOMETRY_BINDING.json','w') as stream:stream.write(json.dumps(goal_binding,indent=2))
        bind=r'''from pathlib import Path
import hashlib,json,shutil,torch
R=Path(%r);S=Path(%r);D=Path(%r);OLD=Path(%r)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def binding(p):return dict(path=str(p),sha256=sha(p))
q=json.loads((D/'NUMERICAL_DEVELOPMENT_BINDING.json').read_text())
if sha(q['prediction_result']['path'])!=q['prediction_result']['sha256']:raise RuntimeError('Actual numerical result changed')
x=torch.load(S/'checkpoint.pt',map_location='cpu',weights_only=True)
updates=x['resume']['phase_updates']
if updates!=dict(grounding=5000,H1=100,H5=100,H10=0):raise RuntimeError('Use the exact snapshot qualified in the numerical experiment')
if x['training_protocol'].get('variant_id','M0')!='M0':raise RuntimeError('Complete M0 architecture required')
world=int(x['state_dict']['world_optimizer_steps'])
if world!=sum(updates[k] for k in ['H1','H5','H10']):raise RuntimeError('Actual world counters differ')
save(D/'TRAINING_PROTOCOL.json',x['training_protocol'])
receipt=dict(scope='intermediate_full_architecture_native_development',world_optimizer_steps=world,
    phase_updates=updates,logical_parameters=1098888,checkpoint_sha256=sha(S/'checkpoint.pt'),
    global_qualification_flags={name:bool(x['state_dict'][name]) for name in ['scene_qualified','target_marker_qualified','orientation_qualified']},
    training_complete=False,formal_task_success_claimed=False,checkpoint_selected_before_native_outcomes=True)
save(D/'training-receipt.json',receipt)
plan=json.loads((OLD/'plan.json').read_text());package=D/'package'
shutil.copytree(OLD/'package',package)
manifest=json.loads((package/'source-manifest.json').read_text())
for name in ['predictor_substep_candidate.py','adaptive_predictor_substep_candidate.py']:
 shutil.copy2(S/name,package/name);manifest['files'][name]=sha(package/name)
geometry=json.loads((D/'VISUAL_GEOMETRY_BINDING.json').read_text())
if sha(geometry['path'])!=geometry['sha256']:raise RuntimeError('Actual image metric solver changed')
name='pixel_likelihood_goal_plane_candidate.py';shutil.copy2(geometry['path'],package/name);manifest['files'][name]=sha(package/name)
name='native_output_io.py';shutil.copy2(D/name,package/name);manifest['files'][name]=sha(package/name)
name='first_plan_executor_agreement_memory_safe.py';shutil.copy2(D/name,package/name);manifest['files'][name]=sha(package/name)
tracking_root=R/'temporal-RGB-geometry-candidate-v2'
tracking_tests=json.loads((tracking_root/'MEASUREMENT_TESTS.json').read_text())
tracking_replay=json.loads((tracking_root/'RESULT.json').read_text())
assert tracking_tests['phase']=='passed_measured_translation_and_missing_evidence_checks'
assert tracking_replay['phase']=='complete' and tracking_replay['fresh_valid_frames']==tracking_replay['frames']==18
assert tracking_replay['checkpoint_sha256']==sha(S/'checkpoint.pt')
assert sha(tracking_root/'temporal_rgb_keypoint_candidate.py')==tracking_tests['source_sha256']==tracking_replay['source_sha256']
name='temporal_rgb_keypoint_candidate.py';shutil.copy2(tracking_root/name,package/name);manifest['files'][name]=sha(package/name)
save(D/'TEMPORAL_RGB_BINDING.json',dict(source=binding(package/name),measurement_checks=binding(tracking_root/'MEASUREMENT_TESTS.json'),
    retained_development_replay=binding(tracking_root/'RESULT.json'),new_training_updates=0,formal_admitted=False,
    measurement_source='Current RGB optical flow or current CNN pixel; both cameras and all stereo gates retained'))

entry=package/'run_diagnostic_native.py';entry_text=entry.read_text()
token='from pathlib import Path';assert entry_text.count(token)==1
entry_text=entry_text.replace(token,token+'\nfrom native_output_io import install as install_output_io\ninstall_output_io(Path(__file__).resolve().parent.parent)',1)
compile(entry_text,str(entry),'exec');entry.write_text(entry_text);manifest['files'][entry.name]=sha(entry)
policy=package/'diagnostic_policy.py';text=policy.read_text()
token='from first_plan_executor_agreement import install';assert text.count(token)==1
text=text.replace(token,'from first_plan_executor_agreement_memory_safe import install',1)
old="r.get('world_optimizer_steps')!=100";assert text.count(old)==1
text=text.replace(old,"r.get('world_optimizer_steps')!="+str(world),1)
old="actual_model_counters={'world_optimizer_steps':100}";assert text.count(old)==1
text=text.replace(old,"actual_model_counters={'world_optimizer_steps':"+str(world)+"}",1)
anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)';assert text.count(anchor)==1
text=text.replace(anchor,"        from temporal_rgb_keypoint_candidate import install as temporal_RGB\n        self._temporal_RGB_tracker=temporal_RGB(self.model)\n"+anchor,1)
text=text.replace(anchor,"        from pixel_likelihood_goal_plane_candidate import install as pixel_goal\n        self._pixel_goal_estimator=pixel_goal(self.model)\n        from adaptive_predictor_substep_candidate import install as adaptive_numerics\n        self._adaptive_integration=adaptive_numerics(self.model.physics,plan['numerical_development']['selected_coarse_substep_s'])\n"+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
text=text.replace(anchor,"        record['adaptive_integration']=executor_copy.deepcopy(self._adaptive_integration)\n"+anchor,1)
# The recorder runs outside __init__; use the locally imported standard copy.
text=text.replace("record['adaptive_integration']=executor_copy.deepcopy(self._adaptive_integration)","record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)")
text=text.replace("        record['physics_optimization']=dict(self._optimization_counters)","        record['temporal_RGB_measurement']=__import__('copy').deepcopy(self._temporal_RGB_tracker.records[-1:])\n        record['physics_optimization']=dict(self._optimization_counters)",1)
compile(text,str(policy),'exec');policy.write_text(text);manifest['files']['diagnostic_policy.py']=sha(policy)
save(package/'source-manifest.json',manifest)
normal=R/'normal-projection-graph-candidate-v6-import-context/source'
plan.update(checkpoint=binding(S/'checkpoint.pt'),training_protocol=binding(D/'TRAINING_PROTOCOL.json'),
    frozen_training_receipt=binding(D/'training-receipt.json'),
    package=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
    development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
    diagnostic_execution_receipt=binding(policy),
    normal_projection_graph_source=dict(path=str(normal),manifest=binding(normal/'SOURCE_MANIFEST.json')),
    physics_execution_adapter=binding(normal/'normal_projection_graph_candidate.py'),
    numerical_development=q,visual_geometry_adapter=geometry,temporal_RGB_geometry_binding=binding(D/'TEMPORAL_RGB_BINDING.json'),output_io_adapter=binding(package/'native_output_io.py'),executor_agreement_memory_adapter=binding(package/'first_plan_executor_agreement_memory_safe.py'),training_scope='Frozen H5-progress complete architecture DEVELOPMENT:5000 grounding,100 H1,100 H5,0 H10',
    intermediate_training_export=dict(checkpoint_sha256=sha(S/'checkpoint.pt'),phase_updates=updates,full_training_curriculum_completed=False),
    intermediate_checkpoint=True,full_training_curriculum_completed=False,formal_SR_authorized=False,formal_qualification=False,
    executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
    execution_scope='Actual intermediate full model, adaptive numerical DEVELOPMENT; no formal success/latency claim')
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='intermediate_H5_native_development_ready',checkpoint_sha256=sha(S/'checkpoint.pt'),
    actual_phase_updates=updates,plan_sha256=sha(D/'plan.json'),first_actual_input_executor_check_required=True,
    full_architecture=True,formal_SR=None,final_teacher_preempts_this_pilot=True))
print(json.dumps(dict(root=str(D),world_optimizer_steps=world,phase_updates=updates,coarse_substep_s=q['selected_coarse_substep_s'])))
''' % (R,S,D,OLD)
        setup=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= '+P+'/envs/isaac-glibc235/bin/python -c '+shlex.quote(bind),timeout=90))
        owner=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
plan=ROOT/'plan.json';configuration=json.loads(plan.read_text())
state=dict(phase='waiting_native_GPU',pid=os.getpid(),formal_SR=None,intermediate_checkpoint=True)
def save(**v):
 state.update(v,epoch=time.time());(ROOT/'OWNER.json').write_text(json.dumps(state,indent=2))
def final_teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))
def interrupt(*_):raise KeyboardInterrupt('Bounded intermediate H5 native pilot interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(26*3600)
child=None
try:
 with open(configuration['native_queue_lock'],'a+') as lease:
  deadline=time.time()+3600
  while time.time()<deadline:
   if final_teacher_ready():save(phase='skipped_final_teacher_has_priority');raise SystemExit(0)
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if not apps.strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   save();time.sleep(5)
  else:raise TimeoutError('Intermediate pilot idle-GPU wait expired')
  output=ROOT/'seed202610902'
  command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(Path(configuration['development_source']['path'])/'run_diagnostic_native.py'),
      '--plan',str(plan),'--output',str(output),'--seed','202610902','--execute']
  child=subprocess.Popen(command,env=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno())),
      pass_fds=(lease.fileno(),),stdout=(ROOT/'native.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='intermediate_H5_native_closed_loop_running',worker_pid=child.pid,output=str(output))
  deadline=time.time()+24*3600
  while child.poll() is None and time.time()<deadline:
   if final_teacher_ready():
    save(phase='yielding_native_GPU_to_actual_completed_M0',intermediate_partial_attempt_retained=True)
    child.send_signal(signal.SIGINT)
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
    break
   time.sleep(5)
  if child.poll() is None:raise TimeoutError('Intermediate native pilot wall bound reached')
  result=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else None
  save(phase='intermediate_native_pilot_exited',worker_returncode=child.returncode,actual_result=result)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
'''
        compile(owner,'run_H5_native_development_owner.py','exec')
        with s.open(D+'/run_H5_native_development_owner.py','w') as stream:stream.write(owner)
        launcher='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
            'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
            'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
            'exec "$QAWM_NATIVE_PYTHON" -u '+shlex.quote(D+'/run_H5_native_development_owner.py')])
        code='''import json,pathlib,subprocess,time
D=pathlib.Path(%r)
p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if p.poll() is not None:raise RuntimeError('Intermediate native owner exited at launch')
value=dict(phase='intermediate_H5_native_owner_started',pid=p.pid,root=str(D),epoch=time.time(),formal_SR=None)
(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
''' % (D,launcher)
        deployment=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        deployment['binding']=setup
        (HERE/'H5_COMPLETE_TEMPORAL_NATIVE_V24_DEPLOY.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8')
        print(json.dumps(deployment))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
