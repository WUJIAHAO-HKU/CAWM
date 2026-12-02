"""Use the idle native GPU for the real A2 checkpoint, then its closed loop.

The integration grid is first measured on the same fixed TRAIN windows as M0.
This does not replace the complete H10 teacher or qualify a formal success rate.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/A2-H5-native-development-v1'

OWNER=r'''from pathlib import Path
import fcntl,hashlib,json,os,signal,subprocess,time,traceback
D=Path(__file__).resolve().parent;R=D.parent;C=D/'numerical'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
state=dict(phase='await_native_GPU_for_actual_A2_calibration',pid=os.getpid(),formal_SR=None,variant='A2')
def status(**v):state.update(v,epoch=time.time());save(D/'COORDINATOR.json',state)
def interrupt(*_):raise KeyboardInterrupt('Actual A2 development coordinator interrupted')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(28*3600)
child=None
try:
 plan=read(D/'plan.json');assert plan['variant']=='A2'
 assert sha(plan['checkpoint']['path'])=='df4dd34f9133afe926ff8c0597af9d226ee55ea80b09e1fe0dd7f86c49987ecd'
 status()
 with Path(plan['native_queue_lock']).open('a+') as lease:
  deadline=time.time()+3600
  while time.time()<deadline:
   if any(R.glob('matched-M0-transfer-v*/EXPORT.json')):
    status(phase='yielded_to_actual_completed_M0');raise SystemExit(0)
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   time.sleep(5)
  else:raise TimeoutError('Native GPU lease wait expired')
  child=subprocess.Popen([os.environ['QAWM_NATIVE_PYTHON'],'-u',str(C/'evaluate_predictor_substep_candidates.py')],
    stdout=(C/'evaluation.log').open('ab'),stderr=subprocess.STDOUT)
  status(phase='actual_A2_fixed_TRAIN_numerical_calibration',worker_pid=child.pid)
  rc=child.wait(timeout=1800);child=None
  result=read(C/'status.json') if (C/'status.json').exists() else {}
  if rc or result.get('phase')!='complete':raise RuntimeError('Actual A2 calibration failed; native actions not started')
  rows=result['results'];assert rows[0]['near_substep_s']==.0005
  assert rows[0]['all_fifteen_predicted_steps_valid'],'Original A2 fine-grid prediction failed'
  eligible=[r for r in rows[1:] if r.get('prediction_resolution_criteria_passed')]
  selected=min(eligible,key=lambda r:r['forecast_wall_s_including_shape_checks']) if eligible else rows[0]
  # The helper accepts the original500us grid as well as coarser candidates.
  plan['numerical_development']=dict(selected_coarse_substep_s=selected['near_substep_s'],fine_fallback_s=.0005,
   actual_A2_calibration=dict(path=str(C/'status.json'),sha256=sha(C/'status.json')),
   selected_candidate=selected,scope='Actual A2 H5 development numerical integration; not a formal result')
  plan['execution_scope']='Actual separately trained A2 H5 closed-loop development; same scene/reset/budget/score/observer as M0 v32'
  save(D/'plan.json',plan)
  save(D/'NUMERICAL_DECISION.json',dict(selected=selected,coarse_candidate_qualified=bool(eligible),formal_SR=None))
  deadline=time.time()+120
  while time.time()<deadline:
   if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
   time.sleep(2)
  else:raise RuntimeError('Actual A2 calibration CUDA context teardown pending')
 status(phase='actual_A2_native_closed_loop_starting',selected_substep_s=selected['near_substep_s'])
 child=subprocess.Popen([os.environ['QAWM_NATIVE_PYTHON'],'-u',str(D/'run_H5_native_development_owner.py')],
  stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT)
 status(phase='actual_A2_native_closed_loop_owner_running',native_owner_pid=child.pid)
 rc=child.wait(timeout=26*3600);child=None
 status(phase='actual_A2_development_completed',native_owner_returncode=rc,
  actual_native_status=read(D/'OWNER.json') if (D/'OWNER.json').exists() else None)
except BaseException as error:
 if not isinstance(error,SystemExit):status(phase='failed',error=repr(error),traceback=traceback.format_exc())
 raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
'''

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import hashlib,json,os,shutil
R=Path(%r);D=Path(%r);SRC=R/'registered-variant-native-factory-v2';TEMPLATE=R/'adaptive-predictor-H5-complete-v3-extended'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
if D.exists():raise RuntimeError('Preserve previous A2 run and calibration')
D.mkdir();shutil.copytree(SRC/'package',D/'package');C=D/'numerical';C.mkdir()
for name in ['checkpoint.pt','training-receipt.json','TRAINING_PROTOCOL.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:
 os.link(SRC/name,D/name) if name=='checkpoint.pt' else shutil.copy2(SRC/name,D/name)
def relocate(x):
 if isinstance(x,dict):return {k:relocate(v) for k,v in x.items()}
 if isinstance(x,list):return [relocate(v) for v in x]
 if isinstance(x,str) and x.startswith(str(SRC)+'/'):return str(D)+x[len(str(SRC)):]
 return x
plan=relocate(json.loads((SRC/'plan.json').read_text()))
assert plan['inference_backend']=='cudagraph' and plan['variant']=='A2'
save(D/'plan.json',plan)
shutil.copy2(R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/run_H5_native_development_owner.py',D/'run_H5_native_development_owner.py')
manifest=json.loads((TEMPLATE/'SOURCE_MANIFEST.json').read_text())
for name,digest in manifest['files'].items():
 assert sha(TEMPLATE/name)==digest,name
 shutil.copy2(TEMPLATE/name,C/name)
for name in ['variant_inference_factory_v2.py','pixel_likelihood_goal_plane_candidate.py','support_consistent_rgb_geometry_v1.py']:
 shutil.copy2(D/'package'/name,C/name)
worker=C/'evaluate_predictor_substep_candidates.py';text=worker.read_text()
old="            model=restore_full_model(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],\n                                     device='cuda:0',backend='cudagraph').eval()\n            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')"
assert text.count(old)==1
new="""            from variant_inference_factory_v2 import restore as restore_variant
            model,inventory=restore_variant(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],
                variant_helper_path=plan['ablation_helper']['path'],variant_helper_sha256=plan['ablation_helper']['sha256'],
                expected_variant='A2',device='cuda:0',backend='cudagraph')
            if inventory['neural_parameters']!=988136:raise RuntimeError('Actual A2 parameter inventory differs')
            from pixel_likelihood_goal_plane_candidate import install as pixel_goal
            from support_consistent_rgb_geometry_v1 import install as support_RGB
            pixel_goal(model);support_RGB(model)"""
text=text.replace(old,new,1).replace('full_architecture=True','actual_registered_variant="A2",neural_parameters=988136,full_architecture=False')
assert text.count('    r=ROOT.parent\n')==1
text=text.replace('    r=ROOT.parent\n','    r=ROOT.parent.parent\n',1)
compile(text,str(worker),'exec');worker.write_text(text)
manifest['parent_template_manifest_sha256']=sha(TEMPLATE/'SOURCE_MANIFEST.json')
for name in ['evaluate_predictor_substep_candidates.py','variant_inference_factory_v2.py','pixel_likelihood_goal_plane_candidate.py','support_consistent_rgb_geometry_v1.py']:manifest['files'][name]=sha(C/name)
save(C/'SOURCE_MANIFEST.json',manifest)
for name in ['dataset-manifest.json','labels-manifest.json']:shutil.copy2(TEMPLATE/name,C/name)
(C/'data').symlink_to(TEMPLATE/'data',target_is_directory=True);os.link(D/'checkpoint.pt',C/'checkpoint.pt')
save(C/'calibration-plan.json',plan)
binding=json.loads((TEMPLATE/'BINDINGS.json').read_text())
for key,value in binding['inputs'].items():
 path=value['path']
 if path.startswith(str(TEMPLATE)+'/'):path=str(C)+path[len(str(TEMPLATE)):]
 if key=='plan':path=str(C/'calibration-plan.json')
 value.update(path=path,sha256=sha(path))
 if key=='checkpoint.pt':value['source']='Actual independently trained A2 H5 checkpoint,988136 parameters,200 joint updates'
binding['integration_candidates_s']=[.0005,.002,.005,.01]
binding['actual_variant']='A2';binding['scope']='Same3 fixed TRAIN windows/criteria; actual A2 weights and current RGB geometry'
save(C/'BINDINGS.json',binding)
print(json.dumps(dict(root=str(D),A2_checkpoint=bind(D/'checkpoint.pt'),plan_sha256=sha(D/'plan.json'))))
'''%(R,D)
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
        compile(OWNER,'coordinate_A2_native.py','exec')
        with s.open(D+'/coordinate_A2_native.py','w') as f:f.write(OWNER)
        launch=r'''from pathlib import Path
import subprocess,json,os
D=Path(%r);P=%r
command='cd '+P+' && source scripts/local_runtime.sh && source scripts/activate_graphics.sh && export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}" && export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src" CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python" && exec "$QAWM_NATIVE_PYTHON" -u '+str(D/'coordinate_A2_native.py')
p=subprocess.Popen(['bash','-c',command],stdout=(D/'coordinator.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%(D,P)
        result.update(json.loads(execute(c,'python3 -c '+shlex.quote(launch),timeout=30)))
        (HERE/'ACTUAL_A2_NATIVE_DEVELOPMENT_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
