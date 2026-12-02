"""Queue a paired full-model AR1-MPPI development attempt.

The IID development pilot gets a declared32-control comparison allowance;
an interrupted prefix is retained as resource-limited, never scored as formal
success/failure. The successor starts from a fresh identical development reset.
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
OLD=R+'/intermediate-M0-H5-complete-native-v24-temporal-RGB'
D=R+'/intermediate-M0-H5-complete-native-v25-AR1-MPPI'
QUAL=R+'/correlated-MPPI-candidate-v1'

OWNER=r'''from pathlib import Path
import fcntl,json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
OLD=R/'intermediate-M0-H5-complete-native-v24-temporal-RGB'
configuration=json.loads((ROOT/'plan.json').read_text());child=None
state=dict(phase='waiting_actual_paired_development_prefix',pid=os.getpid(),formal_SR=None,
    comparison_control_budget=32,scope='Development optimizer comparison; full model unchanged')
def save(**v):
 state.update(v,epoch=time.time());(ROOT/'OWNER.json').write_text(json.dumps(state,indent=2))
def args(pid):
 if not pid:return []
 try:return [v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
 except (FileNotFoundError,ProcessLookupError,PermissionError):return []
def owned(pid,root):return any(str(root) in arg for arg in args(pid))
def final_teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))
def interrupt(*_):raise KeyboardInterrupt('Bounded paired native development comparison')
signal.signal(signal.SIGTERM,interrupt);signal.signal(signal.SIGALRM,interrupt);signal.alarm(30*3600)
try:
 deadline=time.time()+6*3600
 while time.time()<deadline:
  if final_teacher_ready():save(phase='skipped_actual_completed_teacher_priority');raise SystemExit(0)
  prior=json.loads((OLD/'OWNER.json').read_text())
  worker=prior.get('worker_pid');coordinator=prior.get('pid')
  status_path=OLD/'seed202610902/status.json'
  status=json.loads(status_path.read_text()) if status_path.exists() else {}
  if not owned(worker,OLD) and not owned(coordinator,OLD):break
  if status.get('executed_controls',0)>=32 and owned(worker,OLD):
   receipt=dict(reason='Declared development optimizer-comparison resource budget; not a formal trial endpoint',
     epoch=time.time(),actual_completed_controls=status['executed_controls'],actual_worker_pid=worker,
     actual_worker_command=args(worker),full_native_status=status,
     source_and_recordings_preserved=True,formal_SR=None,
     successor='Fresh paired reset with the same H5 milestone, RGB estimator and numerical model; AR1 proposal only')
   (OLD/'PAIRED_DEVELOPMENT_RESOURCE_CUTOFF.json').write_text(json.dumps(receipt,indent=2))
   save(phase='ending_owned_IID_development_prefix_for_optimizer_comparison',previous_worker=worker,
     actual_previous_completed_controls=status['executed_controls'])
   os.kill(worker,signal.SIGINT)
   end=time.time()+40
   while time.time()<end and owned(worker,OLD):time.sleep(1)
   if owned(worker,OLD):
    os.kill(worker,signal.SIGTERM)
    end=time.time()+30
    while time.time()<end and owned(worker,OLD):time.sleep(1)
   if owned(worker,OLD):raise RuntimeError('Owned IID worker did not exit; do not launch a competing package')
   # The original owner records actual teardown and retains its own status.
  save(previous_worker_live=owned(worker,OLD),previous_owner_live=owned(coordinator,OLD),
       actual_previous_completed_controls=status.get('executed_controls'))
  time.sleep(5)
 else:raise TimeoutError('Paired development predecessor did not reach its bounded comparison point')
 with open(configuration['native_queue_lock'],'a+') as lease:
  deadline=time.time()+1800
  while time.time()<deadline:
   if final_teacher_ready():save(phase='skipped_actual_completed_teacher_priority');raise SystemExit(0)
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if not apps.strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   save(phase='waiting_exclusive_native_GPU');time.sleep(5)
  else:raise TimeoutError('Native GPU wait exceeded development bound')
  output=ROOT/'seed202610902'
  command=[os.environ['QAWM_NATIVE_PYTHON'],'-u',str(ROOT/'package/run_diagnostic_native.py'),
      '--plan',str(ROOT/'plan.json'),'--output',str(output),'--seed','202610902','--execute']
  child=subprocess.Popen(command,env=dict(os.environ,QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno())),
      pass_fds=(lease.fileno(),),stdout=(ROOT/'native.log').open('ab'),stderr=subprocess.STDOUT)
  save(phase='full_model_AR1_MPPI_native_closed_loop_running',worker_pid=child.pid,output=str(output))
  deadline=time.time()+24*3600
  while child.poll() is None and time.time()<deadline:
   if final_teacher_ready():
    save(phase='yielding_native_GPU_to_actual_completed_teacher',partial_attempt_retained=True)
    child.send_signal(signal.SIGINT)
    try:child.wait(timeout=30)
    except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=30)
    break
   time.sleep(5)
  if child.poll() is None:raise TimeoutError('Bounded AR1 native attempt expired')
  actual=json.loads((output/'status.json').read_text()) if (output/'status.json').exists() else None
  save(phase='AR1_native_development_exited',worker_returncode=child.returncode,actual_result=actual)
except BaseException as error:
 save(phase='owner_stopped',error=repr(error));raise
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
'''


def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        probability=read(s,QUAL+'/PROBABILITY_TESTS.json')
        loop=read(s,QUAL+'/LOOP_EQUIVALENCE_TESTS.json')
        assert probability['phase']=='passed_full_rank_AR1_covariance_and_explicit_density_checks'
        assert loop['phase']=='passed_original_full_loop_rho_zero_and_warm_start_equivalence'
        raw=s.open(QUAL+'/correlated_mppi_candidate.py','rb').read()
        assert hashlib.sha256(raw).hexdigest()==probability['source_sha256']
        try:s.stat(D)
        except IOError:mkdir(s,D)
        else:raise RuntimeError('Preserve existing paired optimizer development run')
        code=r'''from pathlib import Path
import hashlib,json,shutil
OLD=Path(%r);D=Path(%r);QUAL=Path(%r)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
plan=json.loads((OLD/'plan.json').read_text())
assert plan['intermediate_training_export']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
shutil.copytree(OLD/'package',D/'package')
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','NUMERICAL_DEVELOPMENT_BINDING.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json']:
 shutil.copy2(OLD/name,D/name)
package=D/'package';name='correlated_mppi_candidate.py';shutil.copy2(QUAL/name,package/name)
policy=package/'diagnostic_policy.py';text=policy.read_text()
anchor='        from return_scale_mppi import install as install_return_scaling'
assert text.count(anchor)==1
text=text.replace(anchor,'        from correlated_mppi_candidate import install as install_correlated_proposal\n        self._correlated_proposal=install_correlated_proposal(self.planner,rho=.8)\n'+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files'][name]=sha(package/name);manifest['files'][policy.name]=sha(policy)
save(package/'source-manifest.json',manifest)
plan.update(package=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
 development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
 diagnostic_execution_receipt=bind(policy),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),
 optimizer_proposal=dict(type='stationary full-rank AR1 Gaussian',rho=.8,
  same_marginal_std=.35,candidates=16,control_dimensions=5,source=bind(package/name),
  probability_checks=bind(QUAL/'PROBABILITY_TESTS.json'),original_loop_equivalence=bind(QUAL/'LOOP_EQUIVALENCE_TESTS.json'),
  matching_covariance_importance_correction=True,task_direction_or_action_templates=False),
 paired_development_comparison=dict(predecessor=str(OLD),same_checkpoint=True,same_reset_seed=202610902,
  same_RGB_tracking=True,same_numerical_solver=True,predecessor_comparison_controls=32,
  partial_predecessor_never_formal_SR=True),
 execution_scope='Full H5-complete neural model DEVELOPMENT; only MPPI proposal covariance/corresponding likelihood correction change',
 formal_SR_authorized=False,formal_qualification=False)
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='paired_AR1_native_development_prepared',plan=bind(D/'plan.json'),
 full_architecture=True,logical_parameters=1098888,formal_SR=None,actual_first_input_executor_check_required=True))
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'),full_architecture=True)))
'''%(OLD,D,QUAL)
        staged=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=60))
        compile(OWNER,'run_correlated_native_owner.py','exec')
        with s.open(D+'/run_correlated_native_owner.py','w') as out:out.write(OWNER)
        launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
            'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
            'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
            'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
            'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
            'exec "$QAWM_NATIVE_PYTHON" -u '+shlex.quote(D+'/run_correlated_native_owner.py')])
        code="import pathlib,subprocess,json,time;D=pathlib.Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),phase='waiting_paired_development_predecessor');(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch)
        deployed=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        deployed['staging']=staged
        (HERE/'CORRELATED_NATIVE_V25_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')
        print(json.dumps(deployed))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
