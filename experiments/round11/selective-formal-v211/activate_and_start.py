"""User-requested runtime switch, preserving every prior trial artifact."""
from pathlib import Path
import hashlib,json,os,signal,sys,time,traceback
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'selective-formal-v211';J=S/'jobs/M0-frozen-current-v211-final_test-H10'
OLD_JOB=S/'jobs/M0-frozen-current-v205-final_test-H10'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 q=p.with_suffix('.switch-pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def immutable(p,v):
 if p.exists():assert read(p)==v,str(p)
 else:save(p,v)
def state(**v):save(D/'ACTIVATION_STATUS.json',dict(v,pid=os.getpid(),epoch=time.time()))
def proc(pid):
 try:
  p=Path('/proc')/str(pid);parts=(p/'stat').read_text().rsplit(')',1)[1].split()
  return dict(command=(p/'cmdline').read_text().replace(chr(0),' '),state=parts[0],start=parts[19])
 except FileNotFoundError:return None
def alarm(*_):raise TimeoutError('Bounded user runtime switch ended')

def main():
 if (D/'ACTIVATED.json').exists():print(json.dumps(read(D/'ACTIVATED.json')));return
 signal.signal(signal.SIGALRM,alarm);signal.signal(signal.SIGTERM,alarm);signal.alarm(240)
 prepared=read(D/'PREPARED.json');plan=read(J/'plan.json');P=Path(plan['package']['path'])
 assert prepared['plan']['sha256']==sha(J/'plan.json')
 assert prepared['package']['sha256']==sha(P/'source-manifest.json')
 assert sha(J/'checkpoint.pt')==plan['checkpoint']['sha256']=='e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8'
 sys.path.insert(0,str(P));from diagnostic_policy import verify_source,diagnostic_execution_receipt
 from native_output_io import install as recover_output
 recover_output(S);verify_source(plan['package']);diagnostic_execution_receipt(plan)
 assert plan['selective_refinement_v211']['enabled'] is True
 previous_required=read(S/'REQUIRED_PHYSICS_PROFILE.json');previous_active=read(S/'ACTIVE_EVALUATION_FAMILY.json')
 assert previous_required['package']['sha256']=='b4032a695433b45025a1bb1e972d8ea97f241e50a1d7cad709d21199dfcfd55e'
 assert previous_active['formal_job_names']=={'M0':OLD_JOB.name}
 immutable(D/'PREVIOUS_REQUIRED_PHYSICS_PROFILE.json',previous_required)
 immutable(D/'PREVIOUS_ACTIVE_EVALUATION_FAMILY.json',previous_active)
 status=read(S/'EVALUATION_STATUS.json');pid=status.get('worker_pid') if status.get('job')==OLD_JOB.name else None
 before=proc(pid) if pid else None
 cancellation=dict(schema='qawm-user-runtime-switch-v211',epoch=time.time(),
  reason='User explicitly requested selective integration in formal evaluation and to start it now.',
  previous_job=str(OLD_JOB),next_job=str(J),worker_pid=pid,
  pre_switch_process=before,pre_switch_status=status.get('current'),
  policy='Preserve all raw observations/actions and completed outcomes. An unfinished user-cancelled attempt is not a completed task-SR result. Separate version results; no task failures are removed.',
  checkpoint_unchanged=True,training_resumed=False)
 immutable(D/'SWITCH_REQUEST.json',cancellation)
 immutable(OLD_JOB/'USER_REQUESTED_RUNTIME_SWITCH_V211.json',cancellation)
 immutable(OLD_JOB/'DEVELOPMENT_SUPERSEDED.json',dict(reason='User-requested runtime switch, not checkpoint or task-outcome selection',replacement_job=str(J),request=str(D/'SWITCH_REQUEST.json')))
 if before and before['state']!='Z':
  assert str(OLD_JOB/'plan.json') in before['command'] and 'run_diagnostic_native.py' in before['command'],before
  assert 'seed' in before['command']
  state(phase='finishing_user_cancelled_old_trial',old_worker_pid=pid)
  os.kill(pid,signal.SIGINT)
  deadline=time.monotonic()+90
  while time.monotonic()<deadline:
   current=proc(pid)
   if not current or current['state']=='Z':break
   assert current['start']==before['start'],'PID was reused'
   time.sleep(.5)
  else:
   current=proc(pid)
   assert current and current['start']==before['start'] and str(OLD_JOB/'plan.json') in current['command']
   os.kill(pid,signal.SIGTERM)
   deadline=time.monotonic()+30
   while time.monotonic()<deadline:
    current=proc(pid)
    if not current or current['state']=='Z':break
    time.sleep(.5)
   else:raise RuntimeError('Owned old worker did not exit; no other process stopped')
  immutable(D/'OLD_WORKER_EXIT.json',dict(pid=pid,epoch=time.time(),owned_worker_only=True,raw_results_preserved=True))
 # Keep original owner and shared GPU lease. It will start the new immutable
 # package once the old SDK has released its device resources.
 immutable(D/'EVALUATION_AMENDMENT.json',dict(
  user_request=cancellation['reason'],deployment_contract=str(D/'DEPLOYMENT_CONTRACT.json'),
  old_trial_record=str(OLD_JOB),same_registered32_seeds=True,
  checkpoint=plan['checkpoint'],source=plan['package'],selective_fine_enabled=True,
  training_and_QAT_paused=True,success_rule_unchanged=True,
  first_reset_has_prior_incomplete_attempts=True,old_and_new_SR_not_pooled=True,
  known_rejected_only_diagnostic_difference_retained=True,established_speedup=False))
 save(S/'ACTIVE_EVALUATION_FAMILY.json',dict(previous_active,
  formal_job_names={'M0':J.name},runtime_repair_amendment=str(D/'EVALUATION_AMENDMENT.json'),selective_fine_enabled=True))
 save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=plan['package'],epoch=time.time(),
  reason='User explicitly enabled selective fine integration; frozen full520 model and original task rules'))
 result=dict(phase='selective_evaluation_activated',job=str(J),package=plan['package'],
  checkpoint=plan['checkpoint'],selective_fine_enabled=True,training_resumed=False,epoch=time.time())
 immutable(D/'ACTIVATED.json',result);state(**result);print(json.dumps(result))

if __name__=='__main__':
 try:main()
 except BaseException as error:state(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
