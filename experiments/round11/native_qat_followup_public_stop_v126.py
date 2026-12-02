"""Continue matched precision SR after the registered float comparison ends."""
from pathlib import Path
import hashlib,json,os,subprocess,time,traceback

S=Path(__file__).resolve().parent
FLOAT_JOBS=[]
QUANT_JOBS=['M0-'+r+'-'+p+'-H10' for r in ['PTQ','QAT-ordinary','QAT-contact'] for p in ['FP16','W8A8']]

def read(p):return json.loads(Path(p).read_text())
def save(**v):
 v.update(pid=os.getpid(),epoch=time.time());p=S/'QAT_FOLLOWUP_STATUS_V93.pending';p.write_text(json.dumps(v,indent=2)+'\n');p.replace(S/'QAT_FOLLOWUP_STATUS_V93.json')
def live(pid,token):
 p=Path('/proc')/str(pid)/'cmdline'
 return bool(p.exists() and token.encode() in p.read_bytes())
def complete(tag):
 J=S/'jobs'/tag;p=J/'plan.json'
 if not p.exists():return False
 plan=read(p)
 if len(plan['episode_seeds'])!=32:return False
 return all((J/('seed'+str(seed))/'PAIRED_ATTEMPT.json').exists() for seed in plan['episode_seeds'])

if __name__=='__main__':
 deadline=time.time()+30*86400;child=None
 while time.time()<deadline:
  try:
   FLOAT_JOBS=list(read(S/'ACTIVE_EVALUATION_FAMILY.json')['formal_job_names'].values())
   if not all(complete(tag) for tag in FLOAT_JOBS):
    save(phase='waiting_registered_float_and_ablation_comparison',completed_float_jobs=[tag for tag in FLOAT_JOBS if complete(tag)],
     main_success_rate_requirement_not_waived=True,formal_QAT_SR=None);time.sleep(30);continue
   if not all((S/'jobs'/tag/'plan.json').exists() for tag in QUANT_JOBS):
    save(phase='waiting_completed_QAT_PTQ_exports_and_all_six_plans',formal_QAT_SR=None);time.sleep(30);continue
   if all(complete(tag) for tag in QUANT_JOBS):
    results=[]
    for tag in QUANT_JOBS:
     plan=read(S/'jobs'/tag/'plan.json');rows=[read(S/'jobs'/tag/('seed'+str(seed))/'PAIRED_ATTEMPT.json') for seed in plan['episode_seeds']]
     count=sum(r.get('success') is True for r in rows)
     results.append(dict(deployment_id=tag,quantization=plan['quantization'],checkpoint=plan['checkpoint'],successes=count,episodes=32,SR=count/32,attempts=rows))
    p=S/'QAT_CLOSED_LOOP_RESULTS_V93.json';p.write_text(json.dumps(dict(rows=results,scope='Matched neural-precision accuracy; W8A8 emulation disclosed',standalone_deployment_timing_still_required=True,epoch=time.time()),indent=2)+'\n')
    save(phase='matched_QAT_PTQ_closed_loop_results_complete',standalone_latency_and_engine_qualification_still_required=True);break
   if child is not None:
    if child.poll() is None:time.sleep(15);continue
    actual=read(S/'EVALUATION_STATUS.json')
    if actual.get('phase')=='failed':
     save(phase='evaluation_owner_requires_repair',owner_status=actual);time.sleep(60);continue
    child=None
   previous=read(S/'EVALUATION_STATUS.json')
   if live(previous.get('pid'),'evaluation_owner'):
    save(phase='waiting_previous_evaluation_owner_clean_exit',previous_owner_pid=previous.get('pid'),formal_QAT_SR=None);time.sleep(15);continue
   # All first-attempt records and plans are retained. No active trial stopped.
   package=read(S/'ACTIVE_EVALUATION_FAMILY.json')['package']
   for tag in QUANT_JOBS:
    plan=read(S/'jobs'/tag/'plan.json')
    if plan['package']!=package:raise RuntimeError('Mixed quantized deployment packages')
   # Only after all four floats and all six exports exist, release this queue gate.
   for tag in QUANT_JOBS:
    J=S/'jobs'/tag;gate=J/'DEVELOPMENT_SUPERSEDED.json'
    if gate.exists():
     value=read(gate)
     if value.get('schema')!='qawm-quantized-deployment-waiting-float-cohort-v73':
      raise RuntimeError('A different hold reason must be reviewed before precision evaluation')
     archive=J/'PRECISION_QUEUE_GATE_RELEASED_V73.json'
     value.update(released_epoch=time.time(),all_four_float_cohorts_complete=True)
     archive.write_text(json.dumps(value,indent=2)+'\n');gate.unlink()
   pending=S/'REQUIRED_PHYSICS_PROFILE.pending';pending.write_text(json.dumps(dict(package=package,
    formal_test_requires_repaired_training_provenance=True,reason='Matched six-profile QAT/PTQ comparison after completed float cohort',
    emulated_W8A8_not_integer_deployment=True),indent=2)+'\n');pending.replace(S/'REQUIRED_PHYSICS_PROFILE.json')
   owner=S/'qat_native_evaluation_owner_public_stop_v126.py'
   env=dict(os.environ);env.pop('QAWM_DEVELOPMENT_LEASE_FD',None)
   native_python=env['QAWM_NATIVE_PYTHON']
   child=subprocess.Popen([native_python,'-u',str(owner)],env=env,cwd=str(S),
    stdout=(S/'qat-native-owner-public-stop-v126.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
   save(phase='matched_quantized_closed_loop_evaluation_started',owner_pid=child.pid,formal_QAT_SR=None)
   time.sleep(15)
  except Exception as e:
   save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());time.sleep(60)
 else:save(phase='bounded_followup_expired',evaluation_owner_left_to_finish_its_bounded_session=True)
