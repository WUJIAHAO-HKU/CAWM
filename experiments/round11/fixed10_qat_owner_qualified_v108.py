"""Wait for an owned ablation to finish, then run calibrated matched QAT."""
from pathlib import Path
import hashlib,json,os,signal,subprocess,time,traceback

D=Path(__file__).resolve().parent
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
N=Q.parent;B=Path('/opt/qawm-contact');PY=B/'envs/train/bin/python'
deadline=time.time()+7*86400

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(**v):
 v.update(pid=os.getpid(),epoch=time.time());p=Q/'OWNER_STATUS.pending';p.write_text(json.dumps(v,indent=2)+'\n');p.replace(Q/'OWNER_STATUS.json')

from await_qualified_training_handoff_v108 import prepare,write
try:
 if not prepare():raise SystemExit(0)
except Exception as error:
 write('HANDOFF_STATUS',dict(phase='requires_repair',error=repr(error),traceback=traceback.format_exc()))
 raise

child=None
try:
 prepared=read(Q/'PREPARED_CHAIN_CONTRACT_V56.json');proof=read(Q/'CPU_PREFLIGHT_CHAIN_CONTRACT_V56.json')
 assert proof['teacher_and_data_bindings_valid'] and proof['multi_model_install_regression_passed']
 assert sha(prepared['teacher']['path'])==prepared['teacher']['sha256']
 assert sha(Path(prepared['source'])/'source-manifest.json')==proof['QAT_source_manifest_sha256']
 frozen=read(Path(prepared['source'])/'source-manifest.json')
 for name,digest in frozen['files'].items():
  if sha(Path(prepared['source'])/name)!=digest:raise RuntimeError('Frozen QAT source changed:'+name)
 gpu=None
 while time.time()<deadline:
  for candidate in [1,0]:
   status=read(N/('OWNER_GPU'+str(candidate)+'.json'))
   if status.get('phase')!='all_assigned_fixed10_variants_trained':continue
   owner_cmd=Path('/proc')/str(status.get('pid'))/'cmdline'
   if owner_cmd.exists() and b'training_owner' in owner_cmd.read_bytes():continue
   uuid=subprocess.check_output(['nvidia-smi','-i',str(candidate),'--query-gpu=uuid','--format=csv,noheader'],text=True,timeout=15).strip()
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True,timeout=15)
   if any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):continue
   gpu=candidate;break
  if gpu is not None:break
  save(phase='waiting_matching_ablation_completion_and_exclusive_GPU',formal_QAT_updates=0,teacher=prepared['teacher']);time.sleep(30)
 if gpu is None:raise RuntimeError('Bounded QAT GPU queue expired')
 args=['--model-source',prepared['model_source'],'--model-source-sha',prepared['model_source_sha256'],
  '--framework-source',prepared['framework_source'],'--runtime',prepared['runtime'],'--runtime-sha',prepared['runtime_sha256'],
  '--teacher',prepared['teacher']['path'],'--teacher-sha',prepared['teacher']['sha256'],
  '--teacher-training-source',prepared['teacher_training_source'],'--teacher-training-source-sha',prepared['teacher_training_source_sha256'],
  '--campaign',prepared['campaign'],'--score-source',str(Path(prepared['source'])/'planning_score.py'),'--score-sha',sha(Path(prepared['source'])/'planning_score.py'),
  '--seed','0','--device','cuda','--gpu',str(gpu),'--max-seconds','6900','--microbatch','4',
  '--recipes','ordinary,contact','--calibration-windows-per-H','4']
 for name,binding in prepared['data'].items():args+=['--'+name,binding['path'],'--'+name+'-sha',binding['sha256']]
 for stage,folder,resume_name in [('calibrate','calibration','calibration-resume.pt'),('fit','fit','paired-resume.pt')]:
  out=Q/folder
  for block in range(1,129):
   status=read(out/'status.json') if (out/'status.json').exists() else {}
   if status.get('complete'):break
   if status.get('phase') in ['failed','needs_data']:
    raise RuntimeError('Registered QAT requires repair: '+str(status.get('error',status.get('last_rejection',status.get('phase')))))
   command=[str(PY),'-u',str(D/'launch_qualified_qat_v108.py'),
    *args,'--stage',stage,'--output',str(out)]
   if stage=='fit':command+=['--initialization',str(Q/'calibration/calibrated-initialization.pt')]
   if (out/resume_name).exists():command+=['--resume',str(out/resume_name)]
   save(phase='QAT_calibration_running' if stage=='calibrate' else 'QAT_full_task_fit_running',stage=stage,block=block,gpu=gpu,
    command=command,teacher=prepared['teacher'],last_actual_status=status)
   with (Q/(stage+'-v56-block'+str(block)+'.log')).open('ab') as log:
    child=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd=str(B),stdout=log,stderr=subprocess.STDOUT)
    started=time.time()
    while child.poll() is None:
     current=read(out/'status.json') if (out/'status.json').exists() else {}
     save(phase='QAT_calibration_running' if stage=='calibrate' else 'QAT_full_task_fit_running',stage=stage,block=block,gpu=gpu,
      worker_pid=child.pid,teacher=prepared['teacher'],actual_status=current)
     if time.time()-started>7600:
      child.terminate()
      try:child.wait(timeout=30)
      except subprocess.TimeoutExpired:child.kill();child.wait()
      raise RuntimeError('Bounded QAT worker hard timeout; preserve partial checkpoint')
     time.sleep(10)
   if child.returncode:raise RuntimeError('QAT worker exited'+str(child.returncode)+'; '+str(Q/(stage+'-v56-block'+str(block)+'.log')))
  else:raise RuntimeError('Bounded QAT block count exhausted')
 save(phase='matched_fixed10_QAT_training_complete',teacher=prepared['teacher'],actual_status=read(Q/'fit/status.json'),
  closed_loop_and_deployment_results_still_required=True,formal_SR=None)
except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc(),formal_SR=None)
finally:
 if child is not None and child.poll() is None:
  child.terminate()
  try:child.wait(timeout=30)
  except subprocess.TimeoutExpired:child.kill();child.wait()
