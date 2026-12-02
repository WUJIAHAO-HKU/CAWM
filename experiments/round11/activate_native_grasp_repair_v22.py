from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,json,time,signal,subprocess,shutil,hashlib
S=Path(__S__);P=Path('/opt/data/private/qawm_assembly');read=lambda p:json.loads(Path(p).read_text())
state=read(S/'EVALUATION_STATUS.json');pid=state['pid'];worker=state.get('worker_pid')
cmd=Path('/proc')/str(pid)/'cmdline';assert cmd.exists() and b'fixed10_native_evaluation_owner_io_v4.py' in cmd.read_bytes()
job=S/'jobs/M0-grasp-repaired-v22-U10';plan=read(job/'plan.json')
controls=state.get('current',{}).get('executed_controls',0) or 0
if state.get('job')==job.name and state.get('phase')=='learned_model_closed_loop_running' and controls>0:
 print(json.dumps(dict(phase='repaired_closed_loop_already_executing',actual_controls=controls,owner_switch_deferred=True,formal_SR=None)))
else:
 record=dict(previous=state,reason='Activate admitted synchronized-contact profile, hold old physics and protected final seeds',raw_prefixes_preserved=True,epoch=time.time())
 os.kill(pid,signal.SIGSTOP)
 if worker:
  p=Path('/proc')/str(worker)/'cmdline'
  if p.exists() and b'run_diagnostic_native.py' in p.read_bytes() and str(S).encode() in p.read_bytes():
   os.kill(worker,signal.SIGINT);deadline=time.time()+10
   while p.exists() and time.time()<deadline:time.sleep(.1)
   if p.exists():os.kill(worker,signal.SIGTERM)
 os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
 deadline=time.time()+10
 while cmd.exists() and time.time()<deadline:time.sleep(.1)
 if any(job.glob('seed*/ATTEMPT_STARTED.json')):
  (job/'DEVELOPMENT_SUPERSEDED.json').write_text(json.dumps(record,indent=2))
  new=S/'jobs/M0-grasp-repaired-v22r2-U10';new.mkdir()
  for name in ['checkpoint.pt','training-receipt.json']:shutil.copy2(job/name,new/name)
  sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
  for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=dict(path=str(new/name),sha256=sha(new/name))
  plan['executor_agreement_receipt']=str(new/'FIRST_EXECUTOR_AGREEMENT.json');(new/'plan.json').write_text(json.dumps(plan,indent=2));job=new
 command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
  'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
  'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
  'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
  'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
  'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(S/'fixed10_native_evaluation_owner_repaired_v5.py')+'"'])
 p=subprocess.Popen(['bash','-lc',command],stdout=(S/'evaluation-owner-repaired-v22.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 record.update(new_owner_pid=p.pid,new_job=job.name,checkpoint=plan['checkpoint'],formal_SR=None)
 (S/'GRASP_REPAIRED_V22_ACTIVATION.json').write_text(json.dumps(record,indent=2))
 doc=P/'Mini/doc';(doc/'grasp_repaired_native_activation_20261102.json').write_text(json.dumps(record,indent=2))
 print(json.dumps(dict(phase='repaired_owner_started',pid=p.pid,job=job.name,checkpoint=plan['checkpoint'],formal_SR=None)))
'''.replace('__S__',repr(S))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45))
 (H/'GRASP_REPAIRED_V22_ACTIVATION.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:c.close()
