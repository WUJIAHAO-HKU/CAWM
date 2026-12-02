"""Prepare one automatic, verified next-episode handoff without touching a live trial."""
from pathlib import Path
import ast,hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
D=S+'/fused-tiny-QP-native-v91'

def worker_source(bindings):
 s=(HERE/'qualify_native_fused_tiny_qp_v83.py').read_text()
 anchor='def main():\n'
 helper='''def finalize_pipeline():
 signal.alarm(0)
 proof=D/'NATIVE_NUMERICAL_PROOF.json'
 proof.write_text(json.dumps(state,indent=2)+'\\n')
 try:
  bindings=FINALIZER_BINDINGS
  for name,digest in bindings.items():
   if hashlib.sha256((S/name).read_bytes()).hexdigest()!=digest:raise RuntimeError('Prepared finalizer/source changed:'+name)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  result=subprocess.run([sys.executable,str(S/'finalize_precision_pipeline_v90.py'),'--proof',str(proof)],
   env=env,cwd=str(S),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=350)
  (D/'precision-handoff.log').write_text(result.stdout)
  if result.returncode:raise RuntimeError('Precision handoff failed:'+result.stdout[-4000:])
  save(pipeline_activation=json.loads(result.stdout),native_numerical_proof_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())
 except Exception as error:
  value=dict(epoch=time.time(),error=repr(error),traceback=traceback.format_exc(),numeric_proof_preserved=str(proof),formal_SR=None)
  (D/'POST_PROOF_ACTIVATION_ERROR.json').write_text(json.dumps(value,indent=2)+'\\n')
  save(pipeline_activation_error=value)

'''.replace('FINALIZER_BINDINGS',repr(bindings))
 assert s.count(anchor)==1;s=s.replace(anchor,helper+anchor)
 anchor='   native_admission_requires_review=True,source_sha256=fused.source_sha256)'
 assert s.count(anchor)==1;s=s.replace(anchor,anchor+'\n  finalize_pipeline()')
 anchor="  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise"
 assert s.count(anchor)==1
 s=s.replace(anchor,"  save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc())\n  # A failed optimization cannot stall the already-qualified precision score: retain the original complete executor.\n  finalize_pipeline();raise")
 ast.parse(s);return s

if __name__=='__main__':
 names=['finalize_precision_pipeline_v90.py','qualified_fused_executor_v90.py','fused_tiny_qp_candidate_v76.py']
 bindings={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names}
 worker=worker_source(bindings);(HERE/'qualify_native_precision_handoff_v91.py').write_text(worker,encoding='utf8')
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  mkdir(s,D)
  for name in names:s.put(str(HERE/name),S+'/'+name)
  for name in ['qualify_deferred_residual_v57.py','fused_tiny_qp_candidate_v76.py']:
   s.put(str(HERE/name),D+'/'+name)
  with s.open(D+'/qualify_native_precision_handoff_v91.py','w') as f:f.write(worker)
  code=r'''from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time
S=Path(SROOT);D=Path(DROOT);old=S/'fused-tiny-QP-native-v83';read=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
assert (S/'precision-score-v89/PREPARED.json').exists()
assert not (D/'START.json').exists()
v=read(old/'STATUS.json');assert v['phase']=='waiting_native_shared_GPU_lease_after_complete_A100_proof'
pid=v['pid'];proc=Path('/proc')/str(pid);assert b'qualify_native_fused_tiny_qp_v83.py' in (proc/'cmdline').read_bytes()
wchan=(proc/'wchan').read_text().strip();assert 'lock' in wchan,('Not a confirmed GPU-lease waiter',wchan)
os.kill(pid,signal.SIGTERM)
save(old/'SUPERSEDED_WHILE_WAITING_V91.json',dict(epoch=time.time(),old_status=v,verified_wait_channel=wchan,
 reason='Same native numerical proof followed by atomic precision-score activation; no assigned task or GPU computation interrupted'))
for name in ['NOMINAL_PLAN_FIXTURES.json','SYSTEM_COMPILER.json','A100_STATUS_PROOF.json','A100_PROOF_COMPLETE.json']:shutil.copy2(old/name,D/name)
# Disable only the unassigned superseded pilot/publisher; all old actual trials remain intact.
pilot=S/'jobs/M0-static-clearance-v68-development-H10';assert not list(pilot.glob('ASSIGNED-*.json'))
save(pilot/'DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-prospective-precision-source-handoff-v91',epoch=time.time(),
 reason='The complete CPU-qualifiedXY precision score and numerical execution will be frozen together before this next task starts',assigned_trials_changed=False))
F=S/'static-clearance-v68';start=read(F/'START.json');pub=Path('/proc')/str(start['publisher_pid'])/'cmdline'
if pub.exists():
 assert b'static_clearance_publisher_v69.py' in pub.read_bytes();os.kill(start['publisher_pid'],signal.SIGTERM)
save(F/'PUBLISHER_SUPERSEDED_V91.json',dict(epoch=time.time(),reason='Prospective precision-score handoff before any formal-test publication',old_status=read(F/'PUBLISHER_STATUS.json')))
env=dict(os.environ,PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('TORCH_COMPILE_DISABLE',None)
script=D/'qualify_native_precision_handoff_v91.py'
p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(script)],env=env,cwd='/opt/data/private/qawm_assembly',stdout=(D/'qualification.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=p.pid,epoch=time.time(),source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
 previous_waiting_worker_pid=pid,CPU_precision_score_already_qualified=True,
 automatic_handoff='After native proof, freeze one common source for float/ablations/PTQ/QAT, run full-model CPU integration, queue two fixed development trials, then publish original32independent tests',
 native_optimization_failure_policy='Preserve its failure and use original complete executor; the precision score is still eligible after CPU verification',
 active_task_trial_unchanged=True,formal_SR=None)
save(D/'START.json',result);print(json.dumps(result))
'''
  code=code.replace('SROOT',repr(S)).replace('DROOT',repr(D))
  result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(code),40))
 finally:s.close();c.close()
 (HERE/'NATIVE_PRECISION_HANDOFF_START_V91.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
