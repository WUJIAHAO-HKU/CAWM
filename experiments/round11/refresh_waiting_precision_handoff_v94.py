from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
from stage_native_precision_handoff_v91 import worker_source,S

HERE=Path(__file__).resolve().parent
D=S+'/fused-tiny-QP-native-v94'
if __name__=='__main__':
 names=['finalize_precision_pipeline_v90.py','qualified_fused_executor_v90.py','fused_tiny_qp_candidate_v76.py']
 bindings={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in names};worker=worker_source(bindings)
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  stop=r'''from pathlib import Path
import json,os,signal,time
S=Path(SROOT);old=S/'fused-tiny-QP-native-v91';v=json.loads((old/'STATUS.json').read_text())
assert v['phase']=='waiting_native_shared_GPU_lease_after_complete_A100_proof'
p=Path('/proc')/str(v['pid']);assert b'qualify_native_precision_handoff_v91.py' in (p/'cmdline').read_bytes()
assert 'lock' in (p/'wchan').read_text();os.kill(v['pid'],signal.SIGTERM)
(old/'SUPERSEDED_BEFORE_GPU_V94.json').write_text(json.dumps(dict(epoch=time.time(),old_status=v,
 reason='Correct the new immutable campaign score metadata and preserve explicit original-executor fallback provenance; no trial or GPU job interrupted'),indent=2)+'\n')
print(json.dumps(dict(stopped_owned_waiter=v['pid'])))
'''
  stopped=json.loads(execute(c,'python3 -c '+shlex.quote(stop.replace('SROOT',repr(S))),30))
  mkdir(s,D)
  for name in names:s.put(str(HERE/name),S+'/'+name)
  for name in ['qualify_deferred_residual_v57.py','fused_tiny_qp_candidate_v76.py']:s.put(str(HERE/name),D+'/'+name)
  with s.open(D+'/qualify_native_precision_handoff_v91.py','w') as f:f.write(worker)
  code=r'''from pathlib import Path
import json,hashlib,os,shutil,subprocess,time
S=Path(SROOT);D=Path(DROOT);old=S/'fused-tiny-QP-native-v91';assert not (D/'START.json').exists()
for name in ['NOMINAL_PLAN_FIXTURES.json','SYSTEM_COMPILER.json','A100_STATUS_PROOF.json','A100_PROOF_COMPLETE.json']:shutil.copy2(old/name,D/name)
script=D/'qualify_native_precision_handoff_v91.py'
env=dict(os.environ,PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('TORCH_COMPILE_DISABLE',None)
p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(script)],env=env,cwd='/opt/data/private/qawm_assembly',stdout=(D/'qualification.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),formal_SR=None,
 automatic_verified_handoff='precision-executor-v90',active_task_unchanged=True)
(D/'START.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''
  result=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(code.replace('SROOT',repr(S)).replace('DROOT',repr(D))),30))
 finally:s.close();c.close()
 result['superseded_owned_waiter']=stopped
 (HERE/'NATIVE_PRECISION_HANDOFF_START_V94.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))
