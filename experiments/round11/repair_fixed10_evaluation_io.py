from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 # No model/package/training source changes. Only the external job owner changes.
 source=(H/'fixed10_native_evaluation_owner.py').read_text(encoding='utf-8')
 source=source.replace('from collection_io_resilience import read_json,write_json','from evaluation_io_resilience_v2 import read_json,write_json',1)
 source=source.replace("apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)",
 "apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15)")
 compile(source,'io-repaired-evaluation-owner.py','exec')
 with s.open(N+'/fixed10_native_evaluation_owner_io_v2.py','w') as f:f.write(source)
 s.put(str(H/'evaluation_io_resilience_v2.py'),N+'/evaluation_io_resilience_v2.py')
 code=r'''from pathlib import Path
import errno,hashlib,json,os,subprocess,time,shutil,sys
D=Path(__DEST__);P=Path('/opt/data/private/qawm_assembly');sys.path.insert(0,str(D))
import evaluation_io_resilience_v2 as io
test=D/'IO-regression';test.mkdir(exist_ok=True)
original=io._replace;count=[0]
def transient(a,b):
 count[0]+=1
 if count[0]==1:raise FileNotFoundError(errno.ENOENT,'synthetic lost rename acknowledgment')
 return original(a,b)
io._replace=transient;payload=dict(epoch=time.time(),actual_updates=3,success=None)
assert io.write_json(test/'transient.json',payload,essential=True)
assert json.loads((test/'transient.json').read_text())==payload and count[0]==2
def ambiguous(a,b):original(a,b);raise FileNotFoundError(errno.ENOENT,'synthetic post-commit acknowledgment')
io._replace=ambiguous;assert io.write_json(test/'ambiguous.json',payload,essential=True)
def permanent(a,b):raise FileNotFoundError(errno.ENOENT,'synthetic telemetry outage')
io._replace=permanent;assert io.write_json(test/'noncritical.json',payload,essential=False,retry_seconds=0) is False
io._replace=original
proof=dict(transient_ENOENT_retried=True,post_commit_exact_bytes_verified=True,noncritical_failure_did_not_raise=True,epoch=time.time())
(test/'RESULT.json').write_text(json.dumps(proof,indent=2))
state=json.loads((D/'EVALUATION_STATUS.json').read_text());assert state['phase']=='failed'
oldpid=state['pid'];child=state.get('worker_pid')
def actor(pid):
 q=Path('/proc')/str(pid)/'cmdline'
 if not q.exists():return None
 raw=q.read_bytes()
 if not raw:return None
 return dict(pid=pid,cmd=raw.replace(bytes([0]),b' ').decode(),state=(q.parent/'status').read_text().splitlines()[:4])
remaining={str(pid):actor(pid) for pid in [oldpid,child] if pid};assert not any(remaining.values()),remaining
job=D/'jobs'/state['job'];out=job/('seed'+str(state['seed']))
interrupted=job/'technical-interruptions';interrupted.mkdir(exist_ok=True)
archive=interrupted/(out.name+'-owner-IO-'+str(oldpid))
assert out.exists() and not archive.exists();out.rename(archive)
report=dict(schema='qawm-evaluation-infrastructure-interruption-v1',seed=state['seed'],actual_controls=state.get('current',{}).get('executed_controls'),
 reason='Owner noncritical telemetry rename raised ENOENT and terminated native worker',archive=str(archive),
 learned_policy_success_not_measured=True,not_added_as_model_SR_failure=True,
 retry_same_development_seed_under_same_checkpoint_physics_budget_and10px_profile=True,epoch=time.time())
(archive/'INFRASTRUCTURE_INTERRUPTION.json').write_text(json.dumps(report,indent=2))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES','export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner_io_v2.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner-io-v2.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),interruption=report,IO_regression=proof,training_and_model_unchanged=True,epoch=time.time())
(D/'IO_REPAIR_DEPLOY.json').write_text(json.dumps(v,indent=2))
(P/'Mini/doc/fixed10_evaluation_IO_repair_20261102.json').write_text(json.dumps(v,indent=2))
with (P/'Mini/doc/past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02: Native evaluation owner telemetry repair\n\nThe10px M0 progress checkpoint executed22 actual controls. No lift/grasp/release success was measured. Last two synchronized policy calls were5.48s and5.74s. A noncritical status rename raisedENOENT, causing the owner to terminate its worker. The incomplete episode and all actions/private records are preserved as an infrastructure interruption; no model task-SR outcome is assigned. The new external owner retries exact JSON commits and mirrors noncritical telemetry, with transient/postcommitENOENT and telemetry-failure regressions passed. It restarts the same development seed under the same weights, physics, task endpoint and10px profile. Main/A2 training continues.\n')
print(json.dumps(v))
'''.replace('__DEST__',repr(N))
 compile(code,'repair-evaluation-IO.py','exec')
 output=execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=30)
 v=json.loads(output.strip().splitlines()[-1]);(H/'FIXED10_EVALUATION_IO_REPAIR_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
