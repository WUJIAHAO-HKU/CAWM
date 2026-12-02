"""Resume the exact failed A3 batch with anomaly instrumentation, not new math."""
from pathlib import Path
import json
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
CODE=r'''
from pathlib import Path
import json,os,subprocess,time,hashlib
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');B=N.parents[1]
state=json.loads((N/'OWNER_GPU0.json').read_text())
assert state['variant']=='A3' and state['phase']=='failed'
oldpid=state['pid'];cmdline=Path('/proc')/str(oldpid)/'cmdline'
assert not cmdline.exists() or b'remaining_corrected_training_owner_v31.py' not in cmdline.read_bytes()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
assert not any(row.split(',')[0].strip()==uuid for row in apps.splitlines())
folder=N/'diagnostics/A3-nonfinite-v39';folder.mkdir(parents=True,exist_ok=False)
for p in [N/'OWNER_GPU0.json',N/'runs/A3/H1/status.json',N/'runs/A3/H1/protocol.json']:
 (folder/p.name.replace('status.json','previous-status.json')).write_bytes(p.read_bytes())
wrapper=folder/'anomaly_resume.py'
wrapper.write_text('import torch,sys,runpy\ntorch.autograd.set_detect_anomaly(True)\nentry=sys.argv[1];sys.argv=sys.argv[1:];runpy.run_path(entry,run_name="__main__")\n')
command=list(state['command']);i=command.index('--initialize-from');command=command[:i]
checkpoint=N/'runs/A3/H1/checkpoint.pt';command+=['--resume',str(checkpoint)]
command[command.index('--max-seconds')+1]='600'
command=[command[0],'-u',str(wrapper),*command[2:]]
p=subprocess.Popen(command,env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),cwd='/opt/qawm-contact',
 stdout=(folder/'worker.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record=dict(schema='qawm-a3-exact-batch-anomaly-resume-v39',pid=p.pid,epoch=time.time(),command=command,
 checkpoint_before_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
 model_or_objective_or_sampler_changed=False,only_backward_anomaly_instrumentation=True,
 unchanged_trainer_acquires_shared_GPU0_lease=True,actual_committed_updates_before=6,
 status='bounded_exact_resume_running',formal_SR=None)
(folder/'START.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
'''
if __name__=='__main__':
 c=connection('10.103.9.37',50791)
 try:
  v=json.loads(execute(c,'python3 -c '+shlex.quote(CODE),timeout=30))
  (HERE/'A3_ANOMALY_RESUME_V39.json').write_text(json.dumps(v,indent=2),encoding='utf8')
  print(json.dumps(v))
 finally:c.close()
