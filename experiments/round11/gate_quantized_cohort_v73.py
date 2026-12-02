"""Keep quantized tests queued until the registered float cohort is finished."""
from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
GATE_SCHEMA='qawm-quantized-deployment-waiting-float-cohort-v73'
source=(HERE/'relay_qat_deployments_v72.py').read_text()
source=source.replace('QAT_DEPLOYMENT_RELAY_V72','QAT_DEPLOYMENT_RELAY_V73')
anchor="    receipt=dict(scope='registered_fixed10_measured_QAT_or_PTQ'"
assert source.count(anchor)==1
source=source.replace(anchor,"    put_json(sn,J+'/DEVELOPMENT_SUPERSEDED.json',dict(schema='"+GATE_SCHEMA+"',\n     phase='queued_until_completed_registered_float_cohort',not_an_experiment_discard=True,epoch=time.time()))\n"+anchor)
ast.parse(source)

REMOTE=r'''
from pathlib import Path
import json,os,signal,subprocess,time,hashlib
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
status=read(S/'QAT_FOLLOWUP_STATUS_V69.json');assert status['phase']=='waiting_registered_float_and_ablation_comparison'
pid=status['pid'];cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists():
 assert b'native_qat_followup_v69.py' in cmd.read_bytes();os.kill(pid,signal.SIGTERM)
gated=[]
for J in (S/'jobs').glob('M0-PTQ-*-H10'):
 assert not list(J.glob('ASSIGNED-*.json')) and not list(J.glob('seed*/ATTEMPT_STARTED.json'))
 save(J/'DEVELOPMENT_SUPERSEDED.json',dict(schema='qawm-quantized-deployment-waiting-float-cohort-v73',
  phase='queued_until_completed_registered_float_cohort',not_an_experiment_discard=True,epoch=time.time()))
 gated.append(J.name)
source=(S/'native_qat_followup_v69.py').read_text()
source=source.replace('QAT_FOLLOWUP_STATUS_V69','QAT_FOLLOWUP_STATUS_V73').replace('QAT_CLOSED_LOOP_RESULTS_V69','QAT_CLOSED_LOOP_RESULTS_V73')
anchor="   pending=S/'REQUIRED_PHYSICS_PROFILE.pending'"
assert source.count(anchor)==1
source=source.replace(anchor,"""   # Only after all four floats and all six exports exist, release this queue gate.
   for tag in QUANT_JOBS:
    J=S/'jobs'/tag;gate=J/'DEVELOPMENT_SUPERSEDED.json'
    if gate.exists():
     value=read(gate)
     if value.get('schema')!='qawm-quantized-deployment-waiting-float-cohort-v73':
      raise RuntimeError('A different hold reason must be reviewed before precision evaluation')
     archive=J/'PRECISION_QUEUE_GATE_RELEASED_V73.json'
     value.update(released_epoch=time.time(),all_four_float_cohorts_complete=True)
     archive.write_text(json.dumps(value,indent=2)+'\\n');gate.unlink()
"""+anchor)
path=S/'native_qat_followup_v73.py';compile(source,str(path),'exec');path.write_text(source)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',QAWM_NATIVE_PYTHON='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python')
env.pop('QAWM_DEVELOPMENT_LEASE_FD',None)
p=subprocess.Popen(['python3','-u',str(path)],env=env,cwd=str(S),stdout=(S/'static-clearance-v68/qat-followup-v73.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),phase='gated_precision_tests_until_registered_float_cohort',gated=gated,previous_followup_pid=pid,
 source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),no_trials_interrupted=True,formal_SR=None)
save(S/'static-clearance-v68/PRECISION_QUEUE_GATE_V73.json',v);print(json.dumps(v))
'''

if __name__=='__main__':
 (HERE/'relay_qat_deployments_v73.py').write_text(source,encoding='utf8')
 compile(REMOTE,'gate-native-precision-v73','exec')
 c=connection('219.223.181.7',25118)
 try:v=json.loads(execute(c,'python3 -c '+shlex.quote(REMOTE),timeout=35))
 finally:c.close()
 (HERE/'PRECISION_QUEUE_GATE_START_V73.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v))
