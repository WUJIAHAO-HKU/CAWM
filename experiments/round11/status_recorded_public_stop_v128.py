from pathlib import Path
import json,shlex,concurrent.futures
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
def query(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 finally:c.close()
native=r'''
from pathlib import Path
import json,time,subprocess
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance');F=S/'public-stop-recorded-v128'
def read(p):
 try:return json.loads(p.read_text())
 except Exception:return None
v={'epoch':time.time(),'start':read(F/'START.json'),'error':read(F/'ACTIVATION_ERROR.json'),'activation_log':(F/'activation.log').read_text(errors='replace')[-4000:] if (F/'activation.log').exists() else None,'publisher':read(F/'PUBLISHER_STATUS.json')}
st=read(S/'EVALUATION_STATUS.json') or {};v['evaluation']={k:st.get(k) for k in ['pid','phase','job','seed','worker_pid','current']}
job=S/'jobs'/str(st.get('job',''));trial=job/('seed'+str(st.get('seed','')))
v['worker_log']=(job/('native-'+str(st.get('seed',''))+'.log')).read_text(errors='replace')[-2500:] if (job/('native-'+str(st.get('seed',''))+'.log')).exists() else None
v['trace_files']=len(list((trial/'model-visualization').glob('model-*.pt')))
v['RGB_frames']=len(list(trial.glob('public-observation-*.pt')))
v['monitor']=(trial/'public-completion-monitor.jsonl').read_text(errors='replace')[-1500:] if (trial/'public-completion-monitor.jsonl').exists() else None
v['GPU']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(v))
'''
a100=r'''
from pathlib import Path
import json,time,subprocess
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
out={'epoch':time.time(),'records':{}}
for p in Q.rglob('STATUS.json'):
 if 'source' not in str(p):
  try:
   d=json.loads(p.read_text());out['records'][str(p.relative_to(Q))]={k:d.get(k) for k in ['phase','recipe','actual_paired_updates','committed_paired_updates','shared_master_updates','complete','updates','worker_pid','pid','updated_epoch','error'] if k in d}
  except Exception:pass
for p in [Q/'OWNER_STATUS_V108.json',Q/'OWNER_STATUS.json',Q/'DETECTOR_STATUS_V44.json',Q/'DEPLOYMENT_EXPORTS.json']:
 if p.exists():out['records'][p.name]=json.loads(p.read_text())
out['GPU']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader'],text=True)
print(json.dumps(out))
'''
with concurrent.futures.ThreadPoolExecutor() as pool:
 futures={pool.submit(query,'219.223.181.7',25118,native):'native',pool.submit(query,'10.103.9.37',50791,a100):'a100'}
 result={}
 for f,name in futures.items():
  try:result[name]=f.result()
  except Exception as e:result[name]={'error':repr(e)}
(L/'RECORDED_PUBLIC_STOP_LIVE_V128.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
compact=dict(native=result.get('native'),a100_GPU=result.get('a100',{}).get('GPU'))
owner=result.get('a100',{}).get('records',{}).get('OWNER_STATUS.json',{})
actual=owner.get('actual_status',{})
compact['QAT']={k:actual.get(k) for k in ['phase','pid','actual_qat_optimizer_updates','profile_updates','rank_support','current_component']}
print(json.dumps(compact,indent=2))
