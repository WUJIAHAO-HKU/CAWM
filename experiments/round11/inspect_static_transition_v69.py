from pathlib import Path
import concurrent.futures,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
NATIVE=r'''
from pathlib import Path
import json,subprocess,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
out={'epoch':time.time(),'statuses':{},'sources':{}}
for rel in ['EVALUATION_STATUS.json','REQUIRED_PHYSICS_PROFILE.json','release-pruning-v42/PUBLISHER_STATUS.json','release-pruning-v42/BASE_PLAN.json','release-pruning-v42/PROTOCOL.json','release-pruning-v42/CAMPAIGN_CONTRACT.json','static-clearance-v68/CPU_TEST_PLAN.json','static-clearance-v68/FULL_MODEL_CPU_INTEGRATION.json','static-clearance-v68/CONSTRAINT_CONTRACT.json','QAT_FOLLOWUP_STATUS_V52.json','NATIVE_QAT_PACKAGE_V48.json']:
 p=S/rel
 if p.exists():out['statuses'][rel]=read(p)
for rel in ['release_pruning_publisher_v43.py','native_qat_followup_v52.py']:
 out['sources'][rel]=(S/rel).read_text()
out['processes']=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True)
out['gpu']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
out['development']={}
for name in ['M0-release-pruning-v42-development-H10','M0-static-clearance-v68-development-H10']:
 J=S/'jobs'/name
 if J.exists():out['development'][name]={str(p.relative_to(J)):read(p) for p in J.rglob('PAIRED_ATTEMPT.json')}
out['formal_assignments']=[str(p) for p in (S/'jobs').glob('*-release-aligned-v39-H10/ASSIGNED-*.json')]
for rel in ['native-diagnostics-v55','deferred-sync-qualification-v62']:
 F=S/rel
 out[rel]={str(p.relative_to(F)):read(p) for p in F.glob('*STATUS*.json')} if F.exists() else None
print(json.dumps(out))
'''
A100=r'''
from pathlib import Path
import json,subprocess,time
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');Q=N/'QAT-fixed10-v44'
out={'epoch':time.time(),'QAT':{},'exports':{}}
for p in [Q/'OWNER_STATUS.json',Q/'DEPLOYMENT_EXPORTS.json']:
 if p.exists():out['QAT'][p.name]=json.loads(p.read_text())
for v in ['M0','A1','A2','A3']:
 p=N/'exports'/v/'H10'/'EXPORT.json'
 if p.exists():out['exports'][v]=json.loads(p.read_text())
out['processes']=subprocess.check_output(['ps','-eo','pid,ppid,etime,args'],text=True)
out['gpu']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
print(json.dumps(out))
'''
def run(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=35))
 finally:c.close()
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  fs={'native':pool.submit(run,'219.223.181.7',25118,NATIVE),'A100':pool.submit(run,'10.103.9.37',50791,A100)}
  result={k:f.result() for k,f in fs.items()}
 (HERE/'LIVE_TRANSITION_V69.json').write_text(json.dumps(result,indent=2),encoding='utf8')
 n=result['native'];a=result['A100']
 print(json.dumps({'native_evaluation':n['statuses'].get('EVALUATION_STATUS.json'),'QAT':a['QAT'].get('OWNER_STATUS.json'),'development':n['development'],'formal_assignments':n['formal_assignments'],'native_gpu':n['gpu'],'A100_gpu':a['gpu']},indent=2))
