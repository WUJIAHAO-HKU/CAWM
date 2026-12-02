"""Use one mutable control pointer to immutable, prospectively frozen eval families."""
from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
NATIVE=r'''
from pathlib import Path
import json,os,signal,subprocess,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
def save(p,v):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
F=S/'static-clearance-v68'
pointer=S/'ACTIVE_EVALUATION_FAMILY.json'
if not pointer.exists():
 base=read(F/'BASE_PLAN.json')
 save(pointer,dict(schema='qawm-active-immutable-evaluation-family-control-v93',path=str(F),package=base['package'],
  static_constraint=base['declared_tool_static_constraint'],development_job='M0-static-clearance-v68-development-H10',
  formal_job_names={v:v+'-release-aligned-v39-H10' for v in ['M0','A1','A2','A3']},epoch=time.time()))
old=read(S/'QAT_FOLLOWUP_STATUS_V73.json');assert old['phase']=='waiting_registered_float_and_ablation_comparison'
p=Path('/proc')/str(old['pid'])/'cmdline'
if p.exists():
 assert b'native_qat_followup_v73.py' in p.read_bytes();os.kill(old['pid'],signal.SIGTERM)
source=(S/'native_qat_followup_v73.py').read_text()
anchor="FLOAT_JOBS=[v+'-release-aligned-v39-H10' for v in ['M0','A1','A2','A3']]"
assert source.count(anchor)==1;source=source.replace(anchor,'FLOAT_JOBS=[]')
assert source.count('  try:\n')==1
source=source.replace('  try:\n',"  try:\n   FLOAT_JOBS=list(read(S/'ACTIVE_EVALUATION_FAMILY.json')['formal_job_names'].values())\n",1)
source=source.replace('UNIFIED_NATIVE_PACKAGE_V68.json','ACTIVE_EVALUATION_FAMILY.json')
source=source.replace('QAT_FOLLOWUP_STATUS_V73','QAT_FOLLOWUP_STATUS_V93').replace('QAT_CLOSED_LOOP_RESULTS_V73','QAT_CLOSED_LOOP_RESULTS_V93')
path=S/'native_qat_followup_dynamic_v93.py';compile(source,str(path),'exec');path.write_text(source)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',QAWM_NATIVE_PYTHON='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python');env.pop('QAWM_DEVELOPMENT_LEASE_FD',None)
p=subprocess.Popen(['python3','-u',str(path)],env=env,cwd=str(S),stdout=(S/'native-qat-followup-dynamic-v93.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),pointer=read(pointer),previous_followup_pid=old['pid'],active_trial_unchanged=True)
save(S/'DYNAMIC_FOLLOWUP_START_V93.json',v);print(json.dumps(v))
'''

def local_sources():
 s=(HERE/'relay_qat_deployments_v73.py').read_text()
 s=s.replace('QAT_DEPLOYMENT_RELAY_V73','QAT_DEPLOYMENT_RELAY_V93')
 s=s.replace('UNIFIED_NATIVE_PACKAGE_V68.json','ACTIVE_EVALUATION_FAMILY.json')
 anchor="F=S/'static-clearance-v68'";assert s.count(anchor)==1
 s=s.replace(anchor,"F=Path(json.loads((S/'ACTIVE_EVALUATION_FAMILY.json').read_text())['path'])")
 ast.parse(s);(HERE/'relay_qat_deployments_dynamic_v93.py').write_text(s,encoding='utf8')
 s=(HERE/'paper_results_goal_monitor_v73.py').read_text()
 anchor="p=S/'static-clearance-v68/PUBLISHER_STATUS.json'";assert s.count(anchor)==1
 s=s.replace(anchor,"family=json.loads((S/'ACTIVE_EVALUATION_FAMILY.json').read_text());out['active_family']=family\np=Path(family['path'])/'PUBLISHER_STATUS.json'")
 s=s.replace("J=S/'jobs/M0-static-clearance-v68-development-H10'","J=S/'jobs'/family['development_job']")
 s=s.replace('QAT_FOLLOWUP_STATUS_V73','QAT_FOLLOWUP_STATUS_V93')
 s=s.replace('MONITOR_V73','MONITOR_V93').replace('EVENTS_V73','EVENTS_V93').replace('ERROR_V73','ERROR_V93')
 anchor=" result=base.once();result['schema']='qawm-active-three-part-goal-monitor-v69'"
 assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'''
 family=result.get('evaluation',{}).get('active_family',{})
 if family:
  jobs=result.get('evaluation',{}).get('jobs',{})
  selected={v:jobs.get(tag) for v,tag in family['formal_job_names'].items()}
  complete=all(row and row['complete'] and row['source_package']==family['package'] for row in selected.values())
  main=selected.get('M0');meets=bool(main and main['complete'] and main['SR']>.8)
  result['active_formal_selection']=family['formal_job_names']
  result['completion_check'].update(selected_formal_jobs_complete=complete,main_model_SR=main['SR'] if main else None,
   main_model_meets_target=meets,candidate_evidence_complete=bool(complete and meets))
''')
 ast.parse(s);(HERE/'paper_results_goal_monitor_dynamic_v93.py').write_text(s,encoding='utf8')

if __name__=='__main__':
 local_sources();c=connection('219.223.181.7',25118)
 try:v=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(NATIVE),40))
 finally:c.close()
 (HERE/'DYNAMIC_EVALUATION_CONTROLLERS_PREPARED_V93.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v,indent=2))
