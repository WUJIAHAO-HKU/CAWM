"""Bounded, read-only experiment monitoring; no test-based model selection."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import os
import shlex
import time

from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
VARIANTS=['M0','A1','A2','A3']
CONTRACT={
 'schema':'qawm-paper-results-goal-registration-v39',
 'user_objective':'Complete matched full-model and ablation results; main-model independent SR strictly above80percent',
 'required_variants':VARIANTS,
 'training_episodes':10,
 'new_training_updates_per_horizon':{'H1':100,'H5':100,'H10':100},
 'training_backend':'canonical-runtime-v23-synchronous-grasp',
 'search_budget':{'horizon':5,'candidates':16,'iterations':1,'profile':'FP32'},
 'test_episodes_per_model':32,
 'main_success_rate_requirement':{'comparison':'>','threshold':0.8,'minimum_successes_of_32':26},
 'registered_evaluation_family':'release-aligned-v39',
 'selected_formal_job_names':{v:v+'-release-aligned-v39-H10' for v in VARIANTS},
 'score_revision_status':'prospective_development_validation_required_before_new_final_test',
 'existing_trials_and_success_endpoint_preserved':True,
 'full_architecture_retained':True,
 'new_test_seed_or_score_selection_from_test_outcomes_forbidden':True,
 'app_goal_state_at_registration':'paused; create_goal rejected because unfinished goal exists',
 'app_goal_resume_requires_user_interface':True,
 'monitoring_scope':'Read-only process/counter/receipt/seed-result monitoring; does not itself launch an AI turn',
 'interval_seconds':60,
 'watchdog_wall_bound_days':7,
 'human_notification_policy':'Only meaningful progress, failure, completion, or required user action; no repeated unchanged reports',
}

TRAIN_CODE=r'''
from pathlib import Path
import json,time
N=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2');out={'epoch':time.time(),'variants':{}}
for variant in ['M0','A1','A2','A3']:
 stages={}
 for H in [1,5,10]:
  p=N/'runs'/variant/('H'+str(H))/'status.json'
  if p.exists():
   s=json.loads(p.read_text());pid=s.get('pid');cmd=Path('/proc')/str(pid)/'cmdline'
   stages['H'+str(H)]={k:s.get(k) for k in ['phase','phase_updates','actual_optimizer_updates_this_block','complete','error','elapsed_s']}
   stages['H'+str(H)]['process_alive']=bool(cmd.exists() and b'train' in cmd.read_bytes())
 exports={}
 for p in (N/'exports'/variant).glob('H*/EXPORT.json'):
  v=json.loads(p.read_text())
  if v.get('final_training_stage'):
   exports[p.parent.name]={k:v.get(k) for k in ['checkpoint','actual_new_data_phase_updates','logical_parameters','snapshot_sha256']}
 out['variants'][variant]=dict(stages=stages,final_exports=exports)
out['active_owners']={}
for gpu in [0,1]:
 p=N/('OWNER_GPU'+str(gpu)+'.json')
 if p.exists():
  v=json.loads(p.read_text());out['active_owners'][str(gpu)]={k:v.get(k) for k in ['pid','phase','variant','H','error']}
print(json.dumps(out))
'''

EVAL_CODE=r'''
from pathlib import Path
import json,time,hashlib
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
S=R/'fixed10-matched-evaluation-v3-measurement-tolerance';out={'epoch':time.time(),'jobs':{}}
p=S/'EVALUATION_STATUS.json'
if p.exists():
 s=json.loads(p.read_text());out['active']={k:s.get(k) for k in ['pid','phase','job','variant','split','seed','worker_pid','error']}
 out['active']['controls']=s.get('current',{}).get('executed_controls')
for p in sorted((S/'jobs').glob('*/plan.json')):
 v=json.loads(p.read_text())
 if v.get('split')!='final_test' or not v.get('full_training_stage_complete'):continue
 counts=v.get('repaired_training_provenance',{}).get('actual_phase_updates',{})
 if any(counts.get('H'+str(H))!=100 for H in [1,5,10]):continue
 seeds=v.get('episode_seeds',[]);attempts=[]
 for seed in seeds:
  q=p.parent/('seed'+str(seed))/'PAIRED_ATTEMPT.json'
  if q.exists():
   a=json.loads(q.read_text());attempts.append({k:a.get(k) for k in ['episode_seed','success','outcome','executed_controls','checkpoint_sha256','worker_exit_code','termination_protocol','task_controls','observation_controls','trigger_control']})
 # Fixed public completion uses task controls followed by exactly ten stable
 # observation controls; 300 is the timeout, not a successful-trial minimum.
 valid=[a for a in attempts if a.get('worker_exit_code')==0 and (
  a.get('executed_controls')==300 or (
   a.get('success') is True and a.get('outcome')=='success' and
   a.get('termination_protocol')=='public-completion-fixed1s-v126' and
   a.get('observation_controls')==10 and isinstance(a.get('task_controls'),int) and
   a.get('trigger_control')==a.get('task_controls') and
   a.get('executed_controls')==a['task_controls']+10 and a['executed_controls']<=300) or (
   a.get('success') is False and a.get('outcome')=='planning_or_perception_failure'))]
 exact=all(a.get('checkpoint_sha256')==v['checkpoint']['sha256'] for a in valid)
 done=len(valid)==len(seeds) and len(seeds)==32 and exact
 successes=sum(a.get('success') is True for a in valid)
 out['jobs'][p.parent.name]=dict(variant=v['variant'],seeds=seeds,completed=len(valid),successes=successes,
  complete=done,SR=successes/len(seeds) if done else None,checkpoint=v['checkpoint'],
  data_snapshot=v['repaired_training_provenance'].get('pretraining_lineage',{}),
  actual_counts=counts,attempts=attempts,source_package=v.get('development_source'),
  budget=v.get('budget'),endpoint_protocol=v.get('endpoint_protocol'),
  formal_qualification=v.get('formal_qualification'),
  plan_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
print(json.dumps(out))
'''

def atomic(path,value):
 path=Path(path);temp=path.with_suffix('.pending')
 temp.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n',encoding='utf8');temp.replace(path)

def query(host,port,code):
 client=connection(host,port)
 try:return json.loads(execute(client,'python3 -c '+shlex.quote(code),timeout=45))
 finally:client.close()

def once():
 with ThreadPoolExecutor(max_workers=2) as pool:
  futures={'training':pool.submit(query,'10.103.9.37',50791,TRAIN_CODE),
   'evaluation':pool.submit(query,'219.223.181.7',25118,EVAL_CODE)}
  result={'schema':'qawm-paper-results-goal-monitor-v39','pid':os.getpid(),'epoch':time.time(),
   'user_target_SR_strictly_above':.8,'app_goal_resume_pending_at_registration':True}
  for key,future in futures.items():
   try:result[key]=future.result()
   except Exception as e:result[key]={'error':repr(e)}
 jobs=result.get('evaluation',{}).get('jobs',{})
 selected={v:jobs.get(name) for v,name in CONTRACT['selected_formal_job_names'].items()}
 complete=all(v and v['complete'] for v in selected.values())
 main=selected.get('M0')
 result['completion_check']={
  'selected_formal_jobs_complete':complete,
  'main_model_SR':main['SR'] if main else None,
  'main_model_meets_target':bool(main and main['complete'] and main['SR']>.8),
  'candidate_evidence_complete':bool(complete and main['SR']>.8),
  'requires_source_metric_comparability_and_readiness_review_before_goal_completion':True,
 }
 result['actionable_errors']=[]
 for variant,v in result.get('training',{}).get('variants',{}).items():
  if v['final_exports']:continue
  for H,s in v['stages'].items():
   if s['phase']=='failed' and not s['process_alive']:
    result['actionable_errors'].append(dict(variant=variant,H=H,error=s.get('error')))
 atomic(HERE/'PAPER_RESULTS_GOAL_MONITOR_V39.json',result)
 return result

def meaningful(result):
 return dict(errors=result.get('actionable_errors'),
  final_training_variants=sorted(v for v,s in result.get('training',{}).get('variants',{}).items() if s['final_exports']),
  evaluations={name:{k:s[k] for k in ['completed','successes','complete','SR']}
   for name,s in result.get('evaluation',{}).get('jobs',{}).items()},
  completion=result['completion_check'],
  connection_errors={k:v['error'] for k,v in result.items() if isinstance(v,dict) and 'error' in v})

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--once',action='store_true');args=parser.parse_args()
 contract_path=HERE/'PAPER_RESULTS_GOAL_V39.json'
 if not contract_path.exists():atomic(contract_path,dict(CONTRACT,registered_epoch=time.time()))
 else:
  registered=json.loads(contract_path.read_text(encoding='utf8'))
  assert all(registered[k]==v for k,v in CONTRACT.items()),'Frozen goal registration differs'
 if args.once:
  print(json.dumps(meaningful(once()),ensure_ascii=False));return
 import msvcrt
 lock=(HERE/'paper-results-goal-v39.lock').open('a+b')
 lock.seek(0);lock.write(b'0');lock.flush();lock.seek(0)
 try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
 except OSError:return
 deadline=time.monotonic()+CONTRACT['watchdog_wall_bound_days']*86400;previous=None
 while time.monotonic()<deadline:
  try:
   result=once();event=meaningful(result)
   signature=hashlib.sha256(json.dumps(event,sort_keys=True).encode()).hexdigest()
   if signature!=previous:
    with (HERE/'PAPER_RESULTS_GOAL_EVENTS_V39.jsonl').open('a',encoding='utf8') as stream:
     stream.write(json.dumps(dict(epoch=time.time(),pid=os.getpid(),**event),ensure_ascii=False)+'\n')
    previous=signature
   if result['completion_check']['candidate_evidence_complete']:break
  except Exception as e:atomic(HERE/'PAPER_RESULTS_GOAL_MONITOR_ERROR_V39.json',dict(error=repr(e),epoch=time.time(),pid=os.getpid()))
  time.sleep(CONTRACT['interval_seconds'])
 lock.close()

if __name__=='__main__':main()
