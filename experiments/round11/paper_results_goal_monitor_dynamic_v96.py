"""Monitor the active three-part goal, including actual paired QAT updates."""
from pathlib import Path
import hashlib,json,os,time
import paper_results_goal_monitor_v39 as base
from controller_status_io_v72 import atomic_json
base.atomic=atomic_json

HERE=Path(__file__).resolve().parent
base.TRAIN_CODE=base.TRAIN_CODE.replace('\nprint(json.dumps(out))',r'''
q=N/'QAT-fixed10-v44';out['QAT']={}
p=q/'OWNER_STATUS.json'
if p.exists():
 v=json.loads(p.read_text());actual=v.get('actual_status',{})
 out['QAT']={k:v.get(k) for k in ['pid','phase','gpu','stage','worker_pid','epoch','error']}
 out['QAT']['actual']={k:actual.get(k) for k in ['phase','actual_qat_optimizer_updates','profile_updates','calibration_accepted','complete','mechanism_support_complete','error']}
 out['QAT']['teacher']=v.get('teacher')
p=q/'QAT_EVALUATION_COMPLETE.json'
if p.exists():out['QAT']['evaluation_evidence']=json.loads(p.read_text())
d=Path('/opt/qawm-contact/round11/continuation600-v175')
if (d/'OWNER_STATUS.json').exists():
 out['continuation600']=json.loads((d/'OWNER_STATUS.json').read_text())
 out['continuation600']['target_protocol']=str(d/'PROTOCOL.json')
 for label,p in [('live_QAT',q/'fit/status.json'),('continued_QAT',d/'qat-fit/status.json')]:
  if p.exists():
   v=json.loads(p.read_text());out['continuation600'][label]={k:v.get(k) for k in ['phase','actual_qat_optimizer_updates','profile_updates','complete','error']}
print(json.dumps(out))''')

base.EVAL_CODE=base.EVAL_CODE.replace('\nprint(json.dumps(out))',r'''
family=json.loads((S/'ACTIVE_EVALUATION_FAMILY.json').read_text());out['active_family']=family
p=Path(family['path'])/'PUBLISHER_STATUS.json'
if p.exists():out['release_pipeline']=json.loads(p.read_text())

out['static_constraint_development']={}
J=S/'jobs'/family['development_job']
for p in J.glob('seed*/PAIRED_ATTEMPT.json'):
 a=json.loads(p.read_text());out['static_constraint_development'][p.parent.name]={k:a.get(k) for k in ['success','executed_controls','outcome','worker_exit_code']}
p=S/'QAT_FOLLOWUP_STATUS_V93.json'
if p.exists():out['precision_followup']=json.loads(p.read_text())

for label,pid in [('owner',out.get('active',{}).get('pid')),('worker',out.get('active',{}).get('worker_pid'))]:
 p=Path('/proc')/str(pid)/'cmdline';out.setdefault('live_processes',{})[label]={'pid':pid,'cmdline':p.read_bytes().decode(errors='replace').replace('\\x00',' ') if p.exists() else None}
pending=family.get('pending_handoff')
if pending:
 p=Path('/proc')/str(pending['pid'])/'cmdline';out['pending_handoff']={'contract':pending,'cmdline':p.read_bytes().decode(errors='replace').replace('\\x00',' ') if p.exists() else None}
 p=Path(pending['status'])
 if p.exists():
  v=json.loads(p.read_text());out['pending_handoff']['status']={k:v.get(k) for k in ['phase','pid','frame','batch','horizon','error','pipeline_activation_error','epoch']}
 p=Path(pending['path'])/'POST_PROOF_ACTIVATION_ERROR.json'
 if p.exists():out['pending_handoff']['activation_error']=json.loads(p.read_text())


print(json.dumps(out))''')

def cycle():
 result=base.once();result['schema']='qawm-active-three-part-goal-monitor-v69'
 family=result.get('evaluation',{}).get('active_family',{})
 if family:
  jobs=result.get('evaluation',{}).get('jobs',{})
  selected={v:jobs.get(tag) for v,tag in family['formal_job_names'].items()}
  complete=all(row and row['complete'] and row['source_package']==family['package'] for row in selected.values())
  main=selected.get('M0');meets=bool(main and main['complete'] and main['SR']>.8)
  result['active_formal_selection']=family['formal_job_names']
  result['completion_check'].update(selected_formal_jobs_complete=complete,main_model_SR=main['SR'] if main else None,
   main_model_meets_target=meets,candidate_evidence_complete=bool(complete and meets))

 result['app_goal_resume_pending_at_registration']=False
 result['active_goal_thread_id']='01a19d22-17c4-7450-84d5-190bd858f8fa'
 qat=result.get('training',{}).get('QAT',{})
 actual=qat.get('actual',{})
 counts=actual.get('actual_qat_optimizer_updates') or {}
 trained=all(counts.get(r)==300 for r in ['ordinary','contact']) and actual.get('complete') is True
 result['three_part_requirements']=dict(
  full_float_and_ablation_independent_results_ready=result['completion_check']['candidate_evidence_complete'],
  paired_QAT_training_complete=trained,
  QAT_independent_and_deployment_evidence_ready=bool(qat.get('evaluation_evidence',{}).get('complete')),
  all_requirements_candidate_ready=bool(result['completion_check']['candidate_evidence_complete'] and trained and qat.get('evaluation_evidence',{}).get('complete')),
  source_and_metric_review_still_required=True)
 continuation=result.get('training',{}).get('continuation600')
 if continuation:
  result['continuation600']=continuation
  result['three_part_requirements']['current_requested_float_updates']=600
  result['three_part_requirements']['current_requested_QAT_updates_per_recipe']=600
  result['three_part_requirements']['continuation600_training_complete']=continuation.get('phase')=='all_600_update_training_completed'
  result['three_part_requirements']['continuation600_fresh_evaluation_pending']=True
  result['three_part_requirements']['all_requirements_candidate_ready']=False
  if continuation.get('phase')=='requires_repair':
   result['actionable_errors'].append(dict(component='continuation600',error=continuation.get('error')))
 if qat.get('phase')=='requires_repair':result['actionable_errors'].append(dict(component='QAT',error=qat.get('error')))
 pending=result.get('evaluation',{}).get('pending_handoff',{})
 if pending.get('activation_error'):result['actionable_errors'].append(dict(component='precision_handoff',error=pending['activation_error']))
 if pending and not pending.get('cmdline') and not pending.get('status',{}).get('phase')=='complete':
  result['actionable_errors'].append(dict(component='precision_handoff',error='Owned handoff process is absent before completion',status=pending.get('status')))

 base.atomic(HERE/'PAPER_RESULTS_GOAL_MONITOR_V96.json',result)
 return result

if __name__=='__main__':
 deadline=time.monotonic()+7*86400;previous=None
 while time.monotonic()<deadline:
  try:
   result=cycle();event=base.meaningful(result)
   event.update(QAT=result.get('training',{}).get('QAT'),three_part_requirements=result['three_part_requirements'],
    release_pipeline=result.get('evaluation',{}).get('release_pipeline'))
   # Heartbeat timestamps are not meaningful notifications.
   if isinstance(event.get('QAT'),dict):event['QAT'].pop('epoch',None)
   if isinstance(event.get('release_pipeline'),dict):event['release_pipeline'].pop('epoch',None)
   signature=hashlib.sha256(json.dumps(event,sort_keys=True).encode()).hexdigest()
   if signature!=previous:
    with (HERE/'PAPER_RESULTS_GOAL_EVENTS_V96.jsonl').open('a',encoding='utf8') as stream:stream.write(json.dumps(dict(epoch=time.time(),pid=os.getpid(),**event),ensure_ascii=False)+'\n')
    previous=signature
   if result['three_part_requirements']['all_requirements_candidate_ready']:break
  except Exception as e:base.atomic(HERE/'PAPER_RESULTS_GOAL_MONITOR_ERROR_V96.json',dict(pid=os.getpid(),epoch=time.time(),error=repr(e)))
  time.sleep(60)
