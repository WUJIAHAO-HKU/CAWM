"""Prioritize completed-model evaluation; never interrupt an assigned episode."""
from pathlib import Path
import json,time,os,traceback

S=Path(__file__).resolve().parent
deadline=time.time()+7*86400
def read(p):return json.loads(Path(p).read_text())
def save(p,value):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(value,indent=2));q.replace(p)
while time.time()<deadline:
 try:
  marked=[];previous=[];assigned=[]
  for J in (S/'jobs').glob('*-synchronous-*'):
   if not (J/'plan.json').exists():continue
   plan=read(J/'plan.json')
   if plan.get('split')!='development' or not plan.get('repaired_training_provenance'):continue
   if (J/'DEVELOPMENT_SUPERSEDED.json').exists():previous.append(J.name);continue
   if any(J.glob('ASSIGNED-*.json')) or any(J.glob('seed*/ATTEMPT_STARTED.json')):
    assigned.append(J.name);continue
   receipt=read(J/'training-receipt.json');counts=receipt['actual_phase_updates']
   if all(counts.get('H'+str(h))==100 for h in [1,5,10]):continue
   value=dict(schema='qawm-unstarted-intermediate-evaluation-deferred-v36',job=J.name,
    reason='Prioritize the prespecified complete100/100/100checkpoints; earlier development grasp/place feasibility has been demonstrated',
    actual_training_counts=counts,checkpoint=plan['checkpoint'],
    policy_outcomes_inspected_for_this_checkpoint=False,assigned_episode_interrupted=False,
    checkpoint_plan_and_all_results_preserved=True,not_a_task_failure_or_success=True,epoch=time.time())
   save(J/'DEVELOPMENT_SUPERSEDED.json',value);marked.append(J.name)
  save(S/'FINAL_MODEL_EVAL_PRIORITY_V36_STATUS.json',dict(schema='qawm-final-model-evaluation-priority-v36',
    pid=os.getpid(),phase='prioritizing_prespecified_complete_models',newly_deferred=marked,
    previously_deferred=previous,assigned_jobs_unchanged=assigned,
    complete_model_final_test_jobs_unchanged=True,training_dataset_and_endpoint_unchanged=True,
    formal_SR=None,epoch=time.time()))
  time.sleep(30)
 except Exception as error:
  save(S/'FINAL_MODEL_EVAL_PRIORITY_V36_STATUS.json',dict(pid=os.getpid(),phase='retry',error=repr(error),traceback=traceback.format_exc(),epoch=time.time()))
  time.sleep(30)
