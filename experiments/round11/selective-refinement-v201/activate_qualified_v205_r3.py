"""Activate only after complete planning agreement; never resume training."""
from pathlib import Path
import hashlib,json,os,signal,time,traceback
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'runtime-cache-v205';Q=S/'selective-refinement-qualification-v205';J=S/'jobs/M0-frozen-current-v205-final_test-H10'

def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 q=p.with_suffix('.activation-pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def state(**v):save(D/'ACTIVATION_STATUS.json',dict(v,pid=os.getpid(),epoch=time.time()))
def stop(*_):raise TimeoutError('Bounded optimization admission ended')

def main():
 if (D/'ACTIVATED.json').exists():print(json.dumps(read(D/'ACTIVATED.json')));return
 signal.signal(signal.SIGALRM,stop);signal.signal(signal.SIGTERM,stop);signal.alarm(1800)
 deadline=time.monotonic()+1500
 while True:
  status=read(Q/'FINAL_COMPARISON_STATUS.json') if (Q/'FINAL_COMPARISON_STATUS.json').exists() else {}
  if status.get('phase')=='requires_repair':raise RuntimeError('Native complete-MPPI comparison failed; optimization not activated')
  if status.get('phase')=='complete':break
  if time.monotonic()>deadline:raise TimeoutError('Comparison wait expired; no runtime change')
  state(phase='waiting_complete_MPPI_agreement',qualifier_phase=status.get('phase'));time.sleep(5)
 proof=read(Q/'candidate-COMPARISON.json');assert proof['all_passed']
 assert len(proof['comparisons'])==3 and all(x['feasibility_equal'] and x['action_max_difference']==0 and x['sequence_max_difference']==0 for x in proof['comparisons'])
 assert proof['reference_neural_state_unchanged'] and proof['candidate_neural_state_unchanged']
 assert read(D/'GPU_ROWWISE_CACHED_COMPARISON_R5.json')['all_passed']
 prepared=read(D/'PREPARED.json');plan=read(J/'plan.json');p=Path(prepared['package']['path'])
 assert sha(p/'source-manifest.json')==prepared['package']['sha256']==plan['package']['sha256']
 assert sha(J/'checkpoint.pt')==plan['checkpoint']['sha256']=='e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8'
 assert sha(J/'plan.json')==prepared['plan']['sha256']
 assert plan['episode_seeds']==read(S/'jobs/M0-frozen-current-v199-final_test-H10/plan.json')['episode_seeds']
 assert read(p/'source-manifest.json')['runtime_cache_v205']['selective_fine_enabled'] is False
 old_required=read(S/'REQUIRED_PHYSICS_PROFILE.json');old_active=read(S/'ACTIVE_EVALUATION_FAMILY.json')
 assert old_required['package']['sha256']=='6e5787d847a08b7a3105c11c975bc4f744076e6b720dcd89ed4152f38a83d14e'
 assert old_active['formal_job_names']=={'M0':'M0-frozen-current-v199-final_test-H10'}
 for name,v in [('PREVIOUS_REQUIRED_PHYSICS_PROFILE.json',old_required),('PREVIOUS_ACTIVE_EVALUATION_FAMILY.json',old_active)]:
  dest=D/name
  if dest.exists():assert read(dest)==v
  else:save(dest,v)
 amendment=dict(schema='qawm-execution-only-repair-v205',checkpoint=plan['checkpoint'],
  frozen_weights_selected_before_test=True,training_resumed=False,optimizer_updates=0,
  same_registered32_seeds=True,same_full_architecture_and_task_condition=True,
  same_success_criterion=True,selective_fine_enabled=False,publication_scope='Exact cached execution only',
  complete_MPPI_proof=dict(path=str(Q/'candidate-COMPARISON.json'),sha256=sha(Q/'candidate-COMPARISON.json')),
  original_trial_retained=str(S/'jobs/M0-frozen-current-v199-final_test-H10'),
  original_interruption='First assigned seed ended on storage EIO before task endpoint, no task SR committed. All161 controls and technical failure remain immutable.',
  task_failures_must_remain_in_denominator=True)
 save(D/'EVALUATION_RUNTIME_AMENDMENT.json',amendment)
 save(S/'ACTIVE_EVALUATION_FAMILY.json',dict(old_active,formal_job_names={'M0':J.name},runtime_repair_amendment=str(D/'EVALUATION_RUNTIME_AMENDMENT.json')))
 # Commit the eligibility switch last. Existing owner uses this one binding
 # to decide which immutable package can acquire the shared GPU lease.
 save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=plan['package'],reason='Qualified exact execution caches plus bounded I/O verification repair; same frozen520 weights/32 seeds',epoch=time.time()))
 result=dict(phase='qualified_runtime_activated',job=str(J),package=plan['package'],
  checkpoint=plan['checkpoint'],selective_fine_enabled=False,training_resumed=False,epoch=time.time())
 save(D/'ACTIVATED.json',result);state(**result);print(json.dumps(result))

if __name__=='__main__':
 try:main()
 except BaseException as error:state(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
