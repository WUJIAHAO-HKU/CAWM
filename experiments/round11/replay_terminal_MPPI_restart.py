"""Actual terminal public observations, recorded candidate bank and new search."""
from pathlib import Path
import json,sys,time,os,traceback
D=Path(__file__).resolve().parent;R=D.parent;plan=json.loads((D/'plan.json').read_text())
sys.path.insert(0,str(D/'package'))
import torch
torch.set_num_threads(1)
from diagnostic_policy import DiagnosticPolicy
state=dict(phase='construct_actual_M0_terminal_catalogue_replay',pid=os.getpid(),optimizer_updates=0,executed_actions=0,formal_Task2_SR=None)
def save(**v):
 state.update(v,epoch=time.time());p=D/'REPLAY.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'REPLAY.json')
save()
try:
 policy=DiagnosticPolicy(plan,device='cuda:0');policy.reset(202610902)
 old=R/'intermediate-M0-H5-complete-native-v32-support-consistent-RGB/seed202610902'
 calls=[json.loads(x) for x in (old/'public-policy-calls.jsonl').read_text().splitlines()]
 assert len(calls)==27 and calls[-1]['failed']
 original_record=calls[-1]['planning_record'];fixture=original_record['iterations'][0]
 assert fixture['feasible_count']==0 and not any(fixture['feasible'])
 with torch.no_grad():
  belief=None
  for frame in range(27):
   raw=torch.load(old/('public-observation-%03d.pt'%frame),map_location='cpu',weights_only=True)
   o=policy.PublicObservation.from_dict({k:v.to('cuda:0') for k,v in raw.items()},512)
   policy._observability.update(o)
   belief=policy.model.observe(o,belief,initial_velocity_is_known_zero=(frame==0))
  assert belief.geometry_valid.all() and belief.velocity_valid.all()
  actions=belief.hidden.new_tensor(fixture['proposals']);mean=actions[0]
  assert bool(mean[-1].eq(0).all())
  policy.planner._warm_sequence=torch.cat((torch.zeros_like(mean[:1]),mean[:-1]),0)
  generator=torch.Generator(device='cuda:0').manual_seed(202610902)
  for _ in range(26):torch.randn(16,5,5,device='cuda:0',generator=generator)
  rng=generator.get_state().clone()
  from correlated_mppi_candidate import ar1_noise
  eps=torch.randn(16,5,5,device='cuda:0',generator=generator)
  regenerated=(mean[None]+ar1_noise(eps,.35,.8)).clamp(-1,1);regenerated[0]=mean
  difference=float((regenerated-actions).abs().max());generator.set_state(rng)
  save(phase='actual_M0_terminal_observation_and_rng_reconstructed',maximum_recorded_candidate_difference=difference,
       geometry_valid=belief.geometry_valid.tolist(),velocity_valid=belief.velocity_valid.tolist(),
       estimated_object_position_m=belief.physical.object_position_m.tolist(),
       estimated_object_velocity_m_s=belief.physical.object_velocity_m_s.tolist())
  assert difference<=5e-7,'Actual old candidate bank was not reproduced; no RNG substitution allowed'
  torch.cuda.synchronize();started=time.perf_counter()
  try:
   action,record=policy.planner._bounded_feasibility_restart_core(belief,generator=generator)
  except Exception as error:
   torch.cuda.synchronize()
   save(phase='actual_terminal_replay_still_failed',error=repr(error),planning_record=getattr(error,'record',None),
        wall_s=time.perf_counter()-started,development_native_restart_admitted=False)
   raise
  torch.cuda.synchronize()
  restart=record['bounded_search_restart'];first=restart['banks'][0]['record']
  recovered=first.get('outcome')=='no_feasible_candidates' and restart['restarts_used']==1
  assert record['returned_feasible'] and record['returned_mean_re_evaluated']
  save(phase='full_model_restarted_search_returns_valid_action' if recovered else 'actual_old_failure_not_reproduced_but_full_model_plan_valid',
       old_failure_reproduced=first.get('outcome')=='no_feasible_candidates',recovery_via_restart=recovered,
       learned_model_action=action.tolist(),planning_record=record,wall_s=time.perf_counter()-started,
       development_native_restart_admitted=True,scope='Read-only observed development prefix; no simulator truth, actions, training or formal result')
except BaseException as error:
 if state['phase']!='actual_terminal_replay_still_failed':save(phase='failed',error=repr(error),traceback=traceback.format_exc())
 raise
