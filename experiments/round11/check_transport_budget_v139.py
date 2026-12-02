"""Bounded full-model H3 budget check on recorded public beliefs; not task SR."""
from pathlib import Path
import dataclasses,fcntl,json,os,signal,subprocess,sys,time,traceback
F=Path(__file__).parent;S=F.parent
P=S/'package-public-stop-recorded-v128'
sys.path[:0]=[str(P),str(S/'transport-speed-v135')]
status=dict(pid=os.getpid(),phase='starting',cases=[],formal_SR=None)
def save(**kw):
 status.update(kw,epoch=time.time());q=F/'BUDGET_CHECK.pending';q.write_text(json.dumps(status,indent=2));q.replace(F/'BUDGET_CHECK.json')
def main():
 import torch
 torch.set_num_threads(1)
 from transport_retention_cost_v137 import RetentionCost,values,install
 # Unit examples verify the cost cannot invent an action or penalize closing,
 # support contact, or release directly above the visually estimated target.
 class State:
  def __init__(self,z,xy):
   self.object_position_m=torch.tensor([[xy,0.,z]])
 class Physics:
  def gaps_and_normals(self,s):
   return torch.cat([torch.zeros(1,2),s.object_position_m[:,2:3]],1),None,None
 settings=RetentionCost(weight=10.)
 actions=torch.zeros(1,1,5);actions[:,:,4]=.5
 target=torch.zeros(1,3)
 lifted=State(30e-6,100e-6);supported=State(0.,100e-6);over_goal=State(30e-6,0.)
 positive=float(values([lifted],lifted,actions,target,Physics(),settings))
 assert positive>0
 assert float(values([supported],supported,actions,target,Physics(),settings))==0
 assert float(values([over_goal],over_goal,actions,target,Physics(),settings))==0
 closed=actions.clone();closed[:,:,4]=-.5
 assert float(values([lifted],lifted,closed,target,Physics(),settings))==0
 assert float(values([lifted],lifted,actions,target,Physics(),RetentionCost(weight=0.)))==0
 # Cost uses the PRE-action state: a proposed future landing cannot erase the
 # cost of opening while currently transporting the unsupported object.
 assert torch.equal(values([supported],lifted,actions,target,Physics(),settings),values([lifted],lifted,actions,target,Physics(),settings))
 assert float(actions[0,0,4])==.5
 save(phase='CPU_cost_checks_passed',unit_tests=7,example_opening_penalty=positive)
 plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+')
 while True:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:save(phase='waiting_exclusive_GPU');time.sleep(10)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 from diagnostic_policy import DiagnosticPolicy
 policy=DiagnosticPolicy(plan,device='cuda:0');model=policy.model
 # Replay-only horizon view; the subsequent native package independently
 # freezes and validates H3 in its own immutable manifest and cohort contract.
 policy.planner.budget=dataclasses.replace(policy.planner.budget,horizon=3)
 plan['budget']['horizon']=3
 receipt=install(policy,settings)
 from continuous_position import BoundedNeedleState
 from estimated_contact_geometry_v12 import calibrated_type
 from world_prior_observer import _process_type
 def to(x):
  if torch.is_tensor(x):return x.to('cuda:0')
  if isinstance(x,dict):return {k:to(v) for k,v in x.items()}
  return x
 module=next(sys.modules[c.__module__] for c in type(policy.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
 source=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101/model-visualization'
 with torch.no_grad():
  for frame in [0,23,28]:
   d=torch.load(S/'transport-speed-v135'/('belief-%03d.pt'%frame),weights_only=True,map_location='cpu')
   v=to(d['belief']);p=v.pop('physical');cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in p else BoundedNeedleState
   v['physical']=cls(**p);belief=_process_type()(**v)
   observation=policy.PublicObservation.from_dict(to(d['observation']),model.cfg.image_size);policy._observability.update(observation)
   saved=torch.load(source/('model-%03d.pt'%frame),weights_only=True,map_location='cpu')['planner_record']['planner']
   actions=belief.hidden.new_tensor(saved['iterations'][-1]['proposals'])[:,:3]
   mean=belief.hidden.new_tensor(saved['returned_sequence'])[None,:3]
   row=dict(frame=frame,budget=dict(plan['budget']))
   for name,bank in [('candidate_bank',actions),('returned_sequence',mean)]:
    save(phase='checking_complete_H3_world_rollout',frame=frame,kind=name)
    torch.cuda.synchronize();started=time.perf_counter()
    prediction=model.imagine(belief.repeat_interleave(len(bank)),bank,mode='hybrid')
    scores,valid=module.trajectory_scores(prediction,policy.planner.budget)
    torch.cuda.synchronize();elapsed=time.perf_counter()-started
    assert torch.isfinite(prediction.transport_retention_cost).all()
    assert torch.isfinite(scores[valid]).all()
    row[name]=dict(wall_s=elapsed,feasible_count=int(valid.sum()),sequences=len(bank),evaluated_horizon=int(prediction.reward.shape[1]),cost_max=float(prediction.transport_retention_cost.max()))
    del prediction
   row['bank_plus_returned_wall_s']=sum(row[k]['wall_s'] for k in ['candidate_bank','returned_sequence'])
   status['cases'].append(row);save(phase='full_H3_case_completed')
 save(phase='complete',logical_parameters=sum(p.numel() for p in model.parameters()),cost_receipt=receipt,
  all_architecture_modules_and_physics_constraints_retained=True,standalone_paper_latency_claim=False,
  actual_executed_task_actions=0,scope='Development replay of saved candidate banks, not an MPPI task success result')
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded1800s budget check')));signal.alarm(1800);main()
 except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
