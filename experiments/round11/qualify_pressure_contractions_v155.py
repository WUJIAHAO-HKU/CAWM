"""Queued numerical and warm-time qualification; never interrupts live control."""
from pathlib import Path
import dataclasses,fcntl,json,os,signal,subprocess,sys,time,traceback
F=Path(__file__).parent;S=F.parent
P=S/'package-resilient-transport-v147'
sys.path[:0]=[str(P),str(F)]
from native_output_io import install as output_resilience
output_resilience(F)
status=dict(pid=os.getpid(),phase='queued',cases=[],formal_SR=None,actual_actions_executed=0)
def save(**kw):
 status.update(kw,epoch=time.time());p=F/'PRESSURE_QUALIFICATION.pending';p.write_text(json.dumps(status,indent=2));p.replace(F/'PRESSURE_QUALIFICATION.json')
def clone(value):
 import torch
 if torch.is_tensor(value):return value.clone()
 if dataclasses.is_dataclass(value):return dataclasses.replace(value,**{f.name:clone(getattr(value,f.name)) for f in dataclasses.fields(value)})
 if isinstance(value,dict):return {k:clone(v) for k,v in value.items()}
 if isinstance(value,list):return [clone(v) for v in value]
 return value
def main():
 import torch
 torch.set_num_threads(1)
 plan=json.loads((S/'jobs/M0-resilient-transport-v147-development-H10/plan.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+');deadline=time.time()+7*3600;last=0
 save(phase='blocking_queue_after_current_trial',queue_deadline_epoch=deadline,
      does_not_interrupt_current_trial=True,NN_weights_frozen=True)
 fcntl.flock(lease,fcntl.LOCK_EX)
 cleanup_deadline=time.time()+90
 while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=15).strip():
  if time.time()>cleanup_deadline:raise TimeoutError('GPU still occupied after exclusive lease acquisition')
  time.sleep(2)
 signal.alarm(2100)
 from diagnostic_policy import DiagnosticPolicy
 policy=DiagnosticPolicy(plan,device='cuda:0');model=policy.model
 from fused_pressure_contractions_v155 import install
 bundle=install(policy)
 from continuous_position import BoundedNeedleState
 from estimated_contact_geometry_v12 import calibrated_type
 from world_prior_observer import _process_type
 def to(value):
  if torch.is_tensor(value):return value.to('cuda:0')
  if isinstance(value,dict):return {k:to(v) for k,v in value.items()}
  return value
 def restore(frame):
  payload=torch.load(S/'transport-speed-v135'/('belief-%03d.pt'%frame),map_location='cpu',weights_only=True)
  fields=to(payload['belief']);physical=fields.pop('physical')
  cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in physical else BoundedNeedleState
  fields['physical']=cls(**physical)
  observation=policy.PublicObservation.from_dict(to(payload['observation']),model.cfg.image_size);policy._observability.update(observation)
  return _process_type()(**fields)
 module=next(sys.modules[c.__module__] for c in type(policy.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
 source=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101/model-visualization'
 tolerances=dict(object_position_m=1e-8,object_velocity_m_s=1e-7,object_quaternion_wxyz=1e-5,
  contact_probability=1e-5,event_logits=1e-5,reward=1e-5,residual_impulse=1e-18)
 with torch.no_grad():
  for frame,H in [(0,1),(23,1),(28,1),(48,1),(0,3),(23,3),(28,3),(23,5),(28,5),(48,5)]:
   save(phase='paired_full_world_forecast',frame=frame,horizon=H,receipt=bundle['receipt'])
   belief=restore(frame);data=torch.load(source/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
   actions=belief.hidden.new_tensor(data['planner_record']['planner']['iterations'][-1]['proposals'])[:,:H]
   budget=dataclasses.replace(policy.planner.budget,horizon=H)
   def run(enabled):
    model.physics._pressure_contraction_enabled=enabled;torch.cuda.synchronize();started=time.perf_counter()
    p=model.imagine(clone(belief).repeat_interleave(len(actions)),actions,mode='hybrid');s,v=module.trajectory_scores(p,budget)
    torch.cuda.synchronize();return p,s,v,time.perf_counter()-started
   left,ls,lv,old_cold=run(False);right,rs,rv,new_cold=run(True)
   errors={}
   for key,tolerance in tolerances.items():
    a,b=getattr(left,key),getattr(right,key)
    err=float((a[lv]-b[lv]).abs().max()) if bool(lv.any()) else 0.
    errors[key]=dict(max_abs_error_on_finally_valid_trajectories=err,allowed=tolerance,passed=err<=tolerance)
   same=torch.equal(lv,rv);score_err=float((ls[lv]-rs[lv]).abs().max()) if bool(lv.any()) else 0.
   mean_error=0.
   if same and bool(lv.any()):
    ma,_=module.mppi_update(actions,ls,lv,budget.temperature,nominal=actions[0],noise_std=budget.noise_std)
    mb,_=module.mppi_update(actions,rs,rv,budget.temperature,nominal=actions[0],noise_std=budget.noise_std)
    mean_error=float((ma[0]-mb[0]).abs().max())
   accepted=same and all(e['passed'] for e in errors.values()) and score_err<=1e-4 and mean_error<=5e-6
   row=dict(frame=frame,horizon=H,final_candidate_validity_equal=same,valid_count=int(lv.sum()),
    valid_score_max_abs_error=score_err,MPPI_first_action_max_abs_error=mean_error,errors=errors,accepted=accepted,
    original_cold_s=old_cold,candidate_cold_s=new_cold,invalid_future_states_not_used_for_decisions=True)
   status['cases'].append(row)
   if not accepted:save(phase='numerical_candidate_not_admitted');return
   del left,right
   _,_,_,old_warm=run(False);_,_,_,new_warm=run(True)
   row.update(reference_warm_s=old_warm,candidate_warm_s=new_warm,warm_speedup=old_warm/new_warm)
   save(phase='full_world_case_passed')
  save(phase='complete',logical_parameters=sum(p.numel() for p in model.parameters()),
   receipt=bundle['receipt'],standalone_paper_latency_claim=False,optimizer_updates=0,
   GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),peak_reserved_bytes=torch.cuda.max_memory_reserved())
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded qualification expired')))
  signal.alarm(7*3600+2100);main()
 except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
