"""Actual complete-model paired numerical/speed checks, one exclusive GPU."""
from pathlib import Path
import json,time,os,sys,fcntl,subprocess,hashlib,dataclasses,traceback,signal
F=Path(__file__).resolve().parent;S=F.parent;P=S/'package-transport-speed-v135'
sys.path.insert(0,str(P))
state=dict(pid=os.getpid(),phase='starting',rows=[],formal_SR=None,optimizer_updates=0)
def save(**values):
 state.update(values,epoch=time.time());p=F/'QUALIFICATION_STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(F/'QUALIFICATION_STATUS.json')
def main():
 plan=json.loads((F/'QUALIFICATION_PLAN.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
 assert not apps.strip(),'GPU occupied'
 import torch
 torch.set_num_threads(1);torch.manual_seed(0)
 from diagnostic_policy import DiagnosticPolicy
 from compacted_adaptive_retry_v135 import clone
 save(phase='restoring_complete_registered_M0',GPU_preflight=apps)
 package=DiagnosticPolicy(plan,device='cuda:0');model=package.model;physics=model.physics
 assert sum(p.numel() for p in model.parameters())==1098888
 def digest():
  h=hashlib.sha256()
  for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
  return h.hexdigest()
 before=digest();snapshots={};observations={};previous=None
 root=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
 selected=[0,20,23,25,28,48]
 save(phase='replaying_actual_public_observation_history')
 for i in range(max(selected)+1):
  values=torch.load(root/('public-observation-%03d.pt'%i),weights_only=True,map_location='cpu')
  o=package.PublicObservation.from_dict({k:v.to(package.device) for k,v in values.items()},model.cfg.image_size)
  package._observability.update(o)
  with torch.no_grad():previous=model.observe(o,previous,initial_velocity_is_known_zero=i==0)
  if i in selected:snapshots[i]=clone(previous);observations[i]=o
  save(phase='replaying_actual_public_observation_history',frame=i)
 module=next(sys.modules[c.__module__] for c in type(package.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
 def compare(left,right):
  report={};passed=True
  for field in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s','contact_probability','event_logits','reward','residual_impulse','step_validity']:
   a,b=getattr(left,field),getattr(right,field)
   same_shape=a.shape==b.shape
   if not same_shape:report[field]={'shape_equal':False};passed=False;continue
   exact=torch.equal(a,b);diff=float((a-b).abs().max()) if a.dtype!=torch.bool else None
   close=exact if a.dtype==torch.bool else bool(torch.allclose(a,b,rtol=2e-5,atol=1e-9,equal_nan=True))
   report[field]=dict(bitwise_equal=exact,close=close,max_abs_error=diff);passed=passed and close
  return passed,report
 def execute(belief,actions,enabled):
  physics._compacted_retry_enabled=enabled
  torch.cuda.synchronize();start=time.perf_counter()
  with torch.no_grad():prediction=model.imagine(clone(belief).repeat_interleave(len(actions)),actions)
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  return prediction,elapsed
 for H,frames in [(1,[0,20,23,25,28,48]),(5,[23,48])]:
  for frame in frames:
   package._observability.update(observations[frame]);belief=snapshots[frame]
   d=torch.load(root/'model-visualization'/('model-%03d.pt'%frame),weights_only=True,map_location='cpu')
   bank=d['planner_record']['planner']['iterations'][-1]['proposals']
   actions=belief.hidden.new_tensor(bank)[:,:H]
   save(phase='comparing_actual_candidate_bank',frame=frame,horizon=H)
   left,reference_s=execute(belief,actions,False)
   retries_before=physics._compacted_retry_stats['retries'];avoided_before=physics._compacted_retry_stats['original_fine_rows_avoided']
   right,candidate_cold_s=execute(belief,actions,True)
   okay,errors=compare(left,right)
   b=dataclasses.replace(package.planner.budget,horizon=H)
   with torch.no_grad():
    ls,lv=module.trajectory_scores(left,b);rs,rv=module.trajectory_scores(right,b)
   flags=bool(torch.equal(lv,rv));finite=torch.isfinite(ls)&torch.isfinite(rs)
   score_error=float((ls[finite]-rs[finite]).abs().max()) if bool(finite.any()) else 0.
   scores_close=bool(torch.equal(torch.isfinite(ls),torch.isfinite(rs))) and score_error<=1e-4
   best_equal=int(torch.argmax(torch.where(lv,ls,ls.new_full(ls.shape,-float('inf')))))==int(torch.argmax(torch.where(rv,rs,rs.new_full(rs.shape,-float('inf')))))
   row=dict(frame=frame,horizon=H,candidates=len(actions),all_outputs_close=okay,
    all_outputs_bitwise_equal=all(v.get('bitwise_equal',False) for v in errors.values()),errors=errors,
    feasibility_equal=flags,score_max_abs_error=score_error,top_candidate_equal=best_equal,
    reference_first_s=reference_s,candidate_first_s=candidate_cold_s,
    fine_retries=physics._compacted_retry_stats['retries']-retries_before,
    original_fine_rows_avoided=physics._compacted_retry_stats['original_fine_rows_avoided']-avoided_before)
   if not (okay and flags and scores_close and best_equal):
    state['rows'].append(row);save(phase='numerical_candidate_rejected');return
   # A warm repeat is an engineering comparison, not publication timing.
   del left,right
   left,reference_warm_s=execute(belief,actions,False)
   right,candidate_warm_s=execute(belief,actions,True)
   warm_ok,warm_errors=compare(left,right)
   row.update(reference_warm_s=reference_warm_s,candidate_warm_s=candidate_warm_s,
       engineering_speedup=reference_warm_s/candidate_warm_s,warm_outputs_close=warm_ok)
   state['rows'].append(row);save(phase='paired_actual_rollout_completed')
   if not warm_ok:save(phase='warm_numerical_candidate_rejected');return
   del left,right;torch.cuda.empty_cache()
 after=digest();assert before==after,'Weights changed'
 partial_cases=sum(r['original_fine_rows_avoided']>0 for r in state['rows'])
 assert partial_cases>0,'No actual compacted case was tested'
 save(phase='complete',neural_parameter_sha256=before,NN_weights_unchanged=True,
  logical_parameters=1098888,actual_compacted_cases=partial_cases,
  GPU=torch.cuda.get_device_name(),torch=str(torch.__version__),
  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
  forward_equivalence_only=True,QAT_training_untouched=True,standalone_paper_latency_claim=False,
  actual_optimizer_updates=0)
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded3600s qualification')));signal.alarm(3600);main()
 except BaseException as error:save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
