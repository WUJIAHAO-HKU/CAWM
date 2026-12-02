"""Check complete iteration fusion on real contact inputs and full rollouts."""
from pathlib import Path
import os,sys,json,time,fcntl,subprocess,signal,traceback,dataclasses
F=Path(__file__).parent;S=F.parent;P=S/'package-public-stop-recorded-v128';sys.path.insert(0,str(P))
status=dict(pid=os.getpid(),phase='queued',kernel_rows=[],world_rows=[],formal_SR=None,optimizer_updates=0)
def save(**kw):
 status.update(kw,epoch=time.time());q=F/'ITERATION_FUSION_STATUS.pending';q.write_text(json.dumps(status,indent=2));q.replace(F/'ITERATION_FUSION_STATUS.json')
def main():
 import torch
 torch.set_num_threads(1)
 plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+')
 while True:
  try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);break
  except BlockingIOError:save(phase='waiting_exclusive_native_GPU');time.sleep(10)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 from diagnostic_policy import DiagnosticPolicy
 from fused_contact_iterations_v138 import install
 package=DiagnosticPolicy(plan,device='cuda:0');model=package.model
 save(phase='constructing_verified_iteration_kernels')
 bundle=install(package);physics=model.physics;previous=physics._mathematical_core()
 from continuous_position import BoundedNeedleState
 from world_prior_observer import _process_type
 from estimated_contact_geometry_v12 import calibrated_type
 from compacted_adaptive_retry_v135 import clone
 def to(x):
  if torch.is_tensor(x):return x.to('cuda:0')
  if isinstance(x,dict):return {k:to(v) for k,v in x.items()}
  return x
 def belief(frame):
  d=torch.load(F/('belief-%03d.pt'%frame),weights_only=True,map_location='cpu');v=to(d['belief']);p=v.pop('physical');cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in p else BoundedNeedleState;v['physical']=cls(**p)
  obs=package.PublicObservation.from_dict(to(d['observation']),model.cfg.image_size);package._observability.update(obs);return _process_type()(**v)
 T=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
 records=[];capture=dict(active=True,index=0)
 def wrapped(*args):
  i=capture['index'];capture['index']+=1
  if capture['active'] and i in [0,25,49,50,100,249]:records.append(tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args))
  return previous(*args)
 physics._mathematical_core=lambda:wrapped
 with torch.no_grad():
  for frame,B in [(23,16),(28,1),(48,16)]:
   b=belief(frame);d=torch.load(T/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
   actions=b.hidden.new_tensor(d['planner_record']['planner']['iterations'][-1]['proposals'])[:,:1]
   if B==1:actions=b.hidden.new_tensor(d['planner_record']['planner']['returned_sequence'])[None,:1]
   capture['index']=0;save(phase='capturing_real_complete_solver_inputs',frame=frame,batch=B)
   model.imagine(b.repeat_interleave(B),actions)
  capture['active']=False
  seen=set();tests=[]
  for args in records:
   key=(len(args[0]),args[-1])
   if key not in seen:tests.append(args);seen.add(key)
  for index,args in enumerate(tests):
   save(phase='compiling_and_comparing_complete_iteration_cells',kernel_case=index,batch=len(args[0]),dt=args[-1])
   expected=bundle['previous'](*args);torch.cuda.synchronize()
   actual=bundle['kernel'](*args);torch.cuda.synchronize()
   equal=[torch.equal(x,y) for x,y in zip(expected,actual)]
   close=[torch.equal(x,y) if x.dtype==torch.bool else bool(torch.allclose(x,y,rtol=2e-5,atol=1e-15,equal_nan=True)) for x,y in zip(expected,actual)]
   row=dict(batch=len(args[0]),dt=args[-1],all_outputs_bitwise_equal=all(equal),all_outputs_close=all(close),
    output_equal=equal,output_close=close,max_errors=[None if x.dtype==torch.bool else float((x-y).abs().max()) for x,y in zip(expected,actual)])
   status['kernel_rows'].append(row)
   if not all(close):save(phase='iteration_kernel_rejected',receipt=bundle['receipt']);return
   def timing(fn):
    torch.cuda.synchronize();started=time.perf_counter()
    for _ in range(10):fn(*args)
    torch.cuda.synchronize();return (time.perf_counter()-started)/10
   row.update(reference_s=timing(bundle['previous']),fused_s=timing(bundle['kernel']))
   row['engineering_core_speedup']=row['reference_s']/row['fused_s'];save(phase='actual_iteration_kernel_passed',receipt=bundle['receipt'])
  module=next(sys.modules[c.__module__] for c in type(package.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
  for frame,H in [(23,1),(28,1),(48,1),(23,5),(28,5),(48,5)]:
   b=belief(frame);d=torch.load(T/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True);actions=b.hidden.new_tensor(d['planner_record']['planner']['iterations'][-1]['proposals'])[:,:H]
   save(phase='paired_full_world_prediction',frame=frame,horizon=H)
   def run(enabled):
    physics._iteration_fusion_enabled=enabled;torch.cuda.synchronize();started=time.perf_counter();p=model.imagine(clone(b).repeat_interleave(16),actions);torch.cuda.synchronize();return p,time.perf_counter()-started
   left,old_s=run(False);right,new_s=run(True)
   errors={}
   for key in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz','contact_probability','event_logits','reward','residual_impulse']:
    x,y=getattr(left,key),getattr(right,key);errors[key]=dict(bitwise_equal=torch.equal(x,y),close=bool(torch.allclose(x,y,rtol=2e-5,atol=1e-10,equal_nan=True)),max_abs_error=float((x-y).abs().max()))
   flags=torch.equal(left.step_validity,right.step_validity)
   budget=dataclasses.replace(package.planner.budget,horizon=H);ls,lv=module.trajectory_scores(left,budget);rs,rv=module.trajectory_scores(right,budget)
   score_diff=float((ls[lv]-rs[lv]).abs().max()) if bool(lv.any()) else 0.
   passed=flags and torch.equal(lv,rv) and all(v['close'] for v in errors.values()) and score_diff<=1e-4
   status['world_rows'].append(dict(frame=frame,horizon=H,reference_s=old_s,fused_s=new_s,engineering_speedup=old_s/new_s,
     feasibility_equal=bool(flags and torch.equal(lv,rv)),valid_score_max_abs_error=score_diff,errors=errors,accepted=bool(passed)))
   save(phase='complete_world_case_passed' if passed else 'full_world_iteration_fusion_rejected',receipt=bundle['receipt'])
   if not passed:return
   del left,right;torch.cuda.empty_cache()
  save(phase='complete',receipt=bundle['receipt'],logical_parameters=sum(p.numel() for p in model.parameters()),
    standalone_paper_latency_claim=False,actual_optimizer_updates=0,peak_reserved_bytes=torch.cuda.max_memory_reserved())
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded5400s iteration qualification')));signal.alarm(5400);main()
 except BaseException as e:save(phase='requires_repair',error=repr(e),traceback=traceback.format_exc());raise
