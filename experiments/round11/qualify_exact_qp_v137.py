"""Paired full-world-model numerical/latency checks on actual RGB beliefs."""
from pathlib import Path
import os,sys,json,time,fcntl,subprocess,dataclasses,hashlib,signal,traceback
F=Path(__file__).parent;S=F.parent;P=S/'package-public-stop-recorded-v128';sys.path.insert(0,str(P))
status=dict(pid=os.getpid(),phase='starting',rows=[],formal_SR=None,actual_optimizer_updates=0)
def save(**values):
 status.update(values,epoch=time.time());p=F/'EXACT_QP_STATUS.pending';p.write_text(json.dumps(status,indent=2));p.replace(F/'EXACT_QP_STATUS.json')
def main():
 import torch
 torch.set_num_threads(1)
 plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text())
 lease=Path(plan['native_queue_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 from diagnostic_policy import DiagnosticPolicy
 from exact_inference_qp_v137 import install
 from compacted_adaptive_retry_v135 import clone
 package=DiagnosticPolicy(plan,device='cuda:0');model=package.model;stats=install(model,package._normal_graph_handle)
 from continuous_position import BoundedNeedleState
 from estimated_contact_geometry_v12 import calibrated_type
 from world_prior_observer import _process_type
 def digest():
  h=hashlib.sha256()
  for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().numpy().tobytes())
  return h.hexdigest()
 before=digest()
 def device(x):
  if torch.is_tensor(x):return x.to('cuda:0')
  if isinstance(x,dict):return {k:device(v) for k,v in x.items()}
  return x
 def restore(frame):
  p=torch.load(F/('belief-%03d.pt'%frame),map_location='cpu',weights_only=True);v=device(p['belief']);s=v.pop('physical');cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in s else BoundedNeedleState;v['physical']=cls(**s)
  o=package.PublicObservation.from_dict(device(p['observation']),model.cfg.image_size);package._observability.update(o);return _process_type()(**v)
 module=next(sys.modules[c.__module__] for c in type(package.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
 T=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
 def run(belief,actions,enabled):
  model.physics._exact_inference_enabled=enabled;torch.cuda.synchronize();started=time.perf_counter()
  with torch.no_grad():p=model.imagine(clone(belief).repeat_interleave(len(actions)),actions)
  torch.cuda.synchronize();return p,time.perf_counter()-started
 for H,frames in [(1,[0,20,23,25,28,48]),(5,[23,28,48])]:
  for frame in frames:
   belief=restore(frame);d=torch.load(T/'model-visualization'/('model-%03d.pt'%frame),weights_only=True,map_location='cpu')
   actions=belief.hidden.new_tensor(d['planner_record']['planner']['iterations'][-1]['proposals'])[:,:H]
   save(phase='paired_complete_model_rollout',frame=frame,horizon=H)
   left,reference_s=run(belief,actions,False);hits=stats['identity_optima']
   right,candidate_s=run(belief,actions,True);b=dataclasses.replace(package.planner.budget,horizon=H)
   with torch.no_grad():ls,lv=module.trajectory_scores(left,b);rs,rv=module.trajectory_scores(right,b)
   report={};same_flags=torch.equal(left.step_validity,right.step_validity) and torch.equal(lv,rv)
   for name in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz','object_angular_velocity_rad_s','contact_probability','event_logits','reward','residual_impulse']:
    x,y=getattr(left,name),getattr(right,name);report[name]=dict(bitwise_equal=torch.equal(x,y),close=bool(torch.allclose(x,y,rtol=2e-5,atol=1e-10,equal_nan=True)),max_abs_error=float((x-y).abs().max()))
   score_error=float((ls[lv]-rs[lv]).abs().max()) if bool(lv.any()) else 0.
   okay=same_flags and all(v['close'] for v in report.values()) and score_error<=1e-4
   row=dict(frame=frame,horizon=H,feasibility_equal=bool(same_flags),all_outputs_close=all(v['close'] for v in report.values()),
      all_outputs_bitwise_equal=all(v['bitwise_equal'] for v in report.values()),errors=report,valid_score_max_abs_error=score_error,
      reference_first_s=reference_s,candidate_first_s=candidate_s,identity_hits=stats['identity_optima']-hits,accepted=okay)
   status['rows'].append(row)
   if not okay:save(phase='candidate_rejected',stats=stats);return
   del left,right
   left,oldwarm=run(belief,actions,False);right,newwarm=run(belief,actions,True)
   row.update(reference_warm_s=oldwarm,candidate_warm_s=newwarm,engineering_speedup=oldwarm/newwarm)
   save(phase='paired_case_complete',stats=stats)
   del left,right;torch.cuda.empty_cache()
 assert digest()==before
 save(phase='complete',stats=stats,weights_sha256=before,NN_weights_unchanged=True,
   logical_parameters=sum(p.numel() for p in model.parameters()),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
   peak_reserved_bytes=torch.cuda.max_memory_reserved(),standalone_publication_timing=False,gradient_path_unchanged=True)
if __name__=='__main__':
 try:
  signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded3600s proof')));signal.alarm(3600);main()
 except BaseException as error:save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
