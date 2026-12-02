"""Complete unchanged world model, native tensor CPU backend engineering probe."""
from pathlib import Path
import sys,json,time,os,signal,fcntl,subprocess,torch
F=Path(__file__).parent;S=F.parent;P=S/'package-public-stop-recorded-v128';sys.path.insert(0,str(P))
def save(**value):
 value.update(pid=os.getpid(),epoch=time.time());(F/'CPU_PROBE_STATUS.json').write_text(json.dumps(value,indent=2))
torch.set_num_threads(1)
plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text());plan['inference_backend']='tensor'
lease=Path(plan['native_queue_lock']).open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
from diagnostic_policy import DiagnosticPolicy
save(phase='restoring_complete_CPU_world_model')
package=DiagnosticPolicy(plan,device='cpu');model=package.model
model.physics.compile_geometry=False
from continuous_position import BoundedNeedleState
from world_prior_observer import _process_type
from estimated_contact_geometry_v12 import calibrated_type
def restore(frame):
 payload=torch.load(F/('belief-%03d.pt'%frame),map_location='cpu',weights_only=True);values=payload['belief']
 state=values.pop('physical');cls=calibrated_type(BoundedNeedleState) if 'estimated_finger_gap_bias_m' in state else BoundedNeedleState
 values['physical']=cls(**state);belief=_process_type()(**values)
 o=package.PublicObservation.from_dict(payload['observation'],model.cfg.image_size)
 package._observability.update(o);return belief,o
root=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
results=[]
with torch.no_grad():
 for frame in [0,23,28,48]:
  belief,o=restore(frame);d=torch.load(root/'model-visualization'/('model-%03d.pt'%frame),map_location='cpu',weights_only=True)
  actions=torch.tensor(d['planner_record']['planner']['iterations'][-1]['proposals'],dtype=torch.float32)[:,:1]
  save(phase='actual_complete_CPU_H1',frame=frame,rows=results)
  started=time.perf_counter();prediction=model.imagine(belief.repeat_interleave(16),actions);elapsed=time.perf_counter()-started
  torch.save({k:getattr(prediction,k).cpu() for k in ['object_position_m','object_velocity_m_s','object_quaternion_wxyz','reward','step_validity']},F/('CPU_H1_%03d.pt'%frame))
  results.append(dict(frame=frame,horizon=1,candidates=16,complete_world_model_wall_s=elapsed,valid_candidates=int(prediction.step_validity.all(1).sum())))
  save(phase='actual_complete_CPU_H1_completed',frame=frame,rows=results)
  if elapsed>120:save(phase='CPU_too_slow_not_admitted',rows=results);raise SystemExit(0)
 belief,o=restore(48);before,_=restore(47)
 started=time.perf_counter();model.observe(o,before);observe_s=time.perf_counter()-started
 save(phase='complete',rows=results,CPU_threads=torch.get_num_threads(),logical_parameters=sum(p.numel() for p in model.parameters()),observe_s=observe_s,extra_model_layers=0,changed_equations_or_constraints=False,formal_latency_claim=False,actual_optimizer_updates=0)
