"""Causal TRAIN-only prediction trace; never supplies actions to a native policy."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
from pathlib import Path
from types import MethodType
import sys,json,time,traceback
import torch
torch.set_num_threads(1)
G=Path(__file__).resolve().parent;S=G.parent/'fixed10-matched-evaluation-v3-measurement-tolerance'
plan=json.loads((S/'jobs/M0-grasp-repaired-v22r2-U10/plan.json').read_text());plan['inference_backend']='tensor'
sys.path.insert(0,plan['package']['path'])
from diagnostic_policy import DiagnosticPolicy
report=dict(scope='TRAIN successful-demo forecast trace, not native task result',controls=[])
def val(v):
 if torch.is_tensor(v):return v.detach().cpu().tolist()
 if isinstance(v,(list,tuple)):return [val(x) for x in v]
 if isinstance(v,dict):return {k:val(x) for k,x in v.items()}
 return v
def save(phase,**kw):
 for name,v in [('GRASP_LONG_SEGMENT_V30_STATUS.json',dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw)),('GRASP_LONG_SEGMENT_V30.json',report)]:
  p=G/name;q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
try:
 save('loading_complete_model')
 policy=DiagnosticPolicy(plan,device='cpu');m=policy.model;m.eval();p=m.physics;p.compile_geometry=False;p._geometry_core=None
 from residual_force_normalization_v30 import install as normalize_load
 report['force_normalization']=normalize_load(m)
 raw=torch.load(G.parent/'full-task-60substep-data-v1/episodes/202611030002/episode-202611030002.pt',map_location='cpu',weights_only=True,mmap=True)
 previous=None;policy._temporal_RGB_tracker.anchor=None
 for t in range(9):
  o=policy.PublicObservation.from_dict({k:v[t:t+1] for k,v in raw['observations'].items()},512);policy._observability.update(o)
  with torch.no_grad():previous=m.observe(o,previous,initial_velocity_is_known_zero=previous is None)
 reference=p.step
 def step(self,state,action,*args,**kw):
  before=val(self.gaps_and_normals(state)[0]);initial=val(state.object_position_m)
  result=reference(state,action,*args,**kw)
  physical,used=result
  record=dict(action=val(action),before_gaps_m=before,after_gaps_m=val(self.gaps_and_normals(physical)[0]),
   before_position_m=initial,after_position_m=val(physical.object_position_m),quaternion=val(physical.object_quaternion_wxyz),
   finger_q_m=val(physical.finger_joint_position_m),commanded_aperture_m=val(physical.commanded_aperture_m),
   finger_tip_m=val(physical.finger_tip_m),velocity_m_s=val(physical.object_velocity_m_s),
   contact_solution=val(self.last_contact_solution_live),audit=val(self.last_integrated_physics_audit))
  report['controls'].append(record);save('tracing_original_successful_actions',completed=len(report['controls']));return result
 p.step=MethodType(step,p)
 with torch.no_grad():prediction=m.imagine(previous,raw['actions'][8:24][None],mode='hybrid')
 report['validity']=val(prediction.step_validity);save('complete')
except BaseException as e:save('failed',error=repr(e),traceback=traceback.format_exc());raise
