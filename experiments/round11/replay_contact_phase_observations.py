"""Causal replay of real development RGB history; never chooses task actions."""
from pathlib import Path
import json,os,sys,time,traceback
os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
import torch
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'package'))
from diagnostic_policy import DiagnosticPolicy
job=sys.argv[1];tag=job
plan=json.loads((D/'jobs'/job/'plan.json').read_text());plan['inference_backend']='tensor'
policy=DiagnosticPolicy(plan,device='cpu')
history=D/'jobs/M0-H1-U10/seed2026112101'
report=D/('RGB_HISTORY_'+tag+'.json');status_path=D/('RGB_HISTORY_'+tag+'_STATUS.json')
def scalar(x):return x.detach().cpu().tolist() if torch.is_tensor(x) else x
def save_status(**v):status_path.write_text(json.dumps(dict(v,epoch=time.time(),pid=os.getpid()),indent=2))
rows=[];previous=None;policy.reset(2026112101)
try:
 for path in sorted(history.glob('public-observation-*.pt')):
  raw=torch.load(path,map_location='cpu',weights_only=True);o=policy.PublicObservation.from_dict(raw,512)
  save_status(phase='replaying_real_public_RGB_history',frame=path.name,completed=len(rows))
  policy._observability.update(o)
  with torch.no_grad():b=policy.model.observe(o,previous,initial_velocity_is_known_zero=previous is None)
  v=dict(frame=int(path.stem.split('-')[-1]),geometry_valid=scalar(b.geometry_valid),fresh=scalar(b.fresh_geometry_valid),
   velocity_valid=scalar(b.velocity_valid),object_confidence=scalar(b.object_confidence),
   visibility_by_view=scalar(b.visibility_logits.sigmoid()),object_m=scalar(b.physical.object_position_m),
   measurement_age=scalar(b.object_measurement_age_steps),orientation_confidence=scalar(b.orientation_confidence),
   contact_rejection=policy._contact_RGB_observer['records'][-1:])
  prior=getattr(policy.model,'last_world_prior_observation_audit',{})
  v['world_prior']={k:scalar(x) for k,x in prior.items()}
  rows.append(v);previous=b
  report.write_text(json.dumps(dict(job=job,rows=rows,public_frames_only=True,task_actions_executed=False),indent=2))
 save_status(phase='complete',frames=len(rows),invalid_frames=[r['frame'] for r in rows if not all(r['geometry_valid'][0])])
except BaseException as e:save_status(phase='failed',error=repr(e),traceback=traceback.format_exc());raise
