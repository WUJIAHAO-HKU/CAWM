"""Frozen model's own short imagined futures; never execute the ranked proposal."""
from pathlib import Path
import dataclasses,json,sys,time,traceback,hashlib,os
import torch,numpy as np
D=Path(__file__).resolve().parent
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
p=json.loads((R/'fixed10-matched-evaluation-v3-measurement-tolerance/jobs/M0-frozen-current-v213-final_test-H10/plan.json').read_text())
for name in ['model_source','runtime','framework','package']:sys.path.insert(0,p[name]['path'])
from variant_inference_factory_v2 import restore
from infeasible_prefix_pruning_v1 import install_model
torch.set_num_threads(1)
device='cpu'
chk=Path(p['checkpoint']['path']);assert hashlib.sha256(chk.read_bytes()).hexdigest()==p['checkpoint']['sha256']
model,_=restore(torch.load(chk,map_location='cpu',weights_only=True),runtime_path=p['runtime']['path'],
 runtime_sha256=p['runtime']['sha256'],variant_helper_path=p['ablation_helper']['path'],variant_helper_sha256=p['ablation_helper']['sha256'],
 expected_variant='M0',device=device,backend='tensor',allow_observer_migration=p.get('allow_observer_migration') is True)
model.eval();install_model(model)
from independent_adaptive_inference_v2 import install as install_adaptive
install_adaptive(model.physics,p['numerical_development']['selected_coarse_substep_s'])
def expand(b,k):
 if dataclasses.is_dataclass(b):return dataclasses.replace(b,**{v.name:expand(getattr(b,v.name),k) for v in dataclasses.fields(b)})
 if torch.is_tensor(b) and b.ndim and b.shape[0]==1:return b.repeat_interleave(k,dim=0)
 return b

from formal_mppi import mppi_update,trajectory_scores,MPPIBudget
def unpack(v):
 if isinstance(v,dict) and '_cls' in v:
  import importlib
  cls=getattr(importlib.import_module(v['_cls'][0]),v['_cls'][1]);return cls(**{k:unpack(x) for k,x in v['fields'].items()})
 return v
H,K=5,16
budget=MPPIBudget(horizon=H,candidates=K,iterations=1,noise_std=.38,temperature=1.)
def run(tick):
 t=tick/10;file=D/'snapshots'/f'b-{tick:03d}.pt'
 for _ in range(1500):
  if file.exists() and file.stat().st_size>1000:break
  time.sleep(2)
 belief=unpack(torch.load(file,map_location='cpu',weights_only=False))
 out=dict(t=t,H=H,K=K,source='Frozen M0 / offline MPPI',status='unready',best=-1)
 if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):return out
 rng=torch.Generator().manual_seed(44100+tick);eps=torch.randn(K,H,5,generator=rng)*.38
 for i in range(1,H):eps[:,i]=.65*eps[:,i-1]+(1-.65**2)**.5*eps[:,i]
 nominal=torch.zeros(H,5);actions=(nominal+eps).clamp(-1,1)
 pred=model.imagine(expand(belief,K),actions,mode='hybrid')
 def paths(pred):
  return dict(pos=pred.object_position_m.tolist(),orient=pred.object_quaternion_wxyz.tolist(),
    tool=torch.stack([st.finger_tip_m.mean(1) for st in pred.states],dim=1).tolist(),
    flags=pred.step_validity.tolist(),reward=pred.reward.reshape(len(pred.reward),-1).tolist())
 out.update(status='imagined',proposal=actions.tolist(),paths=paths(pred),initial=belief.physical.object_position_m[0].tolist(),
  tool=belief.physical.finger_tip_m.mean(1)[0].tolist(),mean=None)
 if pred.reward.shape[1]!=H:return out
 score,valid=trajectory_scores(pred,budget);out['scores']=score.tolist()
 if valid.any():
  out['best']=int(torch.where(valid,score,-torch.inf).argmax())
  u,w=mppi_update(actions,score,valid,1.,nominal=nominal,noise_std=.38)
  predmean=model.imagine(belief,u[None],mode='hybrid')
  out['mean']=paths(predmean);out['weights']=w.tolist()
 return out
if __name__=='__main__':
 for tick in map(int,sys.argv[1:]):
  with torch.inference_mode(): data=run(tick)
  tmp=D/f'm0-{tick}.tmp';tmp.write_text(json.dumps(data));tmp.replace(D/f'm0-{tick}.json');print(tick,data['status'],data['best'],flush=True)
