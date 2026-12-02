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
def expand(b,k):
 if dataclasses.is_dataclass(b):return dataclasses.replace(b,**{v.name:expand(getattr(b,v.name),k) for v in dataclasses.fields(b)})
 if torch.is_tensor(b) and b.ndim and b.shape[0]==1:return b.repeat_interleave(k,dim=0)
 return b
def proposals(t):
 # Normalized 5-D action in the original model. Deterministic proposal bank.
 moves=[[0,0,0,0,0],[0,0,.4,0,0],[.32,0,-.25,0,0],[.36,0,0,0,0],
        [0,0,0,0,-.40],[0,0,0,0,.40],[-.20,.18,.1,0,0],[.20,-.12,-.1,0,0]]
 return torch.tensor(moves,dtype=torch.float32)[:,None].expand(-1,3,-1).clone()
ticks=[int(x) for x in sys.argv[1:]] or [120,187,195,209,225]
with (D/f'm0_sample_{ticks[0]}.jsonl').open('w') as f,torch.inference_mode():
 for tick in ticks:
  if tick in globals().setdefault('seen',set()):continue
  seen.add(tick);file=D/'snapshots'/f'b-{tick:03d}.pt'
  for _ in range(160):
   if file.is_file() and file.stat().st_size>1000:break
   time.sleep(2)
  belief=torch.load(file,map_location=device,weights_only=False)
  t=tick/10;out=dict(t=t,checkpoint=p['checkpoint']['sha256']);a=proposals(t);start=time.monotonic()
  if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):
   out.update(status='perception only')
  else:
   try:
    pred=model.imagine(expand(belief,len(a)),a,mode='hybrid')
    out.update(status='imagined',p=pred.object_position_m.tolist(),flags=pred.step_validity.tolist(),
      reward=pred.reward.reshape(len(a),-1).tolist(),initial=belief.physical.object_position_m[0].tolist(),
      actions=a.tolist())
   except Exception as ex:
    out.update(status='failed',error=repr(ex));traceback.print_exc()
  out['wall_s']=time.monotonic()-start;f.write(json.dumps(out)+'\n');f.flush()
  print(t,out['status'],out['wall_s'],flush=True)
