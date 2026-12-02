from pathlib import Path
from dataclasses import fields
import json,sys,torch
B=Path('/opt/qawm-contact');F=B/'round11/rigid-position600-v182';D=Path(__file__).resolve().parent
cfg=json.loads((F/'PROTOCOL.json').read_text());sys.path.insert(0,cfg['model_source']['path'])
torch.set_num_threads(1)
from full_model import restore_full_model
payload=torch.load(F/'exports/M0/USER_FROZEN_V199/checkpoint.pt',map_location='cpu',weights_only=True)
m=restore_full_model(payload,runtime_path=cfg['runtime']['path'],runtime_sha256=cfg['runtime']['sha256'],device='cpu',backend='tensor').eval()
from cad_needle_physics import NeedlePhysicalState
def info(v):
 if torch.is_tensor(v):return dict(type='tensor',shape=list(v.shape))
 if isinstance(v,dict):return {k:info(x) for k,x in v.items()}
 return type(v).__name__
r=dict(physics=type(m.physics).__name__,attributes={k:info(v) for k,v in vars(m.physics).items()},state_fields=[f.name for f in fields(NeedlePhysicalState)],
    unbound_reference=str(getattr(m.physics,'_adaptive_numerical_reference_step',None)),step=str(m.physics.step),CUDA_initialized=torch.cuda.is_initialized())
(D/'INTROSPECTION.json').write_text(json.dumps(r,indent=2));print(json.dumps(r))
