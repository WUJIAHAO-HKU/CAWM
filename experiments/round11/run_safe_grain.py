"""Full scientific entry point with reference-checked precision boundaries."""
import hashlib,json,os
from pathlib import Path
import runpy,sys

B=Path('/opt/qawm-contact');R=B/'round11/matched-contact-campaign-v3'
os.environ.update(CC=str(B/'toolchains/gcc9-ubuntu20-v1/cc'),
 TORCHINDUCTOR_CACHE_DIR=str(B/'round11/reference-grain-inductor-cache'),TORCHINDUCTOR_COMPILE_THREADS='1')
entry=Path(sys.argv[1]);arguments=sys.argv[2:]
sys.path[:0]=[str(entry.parent),str(R/'source'),str(B/'round5/integrated-release-v6'),str(B/'source-v4-kernel5')]
import torch,integrated_entry
from safe_grain_physics import SafeGrainPhysics
from exact_repair_exit import install as install_repair
output=Path(arguments[arguments.index('--output')+1]);prepare_original=integrated_entry.prepare_integrated_model
save_original=torch.save;handles=[]
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
launcher_sha=sha(__file__)

def prepare(model,*args,**kwargs):
 result=prepare_original(model,*args,**kwargs)
 before=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
 kernel=SafeGrainPhysics(model.physics,output)
 model.physics._mathematical_core=lambda:kernel
 def receipt(value):
  output.mkdir(parents=True,exist_ok=True)
  (output/'REPAIR_AD_EQUIVALENCE.json').write_text(json.dumps(value,indent=2))
 repair=install_repair(model.physics,enable_training=True,comparison_callback=receipt)
 after=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
 if before!=after:raise RuntimeError('Execution backend changed NN parameter inventory')
 handles.append((kernel,repair));return result

def save(payload,*args,**kwargs):
 if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
  payload=dict(payload,training_backend_provenance=dict(
   backend='Precision-preserving small-QP fusion; reference fallback on failed numerical/VJP check',
   launcher_source_sha256=launcher_sha,helper_sha256=sha(B/'round11/safe_grain_physics.py'),
   repair_helper_sha256=sha(B/'round11/exact_repair_exit.py'),neural_architecture_changed=False,
   snapshots=[dict(kernel=k.snapshot(),repair=repair) for k,repair in handles]))
 return save_original(payload,*args,**kwargs)

integrated_entry.prepare_integrated_model=prepare;torch.save=save
sys.argv=[str(entry),*arguments];runpy.run_path(str(entry),run_name='__main__')
