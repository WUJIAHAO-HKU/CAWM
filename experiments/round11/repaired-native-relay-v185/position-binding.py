"""Install the checkpoint-bound solver in both planning comparison engines."""
from pathlib import Path
from types import SimpleNamespace
import hashlib,sys

def install_pair(model,reference,payload,plan,verify_file):
 lineage=payload.get('rigid_position600_v182')
 if not lineage:raise RuntimeError('This package requires a repaired-v182 checkpoint')
 if lineage['protocol_sha256']!=plan['uniform_training_protocol']['sha256']:
  raise RuntimeError('Training/inference protocol mismatch')
 admission=lineage['model_receipts'][-1]['position_solver']['admission']
 keys={'rotational_position.py':'position_source_sha256','full_support_position.py':'support_source_sha256'}
 bound={}
 for name,key in keys.items():
  path=verify_file(plan['position_solver_bindings'][name])
  if hashlib.sha256(path.read_bytes()).hexdigest()!=admission[key]:raise RuntimeError('Training/inference position program differs:'+name)
  bound[name]=path
 from full_support_position import install
 for name,path in bound.items():
  module=sys.modules[name[:-3]]
  if Path(module.__file__).resolve()!=path.resolve():raise RuntimeError('Wrong position module imported')
 primary=install(model)
 proxy=SimpleNamespace(physics=reference,named_parameters=model.named_parameters)
 comparison=install(proxy)
 primary.update(admitted=True,scope='same checkpoint-bound transition in reference and accelerated planners')
 comparison.update(admitted=True)
 receipt=dict(schema='qawm-uniform-position-inference-v182',primary=primary,reference=comparison,
  source_bindings={name:admission[key] for name,key in keys.items()},neural_weights_unchanged=True,
  both_engines_use_same_repaired_equations=True)
 model.integrated_physics_provenance['rigid_position_v182']=receipt
 return receipt
