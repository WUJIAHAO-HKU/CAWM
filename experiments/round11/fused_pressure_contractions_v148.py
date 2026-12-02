"""Fuse FP64 length-three pressure dot products; retain all pressure supports.

No contact, active set, tolerance, friction iteration or model is removed.
This standalone candidate is disabled until full-world numerical qualification.
"""
from pathlib import Path
import hashlib,inspect,types,torch

def optimized_pressure(reference):
 source=inspect.getsource(reference)
 replacements={
  "slack = torch.einsum('bni,bi->bn', a, y) + bias":
   "slack = a[...,0]*y[:,None,0] + a[...,1]*y[:,None,1] + a[...,2]*y[:,None,2] + bias",
  "algebraic = torch.einsum('bsni,bi->bsn', mapping, b)":
   "algebraic = mapping[...,0]*b[:,None,None,0] + mapping[...,1]*b[:,None,None,1] + mapping[...,2]*b[:,None,None,2]"}
 for old,new in replacements.items():
  if source.count(old)!=1:raise RuntimeError('Frozen pressure function differs: '+old)
  source=source.replace(old,new,1)
 namespace=dict(reference.__globals__)
 exec(compile(source,'<pressure-length3-contractions-v148>','exec'),namespace)
 return namespace[reference.__name__]

def clone_function(function,overrides):
 namespace=dict(function.__globals__);namespace.update(overrides)
 result=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
 result.__kwdefaults__=function.__kwdefaults__;return result

class FusedPressureCore:
 def __init__(self,reference):
  floor=reference.__globals__['floor_normal_prepared']
  pressure=floor.__globals__['secondary_pressure']
  changed=clone_function(floor,{'secondary_pressure':optimized_pressure(pressure)})
  options={'triton.cudagraphs':False,'compile_threads':1,'max_autotune':False}
  functions={'floor_normal_prepared':torch.compile(changed,fullgraph=True,dynamic=False,options=options),
   'finger_normal_prepared':torch.compile(reference.__globals__['finger_normal_prepared'],fullgraph=True,dynamic=False,options=options)}
  from cuda_graph_kernel import CapturedContactKernel
  self.graph=CapturedContactKernel(clone_function(reference,functions),max_shapes=32)
  self.receipt=dict(schema='qawm-pressure-length3-contractions-v148',
   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
   pressure_reference_source_sha256=hashlib.sha256(inspect.getsource(pressure).encode()).hexdigest(),
   physical_pressure_supports=256,friction_iterations=16,normal_iterations=24,
   physical_constraints_removed=0,NN_modules_removed=0,precision_of_physical_math_unchanged=True,
   transformation='Two length3einsum contractions become explicit elementwise sums; same remaining pressure solve')
 def __call__(self,*args):return self.graph(*args)

def install(policy):
 physics=policy.model.physics;previous=physics._mathematical_core()
 if hasattr(physics,'_pressure_contraction_candidate'):raise RuntimeError('Fresh physical engine required')
 cells=dict(zip(previous.__code__.co_freevars,previous.__closure__ or ()))
 raw=cells.get('raw')
 raw=raw.cell_contents if raw is not None else getattr(previous,'reference',getattr(previous,'function',None))
 if not callable(raw):raise RuntimeError('Original complete mathematical core unavailable')
 kernel=FusedPressureCore(raw);physics._pressure_contraction_enabled=False
 def execute(*args):
  if torch.is_grad_enabled():raise RuntimeError('This candidate is inference-only; no training VJP was changed')
  return kernel(*args) if physics._pressure_contraction_enabled else previous(*args)
 physics._mathematical_core=lambda:execute
 physics._pressure_contraction_candidate=kernel.receipt
 return dict(previous=previous,raw=raw,kernel=kernel,receipt=kernel.receipt)
