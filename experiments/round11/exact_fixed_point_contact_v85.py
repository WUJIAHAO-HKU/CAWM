"""Skip only provably redundant inference iterations after exact state equality.

The original update statements, friction/normal limits, forces and constraints
remain unchanged. Once every carried tensor is bitwise unchanged, repeating
that deterministic update cannot change the result. Training keeps all original
iterations: a value fixed point alone does not prove equal derivatives.
"""
from contextlib import contextmanager
from pathlib import Path
import builtins,hashlib,inspect,linecache,textwrap,types
import torch
from fused_tiny_qp_candidate_v76 import FusedTinyQPContact

@contextmanager
def record_dynamic_source():
 original=builtins.compile
 def capture(source,filename,*args,**kwargs):
  result=original(source,filename,*args,**kwargs)
  if isinstance(source,str) and str(filename).startswith('<'):
   linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
  return result
 builtins.compile=capture
 try:yield
 finally:builtins.compile=original

def signature(code):
 return (code.co_code,code.co_names,code.co_varnames,code.co_freevars,
  tuple(signature(x) if isinstance(x,types.CodeType) else x for x in code.co_consts))

def same_state(previous,current):
 # Every listed tensor is replaced functionally by the original iteration.
 # No numerical tolerance or contact/physics threshold participates here.
 value=torch.ones((),device=current[0].device,dtype=torch.bool)
 for left,right in zip(previous,current):value=value&(left==right).all()
 return bool(value)

class ExactFixedPointContact(FusedTinyQPContact):
 def __init__(self,reference):
  super().__init__(reference)
  raw=textwrap.dedent(inspect.getsource(reference))
  free=dict(zip(reference.__code__.co_freevars,(c.cell_contents for c in (reference.__closure__ or ()))))
  if not free:raise RuntimeError('Expected the original frozen configuration closure')
  params=','.join(free)
  def prepare(body,namespace,prefix):
   source=prefix+'def _factory('+params+'):\n'+textwrap.indent(body,'    ')+'\n    return '+reference.__name__+'\n'
   exec(compile(source,'<qawm-original-contact-fixed-point-inference-v85>','exec'),namespace)
   return namespace['_factory'](**free)
  base=None;prefix_used=None
  for prefix in ['', 'import torch\nimport torch.nn.functional as F\n']:
   candidate=prepare(raw,dict(reference.__globals__),prefix)
   if signature(candidate.__code__)==signature(reference.__code__):base=candidate;prefix_used=prefix;break
  if base is None:raise RuntimeError('Reconstructed tensor function differs from the actual original bytecode schema')
  tokens=['    for _ in range(c.contact_solver_iterations):\n','    for _ in range(c.contact_normal_projection_iterations):\n',
          '    return velocity,omega/side,']
  if any(raw.count(t)!=1 for t in tokens):raise RuntimeError('Unexpected contact iteration structure; do not bypass a physical path')
  first=raw.index(tokens[0]);second=raw.index(tokens[1]);end=raw.index(tokens[2])
  self.fixed_point_stats=dict(calls=0,friction_iterations=0,normal_iterations=0,friction_exact_exits=0,normal_exact_exits=0,
   inference_only=True,complete_carried_state=['velocity','omega','normal_impulse','tangent_impulse','valid_all'],
   unchanged_original_update_bytecode_schema_verified=True,comparison='exact equality; no tolerance',
   original_iteration_upper_bounds_retained=True,training_gradient_path_changed=False)
  carried='(velocity,omega,normal_impulse,tangent_impulse,valid_all)'
  def phase(block,token,name):
   body=block[len(token):]
   return (token+'        _previous_fp_state='+carried+'\n'+body+
    "        _fixed_point_stats['"+name+"_iterations']+=1\n"+
    '        if _same_fixed_point_state(_previous_fp_state,'+carried+'):\n'+
    "            _fixed_point_stats['"+name+"_exact_exits']+=1\n            break\n")
  modified=raw[:first]+phase(raw[first:second],tokens[0],'friction')+phase(raw[second:end],tokens[1],'normal')+raw[end:]
  namespace=dict(reference.__globals__);namespace.update(self.compiled_functions)
  namespace.update(_same_fixed_point_state=same_state,_fixed_point_stats=self.fixed_point_stats)
  self.function=prepare(modified,namespace,prefix_used)
  self.original_function_source_sha256=hashlib.sha256(raw.encode()).hexdigest()
  self.parent_source_sha256=self.source_sha256
  self.source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 def __call__(self,*args):
  if torch.is_grad_enabled():raise RuntimeError('Exact value fixed-point exits are inference-only; original training VJP is retained')
  self.calls+=1;self.fixed_point_stats['calls']+=1
  return self.function(*args)
