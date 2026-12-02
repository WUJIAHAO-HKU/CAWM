"""Fuse the original two tiny-QP tensor functions without changing contact equations."""
import hashlib,marshal,types
from pathlib import Path
import torch

def clone_function(function,overrides):
 namespace=dict(function.__globals__);namespace.update(overrides)
 copy=types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
 copy.__kwdefaults__=function.__kwdefaults__;return copy

def disable_triton_fp_fusion():
 import triton
 original=triton.compile;record=dict(calls=0,enable_fp_fusion=False)
 def compile_without_contract(src,target=None,options=None):
  value=dict(options or {},enable_fp_fusion=False);record['calls']+=1
  return original(src,target=target,options=value)
 triton.compile=compile_without_contract
 return record

class FusedTinyQPContact:
 def __init__(self,reference):
  self.reference=reference;self.calls=0;self.compiled_functions={};self.source_functions={}
  options={'triton.cudagraphs':False,'compile_threads':1,'max_autotune':False}
  for name in ['floor_normal_prepared','finger_normal_prepared']:
   raw=reference.__globals__[name]
   self.source_functions[name]=dict(name=raw.__qualname__,code_sha256=hashlib.sha256(marshal.dumps(raw.__code__)).hexdigest())
   self.compiled_functions[name]=torch.compile(raw,fullgraph=True,dynamic=False,options=options)
  function=clone_function(reference,self.compiled_functions)
  from cuda_graph_kernel import CapturedContactKernel
  self.graph=CapturedContactKernel(function,max_shapes=32)
  self.source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 def __call__(self,*args):
  if torch.is_grad_enabled():raise RuntimeError('This candidate is an inference executor; training is unchanged')
  self.calls+=1;return self.graph(*args)
