"""Candidate fallback: include every support vertex when one-plane SQP stalls."""
import inspect,types,torch
import rotational_position as base
from small_position_qp import minimum_metric_projection

text=inspect.getsource(minimum_metric_projection)
assert text.count('constraints>5 or dimension>4')==1
ns=dict(minimum_metric_projection.__globals__)
exec(compile(text.replace('constraints>5 or dimension>4','constraints>13 or dimension>7'),'<13-contact-rigid-position-QP>','exec'),ns)

source=inspect.getsource(base.RotationalPosition)
source=source.replace('torch.zeros(len(x),5,','torch.zeros(len(x),13,')
anchor="""   support_lever=vertex_levers[torch.arange(len(x),device=x.device),idx]/scale
   z=x.new_tensor([0.,0.,1.]).expand(len(x),3)
   zrow=torch.cat((z,torch.cross(support_lever,z,dim=-1),x.new_zeros(len(x),1)),-1)[:,None]"""
assert source.count(anchor)==1
source=source.replace(anchor,"""   support_lever=vertex_levers/scale
   z=x.new_tensor([0.,0.,1.]).expand(len(x),8,3)
   zrow=torch.cat((z,torch.cross(support_lever,z,dim=-1),x.new_zeros(len(x),8,1)),-1)""")
assert source.count('(-support_gap/scale)[:,None]')==1
source=source.replace('(-support_gap/scale)[:,None]','-support_gaps/scale')
globals_=dict(base.__dict__,project7=ns['minimum_metric_projection'])
exec(compile(source,'<all-eight-support-vertices>','exec'),globals_)
full=globals_['RotationalPosition']._project_positions

def install(model):
 receipt=base.install(model);physics=model.physics
 fast=physics._project_positions
 def project(state):
  old=physics.last_position_audit
  result=fast(state)
  if bool((physics._gaps_complete(result)[0]>=-physics.position_specification.geometry_tolerance_m).all()):return result
  physics.last_position_audit=old
  result=full(physics,state)
  physics.last_position_audit['all_support_vertices_fallback']=True
  return result
 physics._project_positions=project
 receipt.update(all_support_vertices_fallback=True,maximum_constraint_rows=13,admitted=False)
 return receipt
