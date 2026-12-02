"""Development-only per-candidate SQP stop/fallback repair.

This is a newly versioned numerical executor, not an exact old-executor cache.
It keeps six SQP iterations, all CAD/support constraints and the same QP. Each
row follows the original singleton stopping/fallback rule. Formal v205 remains
unchanged; comparison against its old coupled batch outputs is not waived.
"""
import inspect,types
import torch
import rotational_position,full_support_position
from position_rowwise import install as rowwise
from independent_adaptive_inference_v2 import choose

def install(physics):
 receipt=rowwise(physics)
 binding=inspect.getclosurevars(physics._project_positions).nonlocals
 solver=binding['first_new'].__func__.__globals__['project7']
 def method(source,namespace):
  anchor="""   if bool((gaps>=-s.qp_tolerance_m).all() and (support_gap>=-s.qp_tolerance_m).all()
    and (scale*x[:,6]>=lower*scale-s.qp_tolerance_m).all() and (scale*x[:,6]<=upper*scale+s.qp_tolerance_m).all()):break"""
  assert source.count(anchor)==1
  source=source.replace(anchor,"""   ready=(gaps>=-s.qp_tolerance_m).all(-1)&(support_gap>=-s.qp_tolerance_m)&(scale*x[:,6]>=lower*scale-s.qp_tolerance_m)&(scale*x[:,6]<=upper*scale+s.qp_tolerance_m)
   eligible=getattr(self,'_position_eligible_v207',torch.ones_like(ready))
   live=torch.where((~ready)&eligible)[0]
   if len(live)==0:break""")
  anchor='qp=project7(A,b,inv,feasibility_tolerance=s.qp_tolerance_m/scale)'
  assert source.count(anchor)==1
  source=source.replace(anchor,'qp=project7(A.index_select(0,live),b.index_select(0,live),inv,feasibility_tolerance=s.qp_tolerance_m/scale)')
  source=source.replace('A=torch.cat((finger_rows,zrow,qrow,-qrow),1)',"A=torch.cat((finger_rows,zrow,qrow,-qrow),1)\n   if active.shape[1]!=A.shape[1]:active=torch.zeros(len(x),A.shape[1],device=x.device,dtype=torch.bool)")
  source=source.replace('valid=valid&qp.valid;active=qp.active_constraints','valid=valid.index_copy(0,live,valid[live]&qp.valid);active=active.index_copy(0,live,qp.active_constraints)')
  source=source.replace('qp_violation=torch.maximum(qp_violation,qp.maximum_violation*scale)','qp_violation=qp_violation.index_copy(0,live,torch.maximum(qp_violation[live],qp.maximum_violation*scale))')
  source=source.replace('q_rotated=rotation(q_rotated,qp.displacement[:,3:6]);x=x+qp.displacement','q_rotated=q_rotated.index_copy(0,live,rotation(q_rotated[live],qp.displacement[:,3:6]));x=x.index_copy(0,live,x[live]+qp.displacement)')
  source=source.replace('projection_calls=torch.ones_like(feasible,dtype=torch.int64))','projection_calls=torch.ones_like(feasible,dtype=torch.int64),primary_vertex_index=idx,support_vertex_count=int(vertices.shape[1]))')
  scope=dict(namespace,project7=solver)
  exec(compile(source,'<per-row-position-SQP-v207>','exec'),scope)
  return types.MethodType(scope['RotationalPosition']._project_positions,physics)
 first=method(inspect.getsource(rotational_position.RotationalPosition),rotational_position.__dict__)
 fallback=method(full_support_position.source,full_support_position.full.__globals__)
 stats=dict(calls=0,fallback_rows=0,all_batch_fallback_rows_avoided=0)
 original=physics._project_positions
 def project(state):
  if torch.is_grad_enabled():raise RuntimeError('v207 has no training admission')
  previous=physics.last_position_audit
  physics._position_eligible_v207=torch.ones(len(state.object_position_m),device=state.object_position_m.device,dtype=torch.bool)
  fast=first(state);fast_audit=physics.last_position_audit
  bad=(physics._gaps_complete(fast)[0]<-physics.position_specification.geometry_tolerance_m).any(-1)
  stats['calls']+=1
  # Use a common full-support diagnostic diagnostic layout so the original cumulative
  # feasibility audits can be merged without dropping any per-row result.
  active=fast_audit['active_constraints'];pad=torch.zeros(len(active),fast_audit['support_vertex_count']+4,device=active.device,dtype=torch.bool)
  pad[:,:2]=active[:,:2];pad[:,-2:]=active[:,3:]
  pad.scatter_(1,(2+fast_audit['primary_vertex_index'])[:,None],active[:,2:3])
  fast_audit=dict(fast_audit,active_constraints=pad)
  if not bool(bad.any()):physics.last_position_audit=fast_audit;return fast
  physics.last_position_audit=previous;physics._position_eligible_v207=bad
  try:
   full=fallback(state);full_audit=physics.last_position_audit
   result=choose(fast,full,~bad)
   physics.last_position_audit=choose(fast_audit,full_audit,~bad)
   physics.last_position_audit['per_row_full_support_fallback']=bad.detach()
   count=int(bad.sum());stats['fallback_rows']+=count;stats['all_batch_fallback_rows_avoided']+=len(bad)-count
   return result
  finally:physics._position_eligible_v207=None
 physics._project_positions=project;physics._position_independent_v207=stats
 return dict(rowwise_QP=receipt,per_row_projection=stats,development_only=True,formal_admitted=False)
