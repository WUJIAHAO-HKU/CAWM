"""Candidate rigid-body position stabilization with rotational degrees of freedom.

Same CAD gaps, support, finger stroke/speed bounds and six SQP iterations.
The metric includes solid-cube inertia instead of forcing a rotated cube to
escape the gripper by translation alone. Not admitted without replay/AD checks.
"""
from dataclasses import replace
import inspect,torch,types
from Mini.contact_physics_v1.native_model.model import _quaternion_multiply
from small_position_qp import minimum_metric_projection

# Same exact active-set solver, extended from four to seven generalized DOFs.
_text=inspect.getsource(minimum_metric_projection)
assert _text.count('dimension>4')==1
_ns=dict(minimum_metric_projection.__globals__)
exec(compile(_text.replace('dimension>4','dimension>7'),'<seven-DOF-position-QP>','exec'),_ns)
project7=_ns['minimum_metric_projection']

def rotation(q,theta):
 angle=theta.norm(dim=-1,keepdim=True)
 dq=torch.cat(((angle*.5).cos(),theta*(.5*torch.sinc(angle/(2*torch.pi)))),-1)
 result=_quaternion_multiply(dq,q)
 return result/result.norm(dim=-1,keepdim=True).clamp_min(1e-12)

class RotationalPosition:
 def _project_positions(self,state):
  ctx=self._position_context;s=self.position_specification
  if ctx is None:raise RuntimeError('Projection requires actuator context')
  scale=self.cfg.cube_half_side_m;p0=state.object_position_m;q0=state.object_quaternion_wxyz
  vertices,_=self._vertices(state);floor=(vertices[...,2]-self._surface(vertices,state)).amin(-1)
  lift=(-floor).clamp_min(0);anchor=p0+torch.stack((torch.zeros_like(lift),torch.zeros_like(lift),lift),-1)
  q_anchor=state.finger_joint_position_m;axes=ctx['axes']
  lower=(ctx['lo']-q_anchor).amax(-1)/scale;upper=(ctx['hi']-q_anchor).amin(-1)/scale
  x=p0.new_zeros(len(p0),7);valid=ctx['input_valid'].clone();q_rotated=q0
  active=torch.zeros(len(x),5,device=x.device,dtype=torch.bool);qp_violation=torch.zeros_like(lift)
  # Cube I/(m*r^2)=2/3; translations and shared finger displacement use r units.
  inv=x.new_tensor([1.,1.,1.,1.5,1.5,1.5,self.cfg.mass_kg/sum(s.finger_mass_kg)])
  def trial(xx):
   q=q_anchor+scale*xx[:,6,None]
   return replace(state,object_position_m=anchor+scale*xx[:,:3],object_quaternion_wxyz=q_rotated,
    finger_tip_m=self._position_declared_tip(state,q),finger_joint_position_m=q)
  for _ in range(s.iterations):
   current=trial(x);gaps,normals,levers=self._finger_contact(current)
   vertices,vertex_levers=self._vertices(current);support_gaps=vertices[...,2]-self._surface(vertices,current)
   support_gap,idx=support_gaps.min(-1)
   if bool((gaps>=-s.qp_tolerance_m).all() and (support_gap>=-s.qp_tolerance_m).all()
    and (scale*x[:,6]>=lower*scale-s.qp_tolerance_m).all() and (scale*x[:,6]<=upper*scale+s.qp_tolerance_m).all()):break
   finger_rows=torch.cat((normals,torch.cross(levers/scale,normals,dim=-1),-(normals*axes).sum(-1,keepdim=True)),2)
   support_lever=vertex_levers[torch.arange(len(x),device=x.device),idx]/scale
   z=x.new_tensor([0.,0.,1.]).expand(len(x),3)
   zrow=torch.cat((z,torch.cross(support_lever,z,dim=-1),x.new_zeros(len(x),1)),-1)[:,None]
   qrow=x.new_tensor([0.,0.,0.,0.,0.,0.,1.]).expand(len(x),1,7)
   A=torch.cat((finger_rows,zrow,qrow,-qrow),1)
   # Local tangent corrections accumulate on the rigid-body manifold. A
   # fixed-anchor solve oscillates when the supporting cube vertex changes.
   b=torch.cat((-gaps/scale,(-support_gap/scale)[:,None],
    (lower-x[:,6])[:,None],(x[:,6]-upper)[:,None]),1)
   qp=project7(A,b,inv,feasibility_tolerance=s.qp_tolerance_m/scale)
   valid=valid&qp.valid;active=qp.active_constraints
   qp_violation=torch.maximum(qp_violation,qp.maximum_violation*scale)
   q_rotated=rotation(q_rotated,qp.displacement[:,3:6]);x=x+qp.displacement
  result=trial(x);gaps,_,_=self._gaps_complete(result);violation=(-gaps).clamp_min(0).amax(-1)
  travel=result.finger_joint_position_m-ctx['q_before'];tolerance=8*torch.finfo(x.dtype).eps*max(s.joint_upper_m,scale)
  bound_error=torch.maximum((ctx['lo']-result.finger_joint_position_m).clamp_min(0),(result.finger_joint_position_m-ctx['hi']).clamp_min(0)).amax(-1)
  feasible=valid&(violation<=s.geometry_tolerance_m)&(bound_error<=tolerance)
  result=replace(result,finger_velocity_m_s=(result.finger_tip_m-ctx['tip_before'])/ctx['dt'])
  current=dict(feasible=feasible,qp_feasible=valid,maximum_violation_m=violation,maximum_qp_violation_m=qp_violation,
   joint_bound_violation_m=bound_error,q_correction_m=result.finger_joint_position_m-q_anchor,total_q_travel_m=travel,
   total_q_speed_m_s=travel/ctx['dt'],total_tip_travel_m=result.finger_tip_m-ctx['tip_before'],object_correction_m=result.object_position_m-p0,
   kinematic_error_m=ctx['kinematic_error_m'],active_constraints=active,floor_initial_repair_m=lift,maximum_floor_repair_m=lift,
   maximum_object_correction_m=(result.object_position_m-p0).norm(dim=-1),maximum_q_correction_m=(result.finger_joint_position_m-q_anchor).abs(),
   maximum_rotation_correction_rad=x[:,3:6].norm(dim=-1),projection_calls=torch.ones_like(feasible,dtype=torch.int64))
  if self.last_position_audit is not None:
   old=self.last_position_audit;current['feasible']=old['feasible']&feasible;current['qp_feasible']=old['qp_feasible']&valid
   for k in ['maximum_violation_m','maximum_qp_violation_m','joint_bound_violation_m','kinematic_error_m','maximum_floor_repair_m','maximum_object_correction_m','maximum_q_correction_m','maximum_rotation_correction_rad']:
    current[k]=torch.maximum(old.get(k,torch.zeros_like(current[k])),current[k])
   current['projection_calls']=old['projection_calls']+1
   current['maximum_absolute_q_speed_m_s']=torch.maximum(old.get('maximum_absolute_q_speed_m_s',old['total_q_speed_m_s'].abs()),current['total_q_speed_m_s'].abs())
  self.last_position_audit=current
  return result

def install(model):
 before=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
 model.physics.__class__=type('RotationalPosition'+type(model.physics).__name__,(RotationalPosition,type(model.physics)),{})
 # The admitted executor also installs instance-bound methods; explicitly bind
 # this new mathematical candidate instead of letting the old method shadow it.
 model.physics._project_positions=types.MethodType(RotationalPosition._project_positions,model.physics)
 assert model.physics._project_positions.__func__ is RotationalPosition._project_positions
 assert before==[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
 return dict(schema='qawm-rigid-body-position-candidate-v181',generalized_dof=7,cube_inertia_metric=True,
  neural_architecture_changed=False,force_and_joint_bounds_changed=False,solver_iterations_changed=False,admitted=False)
