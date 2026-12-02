"""Seven-coordinate pose/finger projection for the existing six-DoF world model.

The old four-coordinate projection could translate but could not rotate an
estimated cube out of a small contact overlap. This preserves its constraints,
actuator bounds and mass/inertia metric while adding the missing three angular
coordinates. Every corrected pose is checked against the actual CAD again.
"""
from dataclasses import replace
from pathlib import Path
from types import MethodType
import hashlib,itertools,torch


def minimum_projection(A,b,inverse_metric,tolerance):
    from small_position_qp import PositionQPResult
    B,C,D=A.shape
    if C!=5 or D!=7:raise ValueError('Expected five constraints and seven coordinates')
    dtype=A.dtype;aa=A.double();bb=b.double();w=aa.new_tensor(inverse_metric)
    scale=(aa.square()*w).sum(-1).sqrt();an=aa/scale[...,None];bn=bb/scale
    proposals=[aa.new_zeros(B,1,D)];costs=[torch.where(bb.amax(-1)<=tolerance,aa.new_zeros(B),aa.new_full((B,),float('inf')))[:,None]]
    masks=[torch.zeros(B,1,C,device=A.device,dtype=torch.bool)]
    for n in range(1,C+1):
        ids=torch.tensor(tuple(itertools.combinations(range(C),n)),device=A.device,dtype=torch.long)
        active=an[:,ids];rhs=bn[:,ids];gram=(active*w)@active.transpose(-1,-2)
        rank=torch.linalg.eigvalsh((gram+gram.transpose(-1,-2))/2)[...,0]>1e-12
        safe=torch.where(rank[...,None,None],gram,torch.eye(n,device=A.device,dtype=gram.dtype))
        lam=torch.linalg.solve(safe,rhs[...,None]).squeeze(-1)
        x=(active*lam[...,None]).sum(-2)*w
        gap=torch.einsum('bkd,bcd->bkc',x,aa)-bb[:,None]
        valid=rank&(lam.amin(-1)>=-1e-11)&(gap.amin(-1)>=-tolerance)
        cost=.5*(x.square()/w).sum(-1)
        proposals.append(x);costs.append(torch.where(valid,cost,torch.full_like(cost,float('inf'))))
        mask=torch.zeros(len(ids),C,device=A.device,dtype=torch.bool);mask.scatter_(1,ids,True);masks.append(mask[None].expand(B,-1,-1))
    costs=torch.cat(costs,1);pick=costs.argmin(-1);cost=costs.gather(1,pick[:,None])[:,0];valid=torch.isfinite(cost)
    x=torch.cat(proposals,1).gather(1,pick[:,None,None].expand(-1,1,D))[:,0]
    x=torch.where(valid[:,None],x,torch.zeros_like(x))
    mask=torch.cat(masks,1).gather(1,pick[:,None,None].expand(-1,1,C))[:,0]
    violation=(bb-torch.einsum('bcd,bd->bc',aa,x)).clamp_min(0).amax(-1)
    return PositionQPResult(x.to(dtype),valid,mask,violation.to(dtype),cost.to(dtype))


def rotation_increment(theta,q):
    angle=theta.norm(dim=-1,keepdim=True)
    inc=torch.cat((torch.cos(angle/2),.5*torch.sinc(angle/(2*torch.pi))*theta),-1)
    aw,av=inc[:,:1],inc[:,1:];bw,bv=q[:,:1],q[:,1:]
    result=torch.cat((aw*bw-(av*bv).sum(-1,keepdim=True),aw*bv+bw*av+torch.cross(av,bv,dim=-1)),-1)
    return torch.nn.functional.normalize(result,dim=-1)


def left_jacobian(theta):
    a,b,c=theta.unbind(-1);z=torch.zeros_like(a)
    cross=torch.stack((z,-c,b,c,z,-a,-b,a,z),-1).reshape(-1,3,3)
    square=theta.square().sum(-1);angle=theta.norm(dim=-1)
    A=.5*torch.sinc(angle/(2*torch.pi)).square()
    safe=angle.clamp_min(1e-6)
    B=torch.where(square<1e-4,1/6-square/120+square.square()/5040,(angle-angle.sin())/safe.pow(3))
    return torch.eye(3,device=theta.device,dtype=theta.dtype)[None]+A[:,None,None]*cross+B[:,None,None]*(cross@cross)


def project_positions(self,state):
    ctx=self._position_context;s=self.position_specification;h=self.cfg.cube_half_side_m
    if ctx is None:raise RuntimeError('Actual actuator microstep context required')
    start=state.object_position_m;qstart=state.object_quaternion_wxyz;qa=state.finger_joint_position_m
    vertices,_=self._vertices(state);floor=(vertices[...,2]-self._surface(vertices,state)).amin(-1)
    lift=(-floor).clamp_min(0);anchor=start+torch.stack((torch.zeros_like(lift),torch.zeros_like(lift),lift),-1)
    lower=(ctx['lo']-qa).amax(-1)/h;upper=(ctx['hi']-qa).amin(-1)/h
    x=start.new_zeros(len(start),7);valid=ctx['input_valid'].clone();maximum=torch.zeros_like(lift)
    active=torch.zeros(len(start),5,device=start.device,dtype=torch.bool)
    # Cube inertia I=(2/3)*m*h^2. This is the original mass metric extended
    # consistently to angular coordinates; physical masses are unchanged.
    inverse=[1.,1.,1.,1.5,1.5,1.5,self.cfg.mass_kg/sum(s.finger_mass_kg)]
    iterations=0
    for _ in range(self._pose_position_iterations_v7):
        iterations+=1;trialq=qa+h*x[:,6,None];quat=rotation_increment(x[:,3:6],qstart)
        trial=replace(state,object_position_m=anchor+h*x[:,:3],object_quaternion_wxyz=quat,
            finger_tip_m=self._position_declared_tip(state,trialq),finger_joint_position_m=trialq)
        gaps,normals,lever=self._finger_contact(trial)
        vertices,vertex_lever=self._vertices(trial);floors=vertices[...,2]-self._surface(vertices,trial)
        support,index=floors.min(-1)
        # CAD is evaluated in the state's FP32 geometry. Stop at the existing
        # final CAD tolerance, while the FP64 linear QP keeps its tighter
        # algebraic tolerance. Repeating an accepted pose adds no constraint.
        settled=(gaps>=-s.geometry_tolerance_m).all(-1)&(support>=-s.geometry_tolerance_m)
        settled=settled&(x[:,6]>=lower-s.qp_tolerance_m/h)&(x[:,6]<=upper+s.qp_tolerance_m/h)
        if bool(settled.all()):break
        jac=left_jacobian(x[:,3:6])
        rotation=torch.einsum('bni,bij->bnj',torch.cross(lever/h,normals,dim=-1),jac)
        rows=torch.cat((normals,rotation,-(normals*ctx['axes']).sum(-1,keepdim=True)),2)
        floor_lever=vertex_lever.gather(1,index[:,None,None].expand(-1,1,3))[:,0]/h
        up=x.new_tensor([0.,0.,1.]).expand(len(x),3)
        floor_rot=torch.einsum('bi,bij->bj',torch.cross(floor_lever,up,dim=-1),jac)
        if hasattr(self,'_actual_pose_gap_angular_jacobian'):
            rotation,floor_rot=self._actual_pose_gap_angular_jacobian(state,anchor,qa,x,h)
            rows=torch.cat((normals,rotation,-(normals*ctx['axes']).sum(-1,keepdim=True)),2)
        floorrow=torch.cat((up,floor_rot,torch.zeros_like(lower)[:,None]),-1)[:,None]
        qrow=x.new_tensor([0.,0.,0.,0.,0.,0.,1.]).expand(len(x),1,7)
        A=torch.cat((rows,floorrow,qrow,-qrow),1)
        rhs=torch.cat(((rows*x[:,None]).sum(-1)-gaps/h,
            ((floorrow[:,0]*x).sum(-1)-support/h)[:,None],lower[:,None],-upper[:,None]),1)
        qp=minimum_projection(A,rhs,inverse,s.qp_tolerance_m/h)
        valid=valid&(settled|qp.valid)
        active=torch.where(settled[:,None],active,qp.active_constraints)
        maximum=torch.maximum(maximum,torch.where(settled,torch.zeros_like(maximum),qp.maximum_violation*h))
        # Other candidates must not restart an already converged nonlinear
        # projection. Each row uses exactly its own stopping iteration.
        direction=qp.displacement-x
        angular=direction[:,3:6].norm(dim=-1)
        fraction=torch.minimum(torch.ones_like(angular),.2/angular.clamp_min(1e-12))
        old_merit=torch.cat(((-gaps/h).clamp_min(0),(-support/h).clamp_min(0)[:,None],
            (lower-x[:,6]).clamp_min(0)[:,None],(x[:,6]-upper).clamp_min(0)[:,None]),-1).amax(-1)
        chosen=x;accepted=settled.clone()
        for shrink in [1.,.5,.25,.125,.0625,.03125,.015625]:
            proposal=x+(fraction*shrink)[:,None]*direction
            pq=qa+h*proposal[:,6,None]
            pose=replace(state,object_position_m=anchor+h*proposal[:,:3],
                object_quaternion_wxyz=rotation_increment(proposal[:,3:6],qstart),
                finger_tip_m=self._position_declared_tip(state,pq),finger_joint_position_m=pq)
            pg,_,_=self._finger_contact(pose);pv,_=self._vertices(pose)
            floor=(pv[...,2]-self._surface(pv,pose)).amin(-1)
            merit=torch.cat(((-pg/h).clamp_min(0),(-floor/h).clamp_min(0)[:,None],
                (lower-proposal[:,6]).clamp_min(0)[:,None],(proposal[:,6]-upper).clamp_min(0)[:,None]),-1).amax(-1)
            take=(~accepted)&qp.valid&((merit<old_merit*(1-1e-4*fraction*shrink))|(merit<=s.geometry_tolerance_m/h))
            chosen=torch.where(take[:,None],proposal,chosen);accepted=accepted|take
            if bool(accepted.all()):break
        moved=(chosen-x).abs().amax(-1)>0;x=chosen
        if not bool(moved.any()):break
    quat=rotation_increment(x[:,3:6],qstart);q=qa+h*x[:,6,None]
    yaw=torch.atan2(2*(quat[:,0]*quat[:,3]+quat[:,1]*quat[:,2]),1-2*(quat[:,2].square()+quat[:,3].square()))[:,None]
    result=replace(state,object_position_m=anchor+h*x[:,:3],object_quaternion_wxyz=quat,object_yaw_rad=yaw,
        finger_tip_m=self._position_declared_tip(state,q),finger_joint_position_m=q)
    gaps,_,_=self._gaps_complete(result);violation=(-gaps).clamp_min(0).amax(-1)
    travel=q-ctx['q_before'];tolerance=8*torch.finfo(x.dtype).eps*max(s.joint_upper_m,h)
    bound=torch.maximum((ctx['lo']-q).clamp_min(0),(q-ctx['hi']).clamp_min(0)).amax(-1)
    feasible=valid&(violation<=s.geometry_tolerance_m)&(bound<=tolerance)
    result=replace(result,finger_velocity_m_s=(result.finger_tip_m-ctx['tip_before'])/ctx['dt'])
    current=dict(feasible=feasible,qp_feasible=valid,maximum_violation_m=violation,maximum_qp_violation_m=maximum,
        joint_bound_violation_m=bound,q_correction_m=q-qa,total_q_travel_m=travel,total_q_speed_m_s=travel/ctx['dt'],
        total_tip_travel_m=result.finger_tip_m-ctx['tip_before'],object_correction_m=result.object_position_m-start,
        angular_correction_rad=x[:,3:6],maximum_angular_correction_rad=x[:,3:6].norm(dim=-1),
        kinematic_error_m=ctx['kinematic_error_m'],active_constraints=active,floor_initial_repair_m=lift,maximum_floor_repair_m=lift,
        maximum_object_correction_m=(result.object_position_m-start).norm(dim=-1),maximum_q_correction_m=(q-qa).abs(),
        projection_calls=torch.ones_like(feasible,dtype=torch.int64),pose_position_sqp_iterations=iterations)
    if self.last_position_audit is not None:
        old=self.last_position_audit
        current['feasible']=old['feasible']&feasible;current['qp_feasible']=old['qp_feasible']&valid
        for key in ['maximum_violation_m','maximum_qp_violation_m','joint_bound_violation_m','kinematic_error_m','maximum_floor_repair_m','maximum_object_correction_m','maximum_q_correction_m','maximum_angular_correction_rad']:
            if key in old:current[key]=torch.maximum(old[key],current[key])
        current['projection_calls']=old['projection_calls']+1
        current['maximum_absolute_q_speed_m_s']=torch.maximum(old.get('maximum_absolute_q_speed_m_s',old['total_q_speed_m_s'].abs()),current['total_q_speed_m_s'].abs())
    self.last_position_audit=current
    return result


def install(physics,iterations=12):
    if not 6<=iterations<=24:raise ValueError('Bounded complete pose-projection iteration count required')
    physics._project_positions=MethodType(project_positions,physics);physics._pose_position_iterations_v7=iterations
    return dict(schema='qawm-six-DoF-contact-position-projection-v7',coordinates=7,iterations=iterations,
        angular_coordinates_previously_missing=True,original_geometric_and_motor_tolerances_retained=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
