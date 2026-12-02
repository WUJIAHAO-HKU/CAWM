"""Untrained QAWM-Contact for the native arm metal cube scene.

No Isaac import and no simulator-truth input.  Training and deployment are
intentionally separate from construction and shape-tested imagination.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .contracts import NativeCubeModelConfig, PublicObservation
from .physics import CubePhysics, PhysicalState

@dataclass
class Belief:
    physical: PhysicalState
    hidden: Tensor
    visual_features: Tensor
    goal_position_m: Tensor
    object_confidence: Tensor
    goal_confidence: Tensor
    geometry_uncertainty_m: Tensor
    graph_nodes: Tensor
    graph_edges: Tensor
    geometry_valid: Tensor | None = None
    orientation_confidence: Tensor | None = None

    def repeat_interleave(self,n):
        values={k:(None if getattr(self,k) is None else getattr(self,k).repeat_interleave(n,0))
                for k in self.__dataclass_fields__ if k!="physical"}
        return Belief(self.physical.repeat_interleave(n),**values)

@dataclass
class Prediction:
    object_position_m: Tensor
    object_velocity_m_s: Tensor
    contact_probability: Tensor
    event_probability: Tensor
    reward: Tensor
    uncertainty: Tensor
    residual_impulse: Tensor
    states: list[PhysicalState]
    final_belief: Belief
    object_quaternion_wxyz: Tensor | None = None
    object_angular_velocity_rad_s: Tensor | None = None

class SharedVision(nn.Module):
    def __init__(self, keypoint_kernel_size=1):
        super().__init__()
        self.features=nn.Sequential(
            nn.Conv2d(3,32,5,4,2),nn.SiLU(),
            nn.Conv2d(32,64,3,2,1),nn.SiLU(),
            nn.Conv2d(64,64,3,2,1),nn.SiLU())
        self.project=nn.Linear(64,512)
        self.keypoints=nn.Conv2d(64,2,1)  # object, visible target marker
        if keypoint_kernel_size not in (1, 5):
            raise ValueError("Keypoint head kernel must be 1 or 5")
        if keypoint_kernel_size == 5:
            # Preserve the original random stream and exact unfitted 1x1 map.
            original = self.keypoints
            with torch.random.fork_rng(devices=[]):
                expanded = nn.Conv2d(64, 2, 5, padding=2)
            with torch.no_grad():
                expanded.weight.zero_()
                expanded.weight[:, :, 2:3, 2:3].copy_(original.weight)
                expanded.bias.copy_(original.bias)
            self.keypoints = expanded

    def forward(self,rgb):
        B,V,C,H,W=rgb.shape
        if V!=2 or C!=3:
            raise ValueError("Two RGB views required")
        feature=self.features(rgb.reshape(B*V,C,H,W).float()/255.)
        pooled=self.project(feature.mean((-1,-2))).reshape(B,V,512)
        heatmap=self.keypoints(feature).reshape(B,V,2,*feature.shape[-2:])
        return pooled,heatmap

def _keypoint_pixels(heatmap: Tensor, image_size: int):
    B,V,K,H,W=heatmap.shape
    prob=heatmap.flatten(-2).softmax(-1).reshape_as(heatmap)
    xs=(torch.arange(W,device=heatmap.device,dtype=heatmap.dtype)+0.5)*(image_size/W)
    ys=(torch.arange(H,device=heatmap.device,dtype=heatmap.dtype)+0.5)*(image_size/H)
    x=(prob*xs[None,None,None,None,:]).sum((-1,-2))
    y=(prob*ys[None,None,None,:,None]).sum((-1,-2))
    peak=prob.amax((-1,-2))*H*W
    # A sharp map in one view must not hide a flat/occluded second view.
    confidence=torch.sigmoid((peak-5.)*2.).amin(1)
    return torch.stack((x,y),-1),confidence

def _triangulate(pixel: Tensor, intrinsic: Tensor, camera_to_world: Tensor,
                 *,min_parallax_deg=1.,max_reprojection_px=3.,return_diagnostics=False):
    """Triangulate optical (+Z) rays and reject degenerate/behind-camera points.

    A small ray distance is insufficient evidence of valid geometry.  Invalid
    points retain a finite diagnostic coordinate, but receive infinite error
    and zero validity; callers may only use a decayed historical estimate.
    Geometry arithmetic intentionally remains floating point at full precision.
    """
    B,V,K,_=pixel.shape
    if V!=2:
        raise ValueError("Triangulation requires exactly two optical cameras")
    out_dtype=torch.float64 if pixel.dtype==torch.float64 else torch.float32
    pixel=pixel.to(torch.float64)
    intrinsic=intrinsic.to(device=pixel.device,dtype=torch.float64)
    camera_to_world=camera_to_world.to(device=pixel.device,dtype=torch.float64)
    homogeneous=torch.cat((pixel,torch.ones_like(pixel[...,:1])),-1)
    invK=torch.linalg.inv(intrinsic)
    dirs_camera=torch.einsum("bvij,bvkj->bvki",invK,homogeneous)
    rot=camera_to_world[:,:,:3,:3]
    direction=torch.einsum("bvij,bvkj->bvki",rot,dirs_camera)
    direction=F.normalize(direction,dim=-1)
    origin=camera_to_world[:,:,:3,3]
    eye=torch.eye(3,device=pixel.device,dtype=pixel.dtype)
    projection=eye-direction[...,None]*direction[...,None,:]
    A=projection.sum(1)
    rhs=torch.einsum("bvkij,bvj->bki",projection,origin)
    eigenvalues=torch.linalg.eigvalsh(A)
    condition_ratio=eigenvalues[...,0]/eigenvalues[...,-1].clamp_min(1e-15)
    point=torch.linalg.solve(A+eye[None,None]*1e-12,rhs)
    closest=origin[:,:,None,:]+((point[:,None]-origin[:,:,None,:])*direction).sum(-1,keepdim=True)*direction
    ray_error=(closest-point[:,None]).norm(dim=-1).mean(1)
    camera_point=torch.einsum("bvji,bvkj->bvki",rot,point[:,None]-origin[:,:,None,:])
    depth=camera_point[...,2]
    projected=torch.einsum("bvij,bvkj->bvki",intrinsic,camera_point)
    projected=projected[...,:2]/projected[...,2:3].clamp_min(1e-12)
    reprojection=(projected-pixel).norm(dim=-1).amax(1)
    cosine=(direction[:,0]*direction[:,1]).sum(-1).abs().clamp(0,1)
    parallax=torch.rad2deg(torch.acos(cosine))
    valid=((depth>1e-9).all(1)&(parallax>=min_parallax_deg)
           &(condition_ratio>1e-5)&(reprojection<=max_reprojection_px)
           &torch.isfinite(point).all(-1)&torch.isfinite(reprojection))
    valid=valid&torch.isfinite(pixel).all(-1).all(1)
    rejected_error=torch.where(valid,ray_error,torch.full_like(ray_error,float("inf")))
    point=torch.nan_to_num(point).to(out_dtype)
    if return_diagnostics:
        return point,rejected_error.to(out_dtype),dict(valid=valid,depth_m=depth.to(out_dtype),
            parallax_deg=parallax.to(out_dtype),condition_ratio=condition_ratio.to(out_dtype),
            reprojection_px=reprojection.to(out_dtype),ray_error_m=ray_error.to(out_dtype))
    return point,rejected_error.to(out_dtype)


def _quaternion_to_matrix(q: Tensor):
    q=F.normalize(q,dim=-1)
    w,x,y,z=q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                        2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                        2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),-1).reshape(*q.shape[:-1],3,3)


def _rotation6d_to_quaternion(raw: Tensor):
    """Continuous two-column rotation parameterization, quaternion wxyz."""
    a,b=raw[...,:3],raw[...,3:]
    x=F.normalize(a,dim=-1,eps=1e-8)
    y=F.normalize(b-(x*b).sum(-1,keepdim=True)*x,dim=-1,eps=1e-8)
    z=torch.cross(x,y,dim=-1)
    m=torch.stack((x,y,z),-1)
    m00,m01,m02,m10,m11,m12,m20,m21,m22=m.flatten(-2).unbind(-1)
    # Choose a well-conditioned quaternion component, including rotations near pi.
    qa=torch.sqrt(torch.stack((1+m00+m11+m22,1+m00-m11-m22,
                              1-m00+m11-m22,1-m00-m11+m22),-1).clamp_min(1e-12))
    rows=torch.stack((torch.stack((qa[...,0]**2,m21-m12,m02-m20,m10-m01),-1),
                      torch.stack((m21-m12,qa[...,1]**2,m10+m01,m02+m20),-1),
                      torch.stack((m02-m20,m10+m01,qa[...,2]**2,m12+m21),-1),
                      torch.stack((m10-m01,m20+m02,m21+m12,qa[...,3]**2),-1)),-2)
    rows=rows/(2*qa[...,None].clamp_min(1e-6))
    index=qa.argmax(-1)
    q=rows.gather(-2,index[...,None,None].expand(*index.shape,1,4)).squeeze(-2)
    q=F.normalize(q,dim=-1)
    return torch.where(q[...,:1]<0,-q,q)


def _quaternion_multiply(a: Tensor,b: Tensor):
    aw,ax,ay,az=a.unbind(-1);bw,bx,by,bz=b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx,aw*bz+ax*by-ay*bx+az*bw),-1)


def _quaternion_increment(rotvec: Tensor):
    angle=rotvec.norm(dim=-1,keepdim=True)
    return torch.cat((torch.cos(angle/2),rotvec*torch.sinc(angle/(2*torch.pi))/2),-1)


def _quaternion_yaw(q: Tensor):
    w,x,y,z=q.unbind(-1)
    return torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))[...,None]


def project_cube_corners(position_m: Tensor,quaternion_wxyz: Tensor,
                         intrinsic: Tensor,camera_to_world: Tensor,half_side_m: float):
    """Project predicted known-size cube corners for RGB-only pose supervision.

    Returns pixels [B,V,8,2] and optical depths [B,V,8].  The caller masks
    occluded/ambiguous corner correspondences and handles cube symmetries;
    no simulator pose or diagnostic labels are consumed here.
    """
    signs=position_m.new_tensor([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],
                                [1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]])
    world=position_m[:,None]+torch.einsum("bij,kj->bki",_quaternion_to_matrix(quaternion_wxyz),signs*half_side_m)
    camera=torch.einsum("bvji,bvkj->bvki",camera_to_world[:,:,:3,:3],
                        world[:,None]-camera_to_world[:,:,:3,3][:,:,None])
    image=torch.einsum("bvij,bvkj->bvki",intrinsic,camera)
    return image[...,:2]/image[...,2:3].clamp_min(1e-9),camera[...,2]

class ContactGraph(nn.Module):
    def __init__(self):
        super().__init__()
        self.node_input=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64))
        self.edge_input=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32))
        self.messages=nn.ModuleList([nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,64)) for _ in range(2)])
        self.updates=nn.ModuleList([nn.GRUCell(64,64) for _ in range(2)])

    def forward(self,node_raw,edge_raw):
        nodes=self.node_input(node_raw)
        edges=self.edge_input(edge_raw)
        for message,update in zip(self.messages,self.updates):
            obj=nodes[:,0:1].expand(-1,3,-1)
            neighbors=nodes[:,1:]
            out=message(torch.cat((obj,neighbors,edges),-1))
            incoming=message(torch.cat((neighbors,obj,edges),-1))
            aggregation=torch.cat((incoming.sum(1,keepdim=True),out),1)
            nodes=update(aggregation.flatten(0,1),nodes.flatten(0,1)).reshape_as(nodes)
        return nodes,edges

class NativeCubeQAWMContact(nn.Module):
    def __init__(self,cfg: NativeCubeModelConfig | None=None):
        super().__init__()
        self.cfg=(cfg or NativeCubeModelConfig()).validate()
        self.physics=CubePhysics(self.cfg)
        self.vision=SharedVision(self.cfg.keypoint_kernel_size)
        self.graph=ContactGraph()
        # Robot values are normalized in _robot_features; no exact object truth.
        self.fusion=nn.Sequential(nn.Linear(1024+64+34,256),nn.SiLU(),nn.Linear(256,256))
        self.posterior=nn.GRUCell(256+5,128)
        self.imagination=nn.GRUCell(128+64+5,128)
        self.contact_head=nn.Linear(128+64,3)
        self.event_head=nn.Linear(128+64,3)  # support, slip, visible separation
        self.reward_head=nn.Sequential(nn.Linear(128+64+3,64),nn.SiLU(),nn.Linear(64,1))
        self.uncertainty_head=nn.Linear(128+64,3)
        self.residual_head=nn.Sequential(nn.Linear(128+64+5,64),nn.SiLU(),nn.Linear(64,9))
        self.orientation_head=nn.Sequential(nn.Linear(256+128,64),nn.SiLU(),nn.Linear(64,6))
        self.learned_transition_head=nn.Sequential(nn.Linear(128+64+5,128),nn.SiLU(),nn.Linear(128,12))
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        nn.init.zeros_(self.orientation_head[-1].weight)
        with torch.no_grad():
            self.orientation_head[-1].bias.copy_(torch.tensor([1.,0.,0.,0.,1.,0.]))
        nn.init.zeros_(self.learned_transition_head[-1].weight)
        nn.init.zeros_(self.learned_transition_head[-1].bias)
        self.register_buffer("optimizer_steps",torch.tensor(0,dtype=torch.long))
        self.register_buffer("perception_optimizer_steps",torch.tensor(0,dtype=torch.long))
        self.register_buffer("world_optimizer_steps",torch.tensor(0,dtype=torch.long))
        self.register_buffer("scene_qualified",torch.tensor(False))
        self.register_buffer("target_marker_qualified",torch.tensor(False))
        self.register_buffer("orientation_qualified",torch.tensor(False))

    def _load_from_state_dict(self,state_dict,prefix,local_metadata,strict,missing_keys,unexpected_keys,error_msgs):
        # Legacy total updates do not establish that dynamics were trained.
        # This migration handles new counters only, not architecture mismatch.
        for name in ("perception_optimizer_steps","world_optimizer_steps"):
            key=prefix+name
            if key not in state_dict:state_dict[key]=torch.zeros_like(getattr(self,name))
        super()._load_from_state_dict(state_dict,prefix,local_metadata,strict,
                                     missing_keys,unexpected_keys,error_msgs)

    def _robot_features(self,o: PublicObservation):
        p=self.cfg.position_scale_m
        v=self.cfg.velocity_scale_m_s
        values=[
            o.finger_tip_m.flatten(1)/p, o.hand_position_m/p, o.hand_yaw_rad,
            o.joint_position_rad, o.joint_velocity_rad_s,
            o.finger_joint_position_m/p, o.finger_joint_velocity_m_s/v,
            o.commanded_position_m/p, o.commanded_yaw_rad,
            o.commanded_aperture_m/p, o.time_remaining]
        result=torch.cat(values,-1)
        if result.shape[-1]!=34:
            raise RuntimeError(f"Robot feature dimension {result.shape[-1]} != 34")
        return result

    def _graph(self,state: PhysicalState,confidence: Tensor):
        c=self.cfg
        B=state.object_position_m.shape[0]
        support_point=torch.cat((state.object_position_m[:,:2],state.support_plane_z_m),-1)
        pos=torch.cat((state.object_position_m[:,None],state.finger_tip_m,support_point[:,None]),1)
        vel=torch.cat((state.object_velocity_m_s[:,None],state.finger_velocity_m_s,
                       torch.zeros_like(support_point[:,None])),1)
        kind=torch.eye(4,device=pos.device,dtype=pos.dtype)[None].expand(B,-1,-1)
        confidence_node=torch.cat((confidence,torch.ones(B,3,device=pos.device,dtype=pos.dtype)),1)[...,None]
        size=torch.full((B,4,1),c.cube_half_side_m/c.position_scale_m,device=pos.device,dtype=pos.dtype)
        raw_nodes=torch.cat((pos/c.position_scale_m,vel/c.velocity_scale_m_s,kind,confidence_node,size),-1)
        gaps,normals,_=self.physics.gaps_and_normals(state)
        normals=torch.cat((normals,torch.tensor([0.,0.,1.],device=pos.device,dtype=pos.dtype).expand(B,1,3)),1)
        relative_position=pos[:,1:]-pos[:,0:1]
        relative_velocity=vel[:,1:]-vel[:,0:1]
        raw_edges=torch.cat((relative_position/c.position_scale_m,
                             relative_velocity/c.velocity_scale_m_s,normals,
                             gaps[...,None]/c.position_scale_m,
                             state.contact_probability[...,None],
                             confidence[:,None,:].expand(-1,3,-1)), -1)
        nodes,edges=self.graph(raw_nodes,raw_edges)
        return nodes,edges

    def observe(self,observation: PublicObservation,previous: Belief | None=None):
        o=PublicObservation.from_dict(observation.__dict__,self.cfg.image_size)
        visual,heatmap=self.vision(o.rgb)
        pixel,confidence=_keypoint_pixels(heatmap,self.cfg.image_size)
        point,ray_error,geometry=_triangulate(pixel,o.intrinsic,o.camera_to_world,return_diagnostics=True)
        object_pos=point[:,0]
        # The cyan marker lies on the support surface.  The desired upright
        # cube centre is one known half-side above it, not at marker height.
        goal_pos=point[:,1]+point.new_tensor([0.,0.,self.cfg.cube_half_side_m])
        obj_conf=(confidence[:,0:1]*torch.exp(-ray_error[:,0:1]/1e-4)).clamp(0,1)
        goal_conf=(confidence[:,1:2]*torch.exp(-ray_error[:,1:2]/1e-4)).clamp(0,1)
        object_valid=geometry["valid"][:,0:1]&(obj_conf>=self.cfg.geometry_confidence_gate)
        goal_valid=geometry["valid"][:,1:2]&(goal_conf>=self.cfg.geometry_confidence_gate)
        if previous is not None:
            # Reject gross temporal identity changes.  This bound is a declared
            # estimator gate, not an exact geometry/force-derived task action.
            jump=(object_pos-previous.physical.object_position_m).norm(dim=-1,keepdim=True)
            max_jump=max(4*self.cfg.cube_half_side_m,10*self.cfg.max_translation_speed_m_s*self.cfg.dt_s)
            object_valid=object_valid&((jump<=max_jump)|(previous.object_confidence<self.cfg.geometry_confidence_gate))
            object_pos=torch.where(object_valid,object_pos,previous.physical.object_position_m)
            goal_pos=torch.where(goal_valid,goal_pos,previous.goal_position_m)
            obj_conf=torch.where(object_valid,obj_conf,previous.object_confidence*.8)
            goal_conf=torch.where(goal_valid,goal_conf,previous.goal_confidence*.8)
        else:
            object_pos=torch.where(object_valid,object_pos,torch.zeros_like(object_pos))
            goal_pos=torch.where(goal_valid,goal_pos,torch.zeros_like(goal_pos))
            obj_conf=torch.where(object_valid,obj_conf,torch.zeros_like(obj_conf))
            goal_conf=torch.where(goal_valid,goal_conf,torch.zeros_like(goal_conf))
        velocity=torch.zeros_like(object_pos) if previous is None else (
            object_pos-previous.physical.object_position_m)/self.cfg.dt_s
        finger_vel=torch.zeros_like(o.finger_tip_m) if previous is None else (
            o.finger_tip_m-previous.physical.finger_tip_m)/self.cfg.dt_s
        # Identity is only a bootstrap orientation.  A learned RGB orientation
        # is estimated below and has its own deployment qualification flag.
        yaw=torch.zeros_like(o.hand_yaw_rad) if previous is None else previous.physical.object_yaw_rad
        state=PhysicalState(object_pos,velocity,yaw,o.finger_tip_m,finger_vel,
            o.commanded_position_m,o.commanded_yaw_rad,o.commanded_aperture_m,
            o.support_plane_z_m,o.support_center_xy_m,o.support_half_width_m,
            o.tabletop_plane_z_m,torch.zeros(o.rgb.shape[0],3,device=o.rgb.device,dtype=object_pos.dtype))
        gaps,_,_=self.physics.gaps_and_normals(state)
        state=replace(state,contact_probability=torch.exp(-gaps.abs()/self.cfg.contact_gate_m)*obj_conf)
        nodes,edges=self._graph(state,obj_conf)
        fused=self.fusion(torch.cat((visual.flatten(1),nodes[:,0],self._robot_features(o)),1))
        hidden=torch.zeros(o.rgb.shape[0],128,device=o.rgb.device,dtype=fused.dtype) if previous is None else previous.hidden
        hidden=self.posterior(torch.cat((fused,o.previous_action),-1),hidden)
        orientation_raw=self.orientation_head(torch.cat((fused,hidden),-1))
        quaternion=_rotation6d_to_quaternion(orientation_raw)
        axis_a,axis_b=orientation_raw[:,:3],orientation_raw[:,3:]
        orientation_valid=(object_valid&torch.isfinite(orientation_raw).all(-1,keepdim=True)
            &(axis_a.norm(dim=-1,keepdim=True)>1e-5)&(axis_b.norm(dim=-1,keepdim=True)>1e-5)
            &(torch.cross(F.normalize(axis_a,dim=-1),F.normalize(axis_b,dim=-1),dim=-1).norm(dim=-1,keepdim=True)>.01))
        identity_q=torch.zeros_like(quaternion);identity_q[:,0]=1.
        quaternion=torch.where(orientation_valid,quaternion,identity_q)
        angular=torch.zeros_like(object_pos)
        if previous is not None:
            old_q=getattr(previous.physical,"object_quaternion_wxyz",None)
            if old_q is None:
                old_yaw=previous.physical.object_yaw_rad
                old_q=torch.cat((torch.cos(old_yaw/2),torch.zeros_like(old_yaw).expand(-1,2),torch.sin(old_yaw/2)),-1)
            quaternion=torch.where(orientation_valid,quaternion,old_q)
            conjugate=torch.cat((old_q[:,:1],-old_q[:,1:]),-1)
            delta=_quaternion_multiply(quaternion,conjugate)
            delta=torch.where(delta[:,:1]<0,-delta,delta)
            sine=delta[:,1:].norm(dim=-1,keepdim=True)
            angle=2*torch.atan2(sine,delta[:,:1].clamp_min(1e-8))
            angular=delta[:,1:]*angle/sine.clamp_min(1e-8)/self.cfg.dt_s
            angular=torch.where(orientation_valid,angular,torch.zeros_like(angular))
        # The contact physics revision appends these optional fields while
        # retaining backwards compatible PhysicalState construction.
        state=replace(state,object_yaw_rad=_quaternion_yaw(quaternion),
                      object_quaternion_wxyz=quaternion,object_angular_velocity_rad_s=angular)
        nodes,edges=self._graph(state,obj_conf)
        contact_prior=state.contact_probability
        learned_contact=torch.sigmoid(self.contact_head(torch.cat((hidden,nodes[:,0]),-1)))
        state=replace(state,contact_probability=learned_contact*contact_prior)
        nodes,edges=self._graph(state,obj_conf)
        finite_error=torch.nan_to_num(ray_error[:,0:1],posinf=self.cfg.position_scale_m)
        uncertainty=finite_error+(1-obj_conf)*self.cfg.cube_half_side_m
        if previous is not None:
            uncertainty=torch.where(object_valid,uncertainty,
                previous.geometry_uncertainty_m+self.cfg.max_translation_speed_m_s*self.cfg.dt_s)
        return Belief(state,hidden,visual.flatten(1),goal_pos,obj_conf,goal_conf,
                      uncertainty,nodes,edges,torch.cat((object_valid,goal_valid),-1),
                      obj_conf*orientation_valid.to(obj_conf.dtype))

    def imagine(self,belief: Belief,actions: Tensor,mode="hybrid"):
        if mode not in ("hybrid","residual_off","physics_only","learned_transition"):
            raise ValueError("Supported modes: hybrid, residual_off, physics_only, learned_transition")
        if actions.ndim!=3 or actions.shape[0]!=belief.hidden.shape[0] or actions.shape[-1]!=5:
            raise ValueError("Actions must be [B,H,5]")
        if actions.shape[1]<1 or (actions.abs()>1).any() or not torch.isfinite(actions).all():
            raise ValueError("Invalid imagined actions")
        confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
        if not torch.isfinite(confidence).all() or (confidence<self.cfg.geometry_confidence_gate).any():
            raise ValueError("World rollout requires valid measured or historical object/goal geometry; train perception first")
        if not torch.isfinite(belief.physical.object_position_m).all():
            raise ValueError("World rollout requires finite estimated geometry")
        state,hidden=belief.physical,belief.hidden
        result={k:[] for k in ("object_position_m","object_velocity_m_s","contact_probability",
                              "event_probability","reward","uncertainty","residual_impulse",
                              "object_quaternion_wxyz","object_angular_velocity_rad_s")}
        states=[]
        nodes,edges=belief.graph_nodes,belief.graph_edges
        for action in actions.unbind(1):
            summary=nodes[:,0]
            hidden=self.imagination(torch.cat((hidden,summary,action),-1),hidden)
            context=torch.cat((hidden,summary),-1)
            cap=self.cfg.mass_kg*self.cfg.residual_delta_v_cap_m_s
            proposal=torch.tanh(self.residual_head(torch.cat((context,action),-1))).reshape(-1,3,3)*cap
            if mode in ("physics_only","residual_off"):
                proposal=torch.zeros_like(proposal)
            if mode=="physics_only":
                # Geometry/declared effective physics parameters only.  Learned
                # contact probabilities cannot modulate the dynamics here.
                gap,_,_=self.physics.gaps_and_normals(state)
                state=replace(state,contact_probability=torch.exp(-gap.abs()/self.cfg.contact_gate_m))
            if mode=="learned_transition":
                delta=self.learned_transition_head(torch.cat((context,action),-1))
                state=self.physics.actuator_step(state,action)
                q=state.object_quaternion_wxyz
                if q is None:
                    q=torch.cat((torch.cos(state.object_yaw_rad/2),
                        torch.zeros_like(state.object_yaw_rad).expand(-1,2),torch.sin(state.object_yaw_rad/2)),-1)
                rotation_delta=delta[:,6:9]
                q=F.normalize(_quaternion_multiply(_quaternion_increment(rotation_delta),q),dim=-1)
                state=replace(state,
                    object_position_m=state.object_position_m+delta[:,:3]*self.cfg.position_scale_m,
                    object_velocity_m_s=delta[:,3:6]*self.cfg.velocity_scale_m_s,
                    object_quaternion_wxyz=q,object_yaw_rad=_quaternion_yaw(q),
                    object_angular_velocity_rad_s=delta[:,9:12])
                used=torch.zeros_like(proposal)
            else:
                state,used=self.physics.step(state,action,proposal)
            nodes,edges=self._graph(state,belief.object_confidence)
            context=torch.cat((hidden,nodes[:,0]),-1)
            gaps,_,_=self.physics.gaps_and_normals(state)
            geometry_gate=torch.exp(-gaps.abs()/self.cfg.contact_gate_m)
            contact=geometry_gate if mode=="physics_only" else torch.sigmoid(self.contact_head(context))*geometry_gate
            state=replace(state,contact_probability=contact)
            nodes,edges=self._graph(state,belief.object_confidence)
            context=torch.cat((hidden,nodes[:,0]),-1)
            event=torch.sigmoid(self.event_head(context))
            reward=self.reward_head(torch.cat((context,
                (state.object_position_m-belief.goal_position_m)/self.cfg.position_scale_m),-1))
            uncertainty=F.softplus(self.uncertainty_head(context))*self.cfg.position_scale_m+belief.geometry_uncertainty_m
            for name,value in zip(result,(state.object_position_m,state.object_velocity_m_s,
                    contact,event,reward,uncertainty,used,state.object_quaternion_wxyz,
                    state.object_angular_velocity_rad_s)):
                result[name].append(value)
            states.append(state)
        final=Belief(state,hidden,belief.visual_features,belief.goal_position_m,
            belief.object_confidence,belief.goal_confidence,belief.geometry_uncertainty_m,nodes,edges,
            belief.geometry_valid,belief.orientation_confidence)
        return Prediction(**{k:torch.stack(v,1) for k,v in result.items()},
                          states=states,final_belief=final)

    forward=imagine

