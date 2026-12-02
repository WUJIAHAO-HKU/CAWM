"""Learned dual-RGB contact-graph world model with shared spatial context.

The observation path consumes only PublicObservation and past belief. CAD is
used for declared robot kinematics/contact geometry, never for fitting RGB here.
Image-space fitted labels belong exclusively to the training objective.
"""
from __future__ import annotations
from dataclasses import dataclass, fields, replace
import itertools
import numpy as np
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from Mini.contact_physics_v1.native_model.model import (
    NativeCubeQAWMContact, Belief, SharedVision, _keypoint_pixels,
    _rotation6d_to_quaternion, _quaternion_yaw, _quaternion_to_matrix,
    _quaternion_multiply, project_cube_corners)
from Mini.contact_physics_v1.native_model.contracts import PublicObservation

from pixel_geometry import triangulate_pixels as _triangulate

ARCHITECTURE = 'qawm-contact-full-neural-visual-graph-state-v5'
PREVIOUS_ARCHITECTURE = 'qawm-contact-full-neural-visual-graph-context-v3'
SPATIAL_CONTEXT = dict(type='shared depthwise-pointwise residual',channels=64,
    depthwise_kernel=5,depthwise_dilation=2,depthwise_padding=4,depthwise_groups=64,
    pointwise_kernel=1,pointwise_zero_initialized=True,feature_map_size_at_512=32,
    input_feature_stride=16,heatmap_receptive_field_px=221,raw_feature_ROI_retained=True,
    added_parameters=5824)
EDGE_ORDER = ('LO', 'RO', 'OS')
EVENT_ORDER = ('contact', 'slip', 'visible_separation')


class InvalidPhysicalTrainingChain(RuntimeError):
    """Actual computed prefix failed; no uncomputed offsets are fabricated."""
    def __init__(self,step,validity):
        super().__init__('A computed physical step failed in the requested full training horizon')
        self.step=step;self.validity=validity


def cube_symmetry_quaternions():
    matrices=[]
    for order in itertools.permutations(range(3)):
        for signs in itertools.product((-1.,1.),repeat=3):
            m=np.eye(3)[:,order]*np.asarray(signs)[None]
            if np.linalg.det(m)>0:matrices.append(m)
    matrix=torch.tensor(np.stack(matrices),dtype=torch.float32)
    return _rotation6d_to_quaternion(torch.cat((matrix[:,:,0],matrix[:,:,1]),-1))


def align_cube_quaternion(q, previous):
    sym=cube_symmetry_quaternions().to(q)
    options=_quaternion_multiply(q[:,None],sym[None])
    score=(options*previous[:,None]).sum(-1)
    index=score.abs().argmax(-1)
    selected=options[torch.arange(len(q),device=q.device),index]
    return torch.where((selected*previous).sum(-1,keepdim=True)<0,-selected,selected)


def project_points(points, intrinsic, camera_to_world):
    camera=torch.einsum('bvji,bvkj->bvki',camera_to_world[:,:,:3,:3],
                        points[:,None]-camera_to_world[:,:,:3,3][:,:,None])
    image=torch.einsum('bvij,bvkj->bvki',intrinsic,camera)
    return image[...,:2]/image[...,2:3].clamp_min(1e-9),camera[...,2]


@dataclass
class VisualBelief(Belief):
    node_visual: Tensor|None=None
    edge_visual: Tensor|None=None
    velocity_valid: Tensor|None=None
    fresh_geometry_valid: Tensor|None=None
    event_logits: Tensor|None=None
    predicted_visibility_logits: Tensor|None=None
    keypoint_pixels: Tensor|None=None
    heatmap_logits: Tensor|None=None
    visibility_logits: Tensor|None=None
    orientation_raw: Tensor|None=None
    object_last_measurement_position_m: Tensor|None=None
    object_measurement_age_steps: Tensor|None=None
    object_last_measurement_quaternion_wxyz: Tensor|None=None
    object_orientation_age_steps: Tensor|None=None

    def repeat_interleave(self,n):
        return type(self)(**{f.name:(getattr(self,f.name).repeat_interleave(n) if f.name=='physical'
            else None if getattr(self,f.name) is None else getattr(self,f.name).repeat_interleave(n,0)) for f in fields(self)})

    def detach(self):
        return type(self)(**{f.name:(getattr(self,f.name).detach() if getattr(self,f.name) is not None else None) for f in fields(self)})


@dataclass
class VisualPrediction:
    object_position_m: Tensor
    object_velocity_m_s: Tensor
    object_quaternion_wxyz: Tensor
    object_angular_velocity_rad_s: Tensor
    contact_probability: Tensor
    event_probability: Tensor
    event_logits: Tensor
    reward: Tensor
    uncertainty: Tensor
    residual_impulse: Tensor
    predicted_visibility_logits: Tensor
    feasible: Tensor
    step_validity: Tensor
    states: list
    beliefs: list
    final_belief: VisualBelief


class SpatialVision(SharedVision):
    def __init__(self,keypoint_kernel_size=5):
        super().__init__(keypoint_kernel_size)
        # Keep every original shared-backbone/head and downstream initial weight
        # identical for the same seed; only this branch introduces new tensors.
        with torch.random.fork_rng(devices=[]):
            self.context=nn.Sequential(nn.Conv2d(64,64,5,padding=4,dilation=2,groups=64),
                nn.SiLU(),nn.Conv2d(64,64,1))
        nn.init.zeros_(self.context[-1].weight);nn.init.zeros_(self.context[-1].bias)

    def encode(self,rgb):
        B,V,C,H,W=rgb.shape
        feature=self.features(rgb.flatten(0,1).float()/255.)
        contextual=feature+self.context(feature)
        pooled=self.project(contextual.mean((-1,-2))).reshape(B,V,512)
        heatmap=self.keypoints(contextual).reshape(B,V,2,*feature.shape[-2:])
        return pooled,heatmap,feature.reshape(B,V,64,*feature.shape[-2:])


class VisualContactGraph(nn.Module):
    """Two rounds of edge AND node updates conditioned on image/history."""
    def __init__(self):
        super().__init__()
        self.node_input=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64))
        self.edge_input=nn.Sequential(nn.Linear(12,32),nn.SiLU(),nn.Linear(32,32))
        self.node_condition=nn.Linear(64+128,64)
        self.edge_condition=nn.Linear(32+128,32)
        self.edge_updates=nn.ModuleList([nn.Sequential(nn.Linear(32+64*2+12+128+32,96),nn.SiLU(),nn.Linear(96,32)) for _ in range(2)])
        self.messages=nn.ModuleList([nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,64)) for _ in range(2)])
        self.updates=nn.ModuleList([nn.GRUCell(64+128,64) for _ in range(2)])

    def forward(self,node_raw,edge_raw,node_visual,edge_visual,hidden):
        B=node_raw.shape[0]
        hn=hidden[:,None].expand(-1,4,-1);he=hidden[:,None].expand(-1,3,-1)
        nodes=self.node_input(node_raw)+self.node_condition(torch.cat((node_visual,hn),-1))
        edges=self.edge_input(edge_raw)+self.edge_condition(torch.cat((edge_visual,he),-1))
        for edge_update,message,update in zip(self.edge_updates,self.messages,self.updates):
            obj=nodes[:,:1].expand(-1,3,-1);neighbors=nodes[:,1:]
            edges=edges+edge_update(torch.cat((edges,obj,neighbors,edge_raw,he,edge_visual),-1))
            outgoing=message(torch.cat((obj,neighbors,edges),-1))
            incoming=message(torch.cat((neighbors,obj,edges),-1))
            aggregation=torch.cat((incoming.sum(1,keepdim=True),outgoing),1)
            nodes=update(torch.cat((aggregation,hn),-1).flatten(0,1),nodes.flatten(0,1)).reshape(B,4,64)
        return nodes,edges


class FullVisualQAWMContact(NativeCubeQAWMContact):
    architecture=ARCHITECTURE
    architecture_config=dict(SPATIAL_CONTEXT,observation_estimator='pixel-reprojection GN triangulation, static planar RGB marker and elapsed-measurement kinematics; v5',
        marker_layer_offset_m=.15e-6,goal_XY_source='neural visible RGB pixels only',
        missing_object_velocity='retained estimate with false current evidence; no fabricated zero',
        reacquired_velocity='difference of actual last fresh measurements over their actual elapsed steps')
    posterior_position_semantics='learned_dual_rgb_physical_center'
    def __init__(self,cfg):
        super().__init__(cfg)
        self.vision=SpatialVision(cfg.keypoint_kernel_size)
        self.graph=VisualContactGraph()
        # One per-view logit per visible keypoint, supervised by image masks.
        self.visibility_head=nn.Linear(512,2)
        self.node_roi_project=nn.Linear(64+2,64)
        self.edge_roi_project=nn.Linear(64+2,32)
        self.node_prior=nn.GRUCell(128+5+12,64)
        self.edge_prior=nn.GRUCell(128+5+12,32)
        # Replace the old untrained GLOBAL three-event head explicitly.
        self.event_head=nn.Sequential(nn.Linear(128+64*2+32,96),nn.SiLU(),nn.Linear(96,3))
        self.measurement_visibility_head=nn.Linear(128+64,2)
        # Baseline physical impulse / cohesion / gap, not simulator contacts.
        self.residual_load_adapter=nn.Sequential(nn.Linear(3*7,64),nn.SiLU(),nn.Linear(64,9))
        nn.init.zeros_(self.residual_load_adapter[-1].weight)
        nn.init.zeros_(self.residual_load_adapter[-1].bias)
        # Pure learned-transition ablation is outside this hybrid architecture.
        del self.learned_transition_head

    @classmethod
    def from_legacy(cls,payload):
        from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
        model=cls(NativeCubeModelConfig(**payload['config']))
        old=payload['state_dict'];own=model.state_dict()
        compatible={k:v for k,v in old.items() if k in own and own[k].shape==v.shape and not k.startswith('event_head.')}
        model.load_state_dict(compatible,strict=False)
        # New architecture is not a continuation of validated full-model updates.
        model.optimizer_steps.zero_();model.perception_optimizer_steps.zero_();model.world_optimizer_steps.zero_()
        for name in ('scene_qualified','target_marker_qualified','orientation_qualified'):getattr(model,name).fill_(False)
        model.migration_report=dict(source_architecture='native-cube-kernel5',target_architecture=ARCHITECTURE,
            copied_keys=sorted(compatible),new_keys=sorted(set(own)-set(compatible)),
            discarded_keys=sorted(set(old)-set(compatible)),old_counters={k:int(old.get(k,0)) for k in
                ('optimizer_steps','perception_optimizer_steps','world_optimizer_steps')},
            event_semantics='new edge-wise LO/RO/OS x contact/slip/visible_separation; old global head discarded')
        return model

    def _raw_graph(self,state,confidence):
        B=len(confidence);c=self.cfg
        support=torch.cat((state.object_position_m[:,:2],state.support_plane_z_m),-1)
        pos=torch.cat((state.object_position_m[:,None],state.finger_tip_m,support[:,None]),1)
        vel=torch.cat((state.object_velocity_m_s[:,None],state.finger_velocity_m_s,torch.zeros_like(support[:,None])),1)
        kind=torch.eye(4,device=pos.device,dtype=pos.dtype)[None].expand(B,-1,-1)
        node_conf=torch.cat((confidence,torch.ones(B,3,device=pos.device,dtype=pos.dtype)),1)[...,None]
        size=torch.full((B,4,1),c.cube_half_side_m/c.position_scale_m,device=pos.device,dtype=pos.dtype)
        nr=torch.cat((pos/c.position_scale_m,vel/c.velocity_scale_m_s,kind,node_conf,size),-1)
        gaps,normals,_=self.physics.gaps_and_normals(state)
        if normals.shape[1]==2:normals=torch.cat((normals,pos.new_tensor([0.,0.,1.]).expand(B,1,3)),1)
        er=torch.cat(((pos[:,1:]-pos[:,:1])/c.position_scale_m,(vel[:,1:]-vel[:,:1])/c.velocity_scale_m_s,
            normals,gaps[...,None]/c.position_scale_m,state.contact_probability[...,None],confidence[:,None].expand(-1,3,-1)),-1)
        return nr,er,pos

    def _graph_visual(self,state,confidence,nv,ev,hidden):
        nr,er,_=self._raw_graph(state,confidence)
        return self.graph(nr,er,nv,ev,hidden)

    def _roi_visual(self,feature,points,o):
        pixel,depth=project_points(points,o.intrinsic,o.camera_to_world)
        inside=(depth>1e-9)&(pixel[...,0]>=0)&(pixel[...,0]<self.cfg.image_size)&(pixel[...,1]>=0)&(pixel[...,1]<self.cfg.image_size)
        grid=2*pixel/self.cfg.image_size-1
        B,V,C,H,W=feature.shape;N=points.shape[1]
        offsets=grid.new_tensor([[-1,-1],[-1,0],[-1,1],[0,-1],[0,0],[0,1],[1,-1],[1,0],[1,1]])*(2/H)
        grid=(grid[:,:,:,None]+offsets[None,None,None]).reshape(B*V,N,9,2)
        patch=F.grid_sample(feature.reshape(B*V,C,H,W),grid,align_corners=False).mean(-1).transpose(1,2).reshape(B,V,N,C)
        mask=inside.to(feature.dtype)
        mean=(patch*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[...,None]
        return torch.cat((mean,mask.permute(0,2,1)),-1)

    def _events(self,hidden,nodes,edges):
        h=hidden[:,None].expand(-1,3,-1)
        logits=self.event_head(torch.cat((h,nodes[:,:1].expand(-1,3,-1),nodes[:,1:],edges),-1))
        # Preserve the previous contact head's learned representation without
        # substituting its three logits for nine independent event outputs.
        contact=self.contact_head(torch.cat((hidden,nodes[:,0]),-1))
        return logits+torch.stack((contact,torch.zeros_like(contact),torch.zeros_like(contact)),-1)

    def observe(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        from world_prior_observer import install_world_prior_observer, observe_with_world_prior
        install_world_prior_observer(self)
        return observe_with_world_prior(self,self._observe_rgb,observation,previous,
            initial_velocity_is_known_zero=initial_velocity_is_known_zero)

    def _observe_rgb(self,observation,previous=None,*,initial_velocity_is_known_zero=False):
        o=PublicObservation.from_dict(observation.__dict__,self.cfg.image_size)
        if not hasattr(self.physics,'cad'):raise RuntimeError('Install explicit CAD runtime before learned observation')
        from cad_needle_physics import NeedlePhysicalState
        from continuous_position import attach_public_joint_positions
        visual,heatmap,spatial=self.vision.encode(o.rgb)
        pixel,_=_keypoint_pixels(heatmap,self.cfg.image_size)
        visibility_logits=self.visibility_head(visual)
        confidence=visibility_logits.sigmoid().amin(1)
        point,ray,diag=_triangulate(pixel,o.intrinsic,o.camera_to_world,return_diagnostics=True)
        fresh=diag['valid']&(confidence>=self.cfg.geometry_confidence_gate)
        from goal_plane import goal_plane_measurement,MARKER_LAYER_OFFSET_M
        marker,goal_fresh,goal_conf,goal_audit=goal_plane_measurement(pixel[:,:,1],visibility_logits.sigmoid()[:,:,1],
            o.intrinsic,o.camera_to_world,o.support_plane_z_m,visibility_gate=self.cfg.geometry_confidence_gate,image_size=self.cfg.image_size)
        pos=point[:,0]
        # The static colour marker is0.15um above the support. Physical target
        # COM is half a known cube edge above the SUPPORT, not above its paint.
        goal=marker+point.new_tensor([0.,0.,self.cfg.cube_half_side_m-MARKER_LAYER_OFFSET_M])
        obj_conf=confidence[:,0:1]
        fresh=torch.cat((fresh[:,:1],goal_fresh),-1)
        goal_history=torch.zeros_like(goal_fresh)
        if previous is not None:
            jump=(pos-previous.physical.object_position_m).norm(dim=-1)
            max_jump=max(4*self.cfg.cube_half_side_m,10*self.cfg.max_translation_speed_m_s*self.cfg.dt_s)
            fresh=fresh&torch.stack(((jump<=max_jump)|(previous.object_confidence[:,0]<self.cfg.geometry_confidence_gate),torch.ones_like(jump,dtype=torch.bool)),-1)
            pos=torch.where(fresh[:,:1],pos,previous.physical.object_position_m)
            plane_same=o.support_plane_z_m.reshape(-1,1)==previous.physical.support_plane_z_m.reshape(-1,1)
            goal_history=(~goal_fresh)&plane_same&(previous.goal_confidence>=self.cfg.geometry_confidence_gate)
            goal=torch.where(goal_fresh,goal,torch.where(goal_history,previous.goal_position_m,torch.zeros_like(goal)))
            obj_conf=torch.where(fresh[:,:1],obj_conf,previous.object_confidence*.8)
            goal_conf=torch.where(goal_fresh,goal_conf,torch.where(goal_history,previous.goal_confidence,torch.zeros_like(goal_conf)))
        else:
            pos=torch.where(fresh[:,:1],pos,torch.zeros_like(pos))
            goal=torch.where(fresh[:,1:],goal,torch.zeros_like(goal))
            obj_conf=torch.where(fresh[:,:1],obj_conf,torch.zeros_like(obj_conf))
            goal_conf=torch.where(fresh[:,1:],goal_conf,torch.zeros_like(goal_conf))
        B=len(pos);zero=pos.new_zeros(B,3);identity=pos.new_zeros(B,4);identity[:,0]=1.
        hidden=pos.new_zeros(B,128) if previous is None else previous.hidden
        if previous is None:
            last_position=zero;last_age=torch.full_like(fresh[:,:1],-1,dtype=torch.long)
        else:
            last_position=previous.object_last_measurement_position_m
            last_age=previous.object_measurement_age_steps
            if last_position is None or last_age is None:
                last_position=previous.physical.object_position_m
                last_age=torch.where(previous.fresh_geometry_valid[:,:1],torch.zeros_like(fresh[:,:1],dtype=torch.long),torch.full_like(fresh[:,:1],-1,dtype=torch.long))
        elapsed_steps=(last_age+1).clamp_min(1)
        supported=fresh[:,:1]&(last_age>=0)
        if previous is not None:supported=supported&previous.geometry_valid[:,:1]
        measured_velocity=(pos-last_position)/(elapsed_steps.to(pos.dtype)*self.cfg.dt_s)
        prior_velocity=zero if previous is None else previous.physical.object_velocity_m_s
        velocity=torch.where(supported,measured_velocity,prior_velocity)
        velocity_valid=supported|(fresh[:,:1]&bool(initial_velocity_is_known_zero))
        last_position=torch.where(fresh[:,:1],pos,last_position)
        measurement_age=torch.where(fresh[:,:1],torch.zeros_like(last_age),torch.where(last_age>=0,last_age+1,last_age))
        goal_audit.update(static_history_used=goal_history)
        self.last_goal_observation_audit=goal_audit
        self.last_object_velocity_audit=dict(elapsed_measurement_steps=elapsed_steps,current_measurement=fresh[:,:1],
            measurement_supported=supported,velocity_valid=velocity_valid,missing_measurement_not_set_to_zero=True)
        finger_v=zero[:,None].expand(-1,2,-1) if previous is None else (o.finger_tip_m-previous.physical.finger_tip_m)/self.cfg.dt_s
        robot_q=o.joint_position_rad.detach().cpu().numpy();finger_q=o.finger_joint_position_m.detach().cpu().numpy()
        hand_yaw=o.hand_yaw_rad.detach().cpu().numpy()
        R=np.stack([self.physics.cad.finger_rotations(robot_q[i],finger_q[i],float(hand_yaw[i,0])) for i in range(B)])
        R=torch.as_tensor(R,device=pos.device,dtype=pos.dtype)
        oldq=identity if previous is None else previous.physical.object_quaternion_wxyz
        state=NeedlePhysicalState(pos,velocity,_quaternion_yaw(oldq),o.finger_tip_m,finger_v,
            o.commanded_position_m,o.commanded_yaw_rad,o.commanded_aperture_m,o.support_plane_z_m,
            o.support_center_xy_m,o.support_half_width_m,o.tabletop_plane_z_m,pos.new_zeros(B,3),
            object_quaternion_wxyz=oldq,object_angular_velocity_rad_s=zero,finger_rotation_m=R,
            hand_position_m=o.hand_position_m,finger_angular_velocity_rad_s=zero[:,None].expand(-1,2,-1))
        state=attach_public_joint_positions(state,o.finger_joint_position_m)
        nr,er,anchors=self._raw_graph(state,obj_conf)
        node_visual=self.node_roi_project(self._roi_visual(spatial,anchors,o))
        edge_visual=self.edge_roi_project(self._roi_visual(spatial,(anchors[:,:1]+anchors[:,1:])*.5,o))
        nodes,edges=self.graph(nr,er,node_visual,edge_visual,hidden)
        fused=self.fusion(torch.cat((visual.flatten(1),nodes[:,0],self._robot_features(o)),1))
        hidden=self.posterior(torch.cat((fused,o.previous_action),-1),hidden)
        raw=self.orientation_head(torch.cat((fused,hidden),-1));q=_rotation6d_to_quaternion(raw)
        q=align_cube_quaternion(q,oldq)
        a,b=raw[:,:3],raw[:,3:]
        qvalid=(a.norm(dim=-1,keepdim=True)>1e-5)&(b.norm(dim=-1,keepdim=True)>1e-5)&(torch.cross(F.normalize(a,dim=-1),F.normalize(b,dim=-1),dim=-1).norm(dim=-1,keepdim=True)>.01)
        qvalid=qvalid&fresh[:,:1]&torch.isfinite(raw).all(-1,keepdim=True)
        q=torch.where(qvalid,q,oldq)
        last_q=None if previous is None else previous.object_last_measurement_quaternion_wxyz
        last_qage=None if previous is None else previous.object_orientation_age_steps
        if last_q is None or last_qage is None:
            last_q=oldq
            last_qage=torch.full_like(fresh[:,:1],-1,dtype=torch.long) if previous is None else torch.where(previous.fresh_geometry_valid[:,:1],torch.zeros_like(fresh[:,:1],dtype=torch.long),torch.full_like(fresh[:,:1],-1,dtype=torch.long))
        conjugate=torch.cat((last_q[:,:1],-last_q[:,1:]),-1);delta=_quaternion_multiply(q,conjugate)
        delta=torch.where(delta[:,:1]<0,-delta,delta);sine=delta[:,1:].norm(dim=-1,keepdim=True)
        omega=delta[:,1:]*(2*torch.atan2(sine,delta[:,:1].clamp_min(1e-8)))/sine.clamp_min(1e-8)/((last_qage+1).clamp_min(1).to(pos.dtype)*self.cfg.dt_s)
        angular_supported=qvalid&(last_qage>=0)
        if previous is not None:angular_supported=angular_supported&previous.geometry_valid[:,:1]
        omega=torch.where(angular_supported,omega,zero)
        last_q=torch.where(qvalid,q,last_q)
        orientation_age=torch.where(qvalid,torch.zeros_like(last_qage),torch.where(last_qage>=0,last_qage+1,last_qage))
        state=replace(state,object_quaternion_wxyz=q,object_yaw_rad=_quaternion_yaw(q),object_angular_velocity_rad_s=omega)
        state=attach_public_joint_positions(state,o.finger_joint_position_m)
        nodes,edges=self._graph_visual(state,obj_conf,node_visual,edge_visual,hidden)
        logits=self._events(hidden,nodes,edges)
        gap,_,_=self.physics.gaps_and_normals(state)
        state=replace(state,contact_probability=logits[...,0].sigmoid()*torch.exp(-gap.abs()/self.cfg.contact_gate_m)*obj_conf)
        state=attach_public_joint_positions(state,o.finger_joint_position_m)
        nodes,edges=self._graph_visual(state,obj_conf,node_visual,edge_visual,hidden)
        sigma=F.softplus(self.uncertainty_head(torch.cat((hidden,nodes[:,0]),-1)))*self.cfg.position_scale_m
        validity=torch.cat((obj_conf,goal_conf),-1)>=self.cfg.geometry_confidence_gate
        return VisualBelief(state,hidden,visual.flatten(1),goal,obj_conf,goal_conf,sigma,nodes,edges,
            validity,obj_conf*qvalid,node_visual,edge_visual,velocity_valid,fresh,logits,
            self.measurement_visibility_head(torch.cat((hidden,nodes[:,0]),-1)),pixel,heatmap,visibility_logits,raw,
            last_position,measurement_age,last_q,orientation_age)

    def predict_control_residual(self,context,action,live,dt):
        """FP32 NN output converted to SI; runtime scales dt/control once."""
        n=live['actual_normal_impulse_Ns'];t=live['actual_tangent_impulse_world_Ns'];adh=live['attraction_impulse_world_Ns'].norm(dim=-1);gap=live['gap']
        # Aggregate eight support vertices as one edge; fingers remain separate.
        scale=max(self.cfg.mass_kg*self.cfg.velocity_scale_m_s,1e-20)
        load=torch.cat((n[...,None]/scale,t/scale,adh[...,None]/scale,gap[...,None]/self.cfg.position_scale_m,
            (n>0).to(n.dtype)[...,None]),-1)
        support=torch.cat((load[:,2:,:5].sum(1,keepdim=True),
            load[:,2:,5:6].amin(1,keepdim=True),load[:,2:,6:7].amax(1,keepdim=True)),-1)
        load=torch.cat((load[:,:2],support),1).flatten(1).float()
        raw=self.residual_head(torch.cat((context,action),-1).float())+self.residual_load_adapter(load)
        cap=self.cfg.mass_kg*self.cfg.residual_delta_v_cap_m_s
        return (torch.tanh(raw).reshape(-1,3,3)*cap).to(n.dtype)

    def imagine(self,belief,actions,mode='hybrid'):
        if mode not in ('hybrid','residual_off','physics_only'):raise ValueError('Full joint hybrid architecture; separate ablation architecture required')
        if actions.ndim!=3 or actions.shape[0]!=len(belief.hidden) or actions.shape[-1]!=5 or actions.shape[1]<1:raise ValueError('Actions [B,H,5] required')
        if not torch.isfinite(actions).all() or (actions.abs()>1).any():raise ValueError('Invalid action')
        if not bool(belief.geometry_valid.all()) or not bool(belief.velocity_valid.all()):raise ValueError('Neural geometry/consecutive velocity not ready; perception-only update required')
        current=belief;results=[];states=[];beliefs=[];prefix=torch.ones(len(actions),device=actions.device,dtype=torch.bool)
        for action in actions.unbind(1):
            h=self.imagination(torch.cat((current.hidden,current.graph_nodes[:,0],action),-1),current.hidden)
            context=torch.cat((h,current.graph_nodes[:,0]),-1)
            callback=(lambda live,dt:self.predict_control_residual(context,action,live,dt)) if mode=='hybrid' else None
            state=current.physical
            if mode=='physics_only':
                g,_,_=self.physics.gaps_and_normals(state);state=replace(state,contact_probability=torch.exp(-g.abs()/self.cfg.contact_gate_m))
            state,used=self.physics.step(state,action,callback)
            flag=getattr(self.physics,'last_physics_feasible',None)
            if not torch.is_tensor(flag):raise RuntimeError('Runtime must expose per-row physics feasibility')
            prefix=prefix&flag.detach().bool().reshape(-1)
            if getattr(self,'training_abort_on_invalid_chain',False) and not bool(flag.all()):
                raise InvalidPhysicalTrainingChain(len(results)+1,
                    [row[-1].detach().cpu().tolist() for row in results]+[flag.detach().bool().reshape(-1).cpu().tolist()])
            nr,er,_=self._raw_graph(state,belief.object_confidence)
            nv=self.node_prior(torch.cat((h[:,None].expand(-1,4,-1),action[:,None].expand(-1,4,-1),nr),-1).flatten(0,1),current.node_visual.flatten(0,1)).reshape(-1,4,64)
            ev=self.edge_prior(torch.cat((h[:,None].expand(-1,3,-1),action[:,None].expand(-1,3,-1),er),-1).flatten(0,1),current.edge_visual.flatten(0,1)).reshape(-1,3,32)
            nodes,edges=self.graph(nr,er,nv,ev,h);logits=self._events(h,nodes,edges)
            gap,_,_=self.physics.gaps_and_normals(state);contact=torch.exp(-gap.abs()/self.cfg.contact_gate_m)
            if mode!='physics_only':contact=contact*logits[...,0].sigmoid()
            state=replace(state,contact_probability=contact)
            nodes,edges=self._graph_visual(state,belief.object_confidence,nv,ev,h)
            hc=torch.cat((h,nodes[:,0]),-1)
            reward=self.reward_head(torch.cat((hc,(state.object_position_m-belief.goal_position_m)/self.cfg.position_scale_m),-1)).squeeze(-1)
            sigma=F.softplus(self.uncertainty_head(hc))*self.cfg.position_scale_m
            vis=self.measurement_visibility_head(hc)
            current=VisualBelief(state,h,belief.visual_features,belief.goal_position_m,belief.object_confidence,
                belief.goal_confidence,sigma,nodes,edges,belief.geometry_valid,belief.orientation_confidence,nv,ev,
                belief.velocity_valid,belief.fresh_geometry_valid,logits,vis)
            results.append((state.object_position_m,state.object_velocity_m_s,state.object_quaternion_wxyz,
                state.object_angular_velocity_rad_s,contact,logits.sigmoid(),logits,reward,sigma,used,vis,prefix.clone(),flag.detach().bool().reshape(-1).clone()))
            states.append(state);beliefs.append(current)
        columns=[torch.stack(values,1) for values in zip(*results)]
        return VisualPrediction(*columns,states,beliefs,current)

    forward=imagine


def restore_full_model(payload,*,runtime_path,runtime_sha256,device='cpu',backend='tensor',variant_builder=None,allow_observer_migration=False):
    """Explicit architecture/runtime restore; never falls back to legacy WM."""
    import hashlib,json,sys
    from pathlib import Path
    from Mini.contact_physics_v1.native_model.contracts import NativeCubeModelConfig
    if payload.get('architecture')!=ARCHITECTURE:
        if not (allow_observer_migration and payload.get('architecture')==PREVIOUS_ARCHITECTURE):
            raise ValueError('Explicit observer-only migration required; old source is never silently relabelled')
    root=Path(runtime_path).resolve()
    if hashlib.sha256((root/'source-manifest.json').read_bytes()).hexdigest()!=runtime_sha256:raise ValueError('Runtime SHA mismatch')
    protocol=payload['training_protocol']
    if protocol['runtime_manifest_sha256']!=runtime_sha256:raise ValueError('Checkpoint bound to a different physical predictor')
    sys.path.insert(0,str(root))
    from integrated_entry import prepare_integrated_model
    variant=protocol.get('variant_id','M0')
    if variant!='M0' and variant_builder is None:raise ValueError('Named ablation requires its verified variant builder')
    cfg=NativeCubeModelConfig(**payload['config'])
    model=FullVisualQAWMContact(cfg) if variant_builder is None else variant_builder(cfg,variant)
    model.load_state_dict(payload['state_dict'],strict=True);model=model.to(device)
    prepare_integrated_model(model,backend=backend,compile_geometry=False,strict=False,observer_source=None)
    if model.integrated_physics_provenance['release_manifest_sha256']!=runtime_sha256:raise RuntimeError('Imported stale runtime')
    model.observer_migration_report=dict(source_architecture=payload.get('architecture'),target_architecture=ARCHITECTURE,
        explicitly_authorized=bool(allow_observer_migration),neural_tensor_keys_and_shapes_unchanged=True,
        optimizer_updates_performed=0,qualification_promoted=False)
    from world_prior_observer import install_world_prior_observer
    return install_world_prior_observer(model)

