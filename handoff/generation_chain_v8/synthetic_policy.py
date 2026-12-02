"""Synthetic closed-loop adapter using the saved native neural components.

Geometry is explicitly supplied by the synthetic state sensor. This does not
invoke the native RGB triangulator, native contact solver, or formal MPPI gate.
No original production model or simulator is modified.
"""
from contextlib import nullcontext
from types import SimpleNamespace
from pathlib import Path
import json,sys,time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
BASE=Path('/root/blockdata/qawm-paper-results')
V7=BASE/'executable-bindings-v7-20261106';V6=BASE/'episode-linkage-v6-20261106'
sys.path[:0]=[str(V7),str(V6)]
import run_bindings as native
from engine import action_to,transition
from learned_allocator import features
from synthetic_allocator_loader import SyntheticExecutionAllocator

POLICIES=('M0_fp32','A1_fp32','A2_fp32','A3_fp32','contact_fp16','ordinary_int8','contact_int8','adaptive_contact')

def project(points,state,view):
    if view==0:
        u=(points[:,0]+220)/360*511;v=(160-points[:,2])/180*511
    else:
        u=(points[:,1]-state[4]+65)/130*511;v=(state[5]+70-points[:,2])/140*511
    return np.stack([u,v],-1)
def anchors(state):
    cube=state[:3];left=state[3:6]+[0,-state[6]/2,0];right=state[3:6]+[0,state[6]/2,0]
    return np.stack([cube,left,right,[0,0,0.]])
def render(state):
    out=np.full((2,3,512,512),230,np.uint8);pts=anchors(state)
    for v in range(2):
        uv=project(pts,state,v)
        for j,(x,y) in enumerate(uv):
            radius=9 if v==0 else 35;radius=radius if j==0 else 5
            if 0<=x<512 and 0<=y<512:
                x,y=int(x),int(y);color=[90,105,120] if j==0 else [180,120,60] if j<3 else [70,155,90]
                out[v,:,max(0,y-radius):min(512,y+radius+1),max(0,x-radius):min(512,x+radius+1)]=np.asarray(color)[:,None,None]
    return out
def graph_raw(states):
    # 12 declared synthetic channels; dimensions match native graph operators.
    nodes=[];edges=[]
    for s in states:
        points=anchors(s);n=np.zeros((4,12),np.float32);n[:,:3]=points/150;n[:,6]=25/150;n[:,7:11]=np.eye(4);n[:,11]=1
        e=np.zeros((3,12),np.float32);e[:,:3]=(points[1:]-points[0])/150;e[:,6]=np.linalg.norm(e[:,:3],axis=1);e[:,7:10]=np.eye(3);e[:,10]=s[7];e[:,11]=s[8]
        nodes.append(n);edges.append(e)
    return torch.tensor(np.asarray(nodes),device='cuda'),torch.tensor(np.asarray(edges),device='cuda')

class SyntheticPolicy:
    def __init__(self,name):
        self.name=name;self.exe=None;self.allocator=None
        if name.startswith(('M0','A1','A2','A3')):
            variant=name.split('_')[0];self.checkpoint=V7/f'ablations/{variant}.pt'
            payload=torch.load(self.checkpoint,map_location='cpu',weights_only=False)
            self.model=native.restore_variant(payload,runtime_path=native.B['runtime']['path'],runtime_sha256=native.B['runtime']['sha256'],device='cuda')
            self.fixed_profile='FP32'
        else:
            base=torch.load(native.V4/'float/checkpoint.pt',map_location='cpu',weights_only=False)
            self.model=native.restore(base,device='cuda');recipe='ordinary' if name.startswith('ordinary') else 'contact'
            self.checkpoint=V7/f'qat/{recipe}.pt'
            p=SimpleNamespace(model=self.model,planner=SimpleNamespace(),_static_residual_cache={})
            self.exe,_=native.load_qat(p,self.checkpoint,V7/f'qat/{recipe}-binding.json')
            self.fixed_profile='FP16' if name.endswith('fp16') else 'W8A8'
            if name=='adaptive_contact':self.allocator=SyntheticExecutionAllocator(V7/'allocator/utility.pt',qat_sha256=native.sha(self.checkpoint))
        self.model.eval().requires_grad_(False);self.hidden=torch.zeros(1,128,device='cuda');self.previous_action=np.zeros(5)
    def reset(self):self.hidden.zero_();self.previous_action=np.zeros(5)
    @torch.no_grad()
    def observe(self,state):
        rgb=render(state);t=torch.tensor(rgb[None],device='cuda');m=self.model
        visual,heatmap,spatial=m.vision.encode(t)
        # Synthetic known geometry supplies ROI coordinates; no claim of inferred geometry.
        points=anchors(state);node_views=[];edge_views=[]
        for view in range(2):
            for pp,collection in [(points,node_views),((points[:1]+points[1:])/2,edge_views)]:
                uv=project(pp,state,view);ix=np.clip(np.rint(uv[:,0]/511*31).astype(int),0,31);iy=np.clip(np.rint(uv[:,1]/511*31).astype(int),0,31)
                collection.append(spatial[0,view,:,iy,ix].T)
        nv=m.node_roi_project(torch.cat([torch.stack(node_views).mean(0),torch.ones(4,2,device='cuda')],-1))[None]
        ev=m.edge_roi_project(torch.cat([torch.stack(edge_views).mean(0),torch.ones(3,2,device='cuda')],-1))[None]
        nr,er=graph_raw([state]);nodes,edges=m.graph(nr,er,nv,ev,self.hidden)
        robot_dim=m.fusion[0].in_features-1024-64;robot=torch.zeros(1,robot_dim,device='cuda');robot[0,:min(12,robot_dim)]=torch.tensor(state[:min(12,robot_dim)],device='cuda')/150
        fused=m.fusion(torch.cat([visual.flatten(1),nodes[:,0],robot],-1))
        self.hidden=m.posterior(torch.cat([fused,torch.tensor(self.previous_action[None],dtype=torch.float32,device='cuda')],-1),self.hidden)
        events=m._events(self.hidden,nodes,edges)
        self.belief=SimpleNamespace(hidden=self.hidden,event_logits=events,geometry_valid=torch.ones(1,2,dtype=torch.bool,device='cuda'),velocity_valid=torch.ones(1,1,dtype=torch.bool,device='cuda'),physical=SimpleNamespace(object_position_m=torch.tensor(state[:3][None]*1e-6,device='cuda')),goal_position_m=torch.tensor([[0.,0.,25e-6]],device='cuda'),nodes=nodes,edges=edges,node_visual=nv,edge_visual=ev)
        return rgb,dict(hidden=self.hidden,nodes=nodes,edges=edges,event_logits=events,orientation_raw=m.orientation_head(torch.cat([fused,self.hidden],-1)),visibility_logits=m.visibility_head(visual),geometry_source='synthetic known-state sensor; not network-estimated pose')
    def allocation(self):
        if self.allocator:
            x=features(self.belief,remaining_seconds=10,memory_bytes=2**30,recent={})
            chosen,values=self.allocator.select(x,remaining_seconds=10,memory_bytes=2**30)
            return chosen,dict(feature=x,utilities=values,allocator_sha256=self.allocator.sha256,kind='learned_utility',cost_scope='v7 neural probe catalogue, not full-loop costs')
        return dict(profile=self.fixed_profile,horizon=5,candidates=16,iterations=1),dict(kind='fixed')
    @torch.no_grad()
    def plan(self,state,goal,aperture,phase,persistent,seed):
        m=self.model;b=self.belief;cfg,allocation=self.allocation();K,H=cfg['candidates'],cfg['horizon'];rng=np.random.default_rng(seed)
        states=np.repeat(state[None],K,axis=0);goals=np.repeat(np.asarray(goal)[None],K,axis=0)
        if phase=='release':
            goals[:K//2]=state[3:6]+[0,0,80];goals[K//2:]=state[3:6]+[8,0,-8]
        h=b.hidden.expand(K,-1).clone();nodes=b.nodes.expand(K,-1,-1);nv=b.node_visual.expand(K,-1,-1).clone();ev=b.edge_visual.expand(K,-1,-1).clone()
        scores=torch.zeros(K,device='cuda');seq=[];predicted=[];rewards=[];events=[];residuals=[];before=dict(self.exe.calls) if self.exe else {};start=time.perf_counter()
        context=self.exe.profile(cfg['profile']) if self.exe else nullcontext()
        phase_context=native.precision_phase(m,'imagination') if self.exe else nullcontext()
        with context,phase_context:
            for step in range(H):
                action=np.stack([action_to(s,g,aperture) for s,g in zip(states,goals)])
                noise=rng.normal(0,.045,(K,5));noise[:,3]=0;noise[0]=0;noise[K//2]=0
                action=np.clip(action+noise,-1,1);at=torch.tensor(action,dtype=torch.float32,device='cuda')
                h=m.imagination(torch.cat([h,nodes[:,0],at],-1),h)
                ctx=torch.cat([h,nodes[:,0]],-1)
                residual=torch.zeros(K,9,device='cuda') if not hasattr(m,'residual_head') else m.residual_head(torch.cat([ctx,at],-1))+m.residual_load_adapter(torch.zeros(K,21,device='cuda'))
                # Fixed declared predictive priors; held-out simulator parameters are not supplied.
                nxt=np.stack([transition(s,a,persistent,.5,1.,push_free=phase=='release') for s,a in zip(states,action)])
                correction=np.tanh(residual[:,:3].cpu().numpy())*.05*((nxt[:,7]+nxt[:,8])>0)[:,None]
                nxt[:,:3]+=correction;nxt[:,2]=np.maximum(25,nxt[:,2])
                nr,er=graph_raw(nxt)
                nv=m.node_prior(torch.cat([h[:,None].expand(-1,4,-1),at[:,None].expand(-1,4,-1),nr],-1).flatten(0,1),nv.flatten(0,1)).reshape(K,4,64)
                ev=m.edge_prior(torch.cat([h[:,None].expand(-1,3,-1),at[:,None].expand(-1,3,-1),er],-1).flatten(0,1),ev.flatten(0,1)).reshape(K,3,32)
                nodes,edges=m.graph(nr,er,nv,ev,h);logits=m._events(h,nodes,edges)
                ctx=torch.cat([h,nodes[:,0]],-1);delta=torch.tensor((nxt[:,:3]-[0,0,25])/150,dtype=torch.float32,device='cuda')
                reward=m.reward_head(torch.cat([ctx,delta],-1)).flatten()
                hand_error=np.linalg.norm(nxt[:,3:6]-goals,axis=1)/150+np.abs(nxt[:,6]-aperture)/100
                if phase=='release':
                    cost=np.linalg.norm(nxt[:,:3]-[0,0,25],axis=1)/25+2*nxt[:,8]+.1*hand_error
                else:cost=hand_error
                scores+=(.99**step)*(.05*reward-torch.tensor(cost,dtype=torch.float32,device='cuda'))
                seq.append(at);predicted.append(nxt.copy());rewards.append(reward);events.append(logits.sigmoid());residuals.append(residual);states=nxt
        sequences=torch.stack(seq,1);weight=torch.softmax((scores-scores.max())/.02,0)
        returned=(sequences*weight[:,None,None]).sum(0);action=returned[0].cpu().numpy()
        self.previous_action=action.copy();torch.cuda.synchronize()
        record=dict(configuration=cfg,allocation=allocation,candidates=sequences,predicted_states=np.stack(predicted,1),
          neural_rewards=torch.stack(rewards,1),event_probabilities=torch.stack(events,1),residual_outputs=torch.stack(residuals,1),
          scores=scores,MPPI_weights=weight,returned_sequence=returned,highest_score_sample=int(scores.argmax()),
          executed_action_semantics='first action of softmax-weighted candidate sequence',phase=phase,goal=np.asarray(goal),
          elapsed_seconds=time.perf_counter()-start,kernel_calls={k:self.exe.calls[k]-before[k] for k in before} if self.exe else {},
          scorer='discounted explicit synthetic task cost + 0.05 native learned reward; softmax temperature 0.02',
          dynamics='v6 quasistatic predictive proxy + bounded neural residual; not native physics solver')
        return action,record
