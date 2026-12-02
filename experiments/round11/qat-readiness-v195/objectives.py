"""Whole-trajectory teacher consistency and real-candidate score ordering."""
from dataclasses import dataclass,fields,is_dataclass,replace
import hashlib,importlib.util,sys
from pathlib import Path
import torch
from torch.nn import functional as F

@dataclass(frozen=True)
class RankingPolicy:
    candidates:int=4
    noise_std:float=.35
    discount:float=.99
    near_tie_abs:float=1e-4
    near_tie_rel:float=1e-3
    temperature:float=1.

_score_backend=None

def bind_formal_score(path,expected_sha):
    global _score_backend
    path=Path(path).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha:raise ValueError('Formal MPPI score source changed')
    name='_qawm_formal_task_qat_mppi_score';spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module)
    if not callable(getattr(module,'trajectory_scores',None)):raise ValueError('Formal score API absent')
    _score_backend=module

def trajectory_scores(prediction,discount=.99):
    if _score_backend is None:raise RuntimeError('Bind the exact formal MPPI score before QAT; no surrogate score fallback')
    budget=_score_backend.MPPIBudget(horizon=prediction.reward.shape[1],discount=discount)
    return _score_backend.trajectory_scores(prediction,budget)

def rank_pair_loss(student,teacher,student_valid,teacher_valid,policy=RankingPolicy()):
    if student.ndim!=2 or teacher.shape!=student.shape:raise ValueError('Scores[B,K] on identical candidates required')
    common=student_valid&teacher_valid&torch.isfinite(student)&torch.isfinite(teacher)
    s=torch.where(common,student.float(),torch.zeros_like(student,dtype=torch.float32))
    t=torch.where(common,teacher.detach().float(),torch.zeros_like(teacher,dtype=torch.float32))
    ds=s[:,:,None]-s[:,None,:];dt=t[:,:,None]-t[:,None,:]
    upper=torch.triu(torch.ones_like(ds,dtype=torch.bool),diagonal=1)
    pair=upper&common[:,:,None]&common[:,None,:]
    threshold=policy.near_tie_abs+policy.near_tie_rel*torch.maximum(t.abs()[:,:,None],t.abs()[:,None,:])
    known=pair&(dt.abs()>threshold)
    term=F.softplus(-dt.sign()*ds/policy.temperature)
    loss=torch.where(known,term,torch.zeros_like(term)).sum()/known.sum().clamp_min(1)
    stats=dict(total_possible_pairs=int(upper.sum()),common_valid_pairs=int(pair.sum()),near_ties_masked=int((pair&~known).sum()),
        trained_pairs=int(known.sum()),ordering_agreement_count=int(((ds.sign()==dt.sign())&known).sum()),
        valid_teacher_candidates=int(teacher_valid.sum()),valid_student_candidates=int(student_valid.sum()))
    return loss,stats

def candidate_actions(recorded_actions,generator,policy=RankingPolicy()):
    if policy.candidates<2:raise ValueError('At least two real trajectories for ranking')
    B,H,A=recorded_actions.shape
    if A!=5:raise ValueError('Five-dimensional actions required')
    noise=torch.randn(B,policy.candidates,H,5,generator=generator,device='cpu').to(recorded_actions)*policy.noise_std
    actions=(recorded_actions[:,None]+noise).clamp(-1,1)
    actions[:,0]=recorded_actions
    return actions

def subset(value,index):
    if torch.is_tensor(value):return value if value.ndim==0 else value[index:index+1]
    if is_dataclass(value):return replace(value,**{f.name:subset(getattr(value,f.name),index) for f in fields(value)})
    if value is None:return None
    raise TypeError('Unexpected non-public belief component:'+str(type(value)))

def select_rows(value,index):
    if torch.is_tensor(value):return value if value.ndim==0 else value[index]
    if is_dataclass(value):return replace(value,**{f.name:select_rows(getattr(value,f.name),index) for f in fields(value)})
    if isinstance(value,(list,tuple)):return type(value)(select_rows(v,index) for v in value)
    if value is None:return None
    raise TypeError('Unexpected predicted component:'+str(type(value)))

def observed_belief(model,window,burn_in,device):
    from joint_objective import observation_at
    belief=None
    for frame in range(burn_in+1):belief=model.observe(observation_at(window,frame,device),belief,initial_velocity_is_known_zero=False)
    return belief

def _weighted_mean(value,weight):return (value*weight).sum()/weight.sum().clamp_min(1)

def contact_distillation(student,teacher,teacher_model,event_mask,event_confidence):
    """Teacher quantities are learned public-RGB predictions, not simulation labels."""
    s,t=student,teacher;c=teacher_model.cfg
    valid=s.step_validity.all(1)&t.step_validity.all(1)
    B,H=s.object_position_m.shape[:2];mask=valid[:,None].expand(-1,H)
    gaps=torch.stack([teacher_model.physics.gaps_and_normals(state)[0] for state in t.states],1).detach()
    finger_gap=gaps[...,:2].abs().amin(-1);weight=(1+torch.exp(-finger_gap/c.contact_gate_m))*mask
    position=((s.object_position_m-t.object_position_m.detach())/c.position_scale_m).square().mean(-1)
    velocity=((s.object_velocity_m_s-t.object_velocity_m_s.detach())/c.velocity_scale_m_s).square().mean(-1)
    from full_model import cube_symmetry_quaternions,_quaternion_multiply
    sym=cube_symmetry_quaternions().to(s.object_quaternion_wxyz)
    tq=_quaternion_multiply(t.object_quaternion_wxyz.detach()[:,:,None],sym[None,None])
    orientation=1-(s.object_quaternion_wxyz[:,:,None]*tq).sum(-1).square().amax(-1).clamp(0,1)
    nodes=torch.stack([b.graph_nodes for b in s.beliefs],1);tnodes=torch.stack([b.graph_nodes for b in t.beliefs],1).detach()
    edges=torch.stack([b.graph_edges for b in s.beliefs],1);tedges=torch.stack([b.graph_edges for b in t.beliefs],1).detach()
    hidden=torch.stack([b.hidden for b in s.beliefs],1);thidden=torch.stack([b.hidden for b in t.beliefs],1).detach()
    graph=(nodes-tnodes).square().mean((-1,-2))+(edges-tedges).square().mean((-1,-2))+(hidden-thidden).square().mean(-1)
    ev=F.binary_cross_entropy_with_logits(s.event_logits,t.event_logits.detach().sigmoid(),reduction='none')
    emask=event_mask.to(ev)*event_confidence.to(ev)*weight[:,:,None,None]
    terms=dict(teacher_geometry=_weighted_mean(position+velocity+orientation,weight),teacher_graph=_weighted_mean(graph,weight),
        teacher_visible_events=_weighted_mean(ev,emask))
    stats=dict(full_valid_rows=int(valid.sum()),total_rows=B,offsets=B*H,finger_near_offsets=int(((finger_gap<=c.contact_gate_m)&mask).sum()),
        contact_weight_min=float(weight[mask].min()) if bool(mask.any()) else None,contact_weight_max=float(weight[mask].max()) if bool(mask.any()) else None,
        contact_weight_mean=float(weight[mask].mean()) if bool(mask.any()) else None,known_event_slots=int((event_mask.bool()&mask[:,:,None,None]).sum()))
    return sum(terms.values()),terms,stats
