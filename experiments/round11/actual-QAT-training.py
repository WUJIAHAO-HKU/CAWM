"""Formal paired task-QAT components, with complete physical imagined rollouts."""
from contextlib import contextmanager
import torch
from profiles import set_precision_profile,clear_captured_rollout
from objectives import observed_belief,trajectory_scores,contact_distillation,rank_pair_loss,subset,select_rows

RECIPES={'ordinary':dict(consistency=False,ranking=False),'contact':dict(consistency=True,ranking=True),
         'contact_no_rank':dict(consistency=True,ranking=False),'rank_only':dict(consistency=False,ranking=True)}

class CommonBatchRejected(RuntimeError):
    def __init__(self,reason,details=None):super().__init__(reason);self.details=details or {}

class ScaledGradientOverflow(RuntimeError):pass

@contextmanager
def chain_abort(model,enabled):
    if not hasattr(model,'training_abort_on_invalid_chain'):raise RuntimeError('Formal source lacks the explicit training-chain abort contract')
    old=model.training_abort_on_invalid_chain;model.training_abort_on_invalid_chain=enabled
    try:yield
    finally:model.training_abort_on_invalid_chain=old

def _chain_error(error):
    return dict(actual_failed_step=int(error.step),actual_computed_validity=error.validity)

def ready(belief):return bool(belief.geometry_valid.all() and belief.velocity_valid.all())

def teacher_bundle(teacher,window,burn,horizon,device,InvalidChain):
    with torch.no_grad():
        b=observed_belief(teacher,window,burn,device)
        if not ready(b):raise CommonBatchRejected('teacher_neural_geometry_or_velocity_invalid')
        actions=window['raw']['actions'][burn:burn+horizon].transpose(0,1).to(device)
        try:
            with chain_abort(teacher,True):prediction=teacher.imagine(b,actions)
        except InvalidChain as error:raise CommonBatchRejected('teacher_full_physical_chain_invalid',_chain_error(error)) from error
        _,valid=trajectory_scores(prediction)
        if not bool(valid.all()):raise CommonBatchRejected('teacher_full_physical_chain_invalid',dict(valid=valid.cpu().tolist()))
    return dict(belief=b,prediction=prediction,actions=actions,rank_cache={})

def component_plan(recipes,profiles,batch,microbatch):
    result=[]
    for recipe in recipes:
        for profile in profiles:
            for start in range(0,batch,microbatch):result.append(dict(recipe=recipe,profile=profile,kind='task',start=start,end=start+microbatch))
            if RECIPES[recipe]['ranking']:
                for row in range(batch):result.append(dict(recipe=recipe,profile=profile,kind='ranking',start=row,end=row+1))
    return result

def backward_task(model,recipe,profile,selected,teacher,teacher_prediction,burn,horizon,device,coeff,
                  *,consistency_weight,InvalidChain,loss_scale=1.):
    from joint_objective import batch_windows,full_joint_objective
    set_precision_profile(model,profile);model.train();clear_captured_rollout(model)
    window=batch_windows(selected,burn,horizon)
    try:loss,motion,stats=full_joint_objective(model,window,0,burn,horizon,device)
    except InvalidChain as error:raise CommonBatchRejected('student_full_physical_chain_invalid',dict(profile=profile,recipe=recipe,**_chain_error(error))) from error
    if loss is None:raise CommonBatchRejected('student_task_window_rejected',dict(profile=profile,recipe=recipe,stats=stats))
    prediction=model._qat_last_prediction
    if prediction is None:raise RuntimeError('Full task objective did not execute imagined rollout')
    _,valid=trajectory_scores(prediction)
    if not bool(valid.all()):raise CommonBatchRejected('student_full_physical_chain_invalid',dict(profile=profile,recipe=recipe,valid=valid.cpu().tolist()))
    extra={};support={}
    if RECIPES[recipe]['consistency']:
        masks=window['events']['event_mask'][burn:burn+horizon].transpose(0,1).to(device)
        confidence=window['events']['event_confidence'][burn:burn+horizon].transpose(0,1).to(device)
        consistency,parts,support=contact_distillation(prediction,teacher_prediction,teacher,masks,confidence)
        loss=loss+consistency_weight*consistency;extra={k:float(v.detach()) for k,v in parts.items()}
    if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite whole-task QAT loss; no transaction committed')
    (loss*coeff*loss_scale).backward()
    masks=window['events']['event_mask'][burn:burn+horizon].bool()
    confidence=window['events']['event_confidence'][burn:burn+horizon]
    target=window['events']['event_target'][burn:burn+horizon]
    known=masks&(confidence>0)
    gaps=torch.stack([teacher.physics.gaps_and_normals(state)[0] for state in teacher_prediction.states],1).detach()
    near=(gaps[...,:2].abs().amin(-1)<=teacher.cfg.contact_gate_m)
    record=dict(kind='task',profile=profile,recipe=recipe,loss=float(loss.detach()),motion_loss=float(motion.detach()),
        full_task=stats,teacher_consistency=extra,contact_support=support,loss_coefficient=coeff,shared_loss_scale=loss_scale,
        physics_valid_windows=int(valid.sum()),physics_valid_controls=int(valid.sum())*horizon,
        teacher_finger_near_offsets=int(near.sum()),
        actual_event_positive=((target>=.5)&known).sum((0,1)).tolist(),actual_event_negative=((target<.5)&known).sum((0,1)).tolist(),
        actual_event_unknown=(~known).sum((0,1)).tolist())
    clear_captured_rollout(model)
    return record

def backward_ranking(model,recipe,profile,selected_one,teacher,bundle,row,candidates,burn,horizon,device,coeff,policy,InvalidChain,loss_scale=1.):
    from joint_objective import batch_windows
    if not RECIPES[recipe]['ranking']:raise ValueError('Ranking disabled for this recipe')
    set_precision_profile(model,profile);model.train()
    actions=candidates[row].to(device)
    if row not in bundle['rank_cache']:
        with torch.no_grad(),chain_abort(teacher,False):
            # This is an actual image-free complete physical rollout for each
            # candidate, not a synthetic score or a learned-core substitution.
            tp=teacher.imagine(subset(bundle['belief'],row).repeat_interleave(len(actions)),actions)
            ts,tv=trajectory_scores(tp,policy.discount)
        trajectory=dict(step_validity=tp.step_validity.cpu().tolist(),object_position_m=tp.object_position_m.cpu().tolist(),
            object_velocity_m_s=tp.object_velocity_m_s.cpu().tolist(),object_quaternion_wxyz=tp.object_quaternion_wxyz.cpu().tolist())
        bundle['rank_cache'][row]=(ts.detach(),tv.detach(),trajectory)
    ts,tv,teacher_trajectory=bundle['rank_cache'][row]
    window=batch_windows(selected_one,burn,horizon)
    belief=observed_belief(model,window,burn,device)
    if not ready(belief):raise CommonBatchRejected('student_ranking_current_geometry_invalid',dict(profile=profile,recipe=recipe))
    with chain_abort(model,False):prediction=model.imagine(belief.repeat_interleave(len(actions)),actions)
    ss,sv=trajectory_scores(prediction,policy.discount)
    loss,stats=rank_pair_loss(ss[None],ts[None],sv[None],tv[None],policy)
    if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite real-trajectory ranking loss')
    gradient_groups={}
    if stats['trained_pairs']>0:
        previous={n:None if p.grad is None else p.grad.detach().clone() for n,p in model.named_parameters()}
        (loss*coeff*loss_scale).backward()
        for name,param in model.named_parameters():
            if param.grad is None:continue
            delta=(param.grad if previous[name] is None else param.grad-previous[name])/loss_scale
            value=float(delta.detach().abs().max())
            if value>0:gradient_groups[name.split('.')[0]]=max(gradient_groups.get(name.split('.')[0],0.),value)
    record=dict(kind='ranking',profile=profile,recipe=recipe,loss=float(loss.detach()),loss_coefficient=coeff,shared_loss_scale=loss_scale,
        teacher_scores=ts.cpu().tolist(),student_scores=ss.detach().cpu().tolist(),teacher_valid=tv.cpu().tolist(),student_valid=sv.cpu().tolist(),
        teacher_trajectory=teacher_trajectory,student_trajectory=dict(step_validity=prediction.step_validity.cpu().tolist(),
            object_position_m=prediction.object_position_m.detach().cpu().tolist(),object_velocity_m_s=prediction.object_velocity_m_s.detach().cpu().tolist(),
            object_quaternion_wxyz=prediction.object_quaternion_wxyz.detach().cpu().tolist()),
        actual_teacher_and_student_imagine=True,horizon=horizon,candidates=len(actions),batch_global_abort_disabled_only_for_candidates=True,**stats)
    record['ranking_numerical_gradient_nonzero_groups']=gradient_groups
    record['ranking_backward_executed']=stats['trained_pairs']>0
    clear_captured_rollout(model)
    return record

def finite_gradient_evidence(model,*,scaled=False):
    evidence={}
    for name,param in model.named_parameters():
        group=name.split('.')[0];entry=evidence.setdefault(group,dict(tensors=0,nonzero_tensors=0,max_abs=0.))
        entry['tensors']+=1
        if param.grad is not None:
            if not bool(torch.isfinite(param.grad).all()):
                if scaled:raise ScaledGradientOverflow('Nonfinite scaled QAT gradient:'+name)
                raise RuntimeError('Nonfinite QAT gradient:'+name)
            value=float(param.grad.detach().abs().max());entry['max_abs']=max(entry['max_abs'],value);entry['nonzero_tensors']+=int(value>0)
    if not any(e['nonzero_tensors'] for e in evidence.values()):raise RuntimeError('Zero-gradient transaction cannot count as task QAT')
    return evidence
