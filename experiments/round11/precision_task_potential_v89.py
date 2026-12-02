"""Prediction-only task score with explicit XY precision and release membership.

This prospective development revision preserves the neural model and MPPI.
It retains the original3D goal term and adds XY precision at the declared task scale.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import hashlib,types
import torch


@dataclass(frozen=True)
class TaskPotential:
    distance_scale_m:float=50e-6
    goal_xy_scale_m:float=5e-6
    lift_scale_m:float=20e-6
    release_clearance_m:float=20e-6
    transport_xy_scale_m:float=25e-6
    goal_weight:float=2.
    reach_weight:float=1.
    lift_weight:float=1.
    release_weight:float=.25
    goal_xy_tolerance_m:float=5e-6
    support_gap_tolerance_m:float=.5e-6
    penetration_tolerance_m:float=.1e-6
    support_transition_scale_m:float=.5e-6

    def validate(self):
        if min(self.distance_scale_m,self.goal_xy_scale_m,self.lift_scale_m,
               self.release_clearance_m,self.transport_xy_scale_m,
               self.goal_xy_tolerance_m,self.support_gap_tolerance_m,
               self.penetration_tolerance_m,self.support_transition_scale_m)<=0:
            raise ValueError('Task geometry scales must be positive metres')
        if min(self.goal_weight,self.reach_weight,self.lift_weight,self.release_weight)<0:
            raise ValueError('Task weights must be nonnegative')
        return self


def geometry_potential(state,goal,*,physics,cfg,settings):
    p=settings.validate();position=state.object_position_m
    delta=position-goal;distance=delta.norm(dim=-1);xy=delta[...,:2].norm(dim=-1)
    gaps,_,_=physics.gaps_and_normals(state)
    finger_gap=gaps[...,:2].clamp_min(0)
    mean_gap=finger_gap.mean(-1);minimum_gap=finger_gap.amin(-1)
    # Membership is1 throughout the same declared target/support tolerance
    # region. Outside that region it decays smoothly, with zero boundary slope.
    xy_excess=(xy-p.goal_xy_tolerance_m).clamp_min(0)
    at_goal=torch.exp(-(xy_excess/p.goal_xy_scale_m).square())
    support_gap=gaps[...,2]
    support_excess=(-p.penetration_tolerance_m-support_gap).clamp_min(0)+(
        support_gap-p.support_gap_tolerance_m).clamp_min(0)
    supported=torch.exp(-(support_excess/p.support_transition_scale_m).square())
    completed_region=at_goal*supported
    height=support_gap.clamp_min(0)
    transport=1-torch.exp(-xy/p.transport_xy_scale_m)
    goal_3d_term=-p.goal_weight*torch.log1p(distance/p.distance_scale_m)
    # A3D distance at an elevated pose can have almost no XY gradient near
    # the target. The existing5um task scale keeps lateral alignment valuable
    # while the object is lifted; no observation or endpoint gate is changed.
    goal_xy_precision_term=-p.goal_weight*torch.log1p(xy/p.goal_xy_scale_m)
    goal_term=goal_3d_term+goal_xy_precision_term
    reach_term=-p.reach_weight*(1-completed_region)*torch.log1p(mean_gap/p.distance_scale_m)
    lift_term=p.lift_weight*transport*torch.tanh(height/p.lift_scale_m)
    release_term=p.release_weight*completed_region*torch.tanh(minimum_gap/p.release_clearance_m)
    total=goal_term+reach_term+lift_term+release_term
    return total,dict(goal=goal_term,goal_3d=goal_3d_term,goal_xy_precision=goal_xy_precision_term,reach=reach_term,lift=lift_term,release=release_term,
        predicted_goal_distance_m=distance,predicted_mean_finger_gap_m=mean_gap,
        predicted_minimum_finger_gap_m=minimum_gap,predicted_lift_height_m=height,
        predicted_goal_xy_m=xy,predicted_support_membership=supported,
        predicted_completed_region_membership=completed_region)


def install(model,settings=TaskPotential()):
    if getattr(model,'_visual_task_potential_installed',False):
        raise RuntimeError('Task potential is already installed')
    settings.validate();original=model.imagine
    receipt=dict(schema='qawm-predicted-visual-terminal-task-score-precision-v89',settings=asdict(settings),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        neural_architecture_or_weights_changed=False,learned_reward_retained=True,
        scripted_action_generator=False,simulator_state_or_outcomes_used=False,
        training_supervision_changed=False,formal_evaluation_qualified=False,
        change='Retain3D goal, reach, lift and release; add explicitXY precision at the existing5um task scale')
    def imagine(self,belief,actions,mode='hybrid'):
        prediction=original(belief,actions,mode=mode)
        values=[];components=[]
        for state in prediction.states:
            value,terms=geometry_potential(state,belief.goal_position_m,
                physics=self.physics,cfg=self.cfg,settings=settings)
            values.append(value);components.append(terms)
        prediction.visual_task_potential=torch.stack(values,1)
        prediction.visual_task_potential_components={k:torch.stack([x[k] for x in components],1) for k in components[0]}
        receipt['last_terminal_components']={k:x[:,-1].detach().cpu().tolist()
            for k,x in prediction.visual_task_potential_components.items()}
        return prediction
    model.imagine=types.MethodType(imagine,model)
    model._visual_task_potential_installed=True
    model._visual_task_potential_receipt=receipt
    return receipt


def terminal_score(prediction,budget,learned_score,valid):
    potential=getattr(prediction,'visual_task_potential',None)
    if not torch.is_tensor(potential) or potential.shape!=prediction.reward.shape[:2]:
        raise RuntimeError('Explicit predicted-geometry terminal task score is missing')
    valid=valid&torch.isfinite(potential).all(1)
    return learned_score+(budget.discount**budget.horizon)*potential[:,-1],valid
