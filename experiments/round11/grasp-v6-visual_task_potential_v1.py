"""Prospective terminal task score on predicted visual-belief geometry.

The full learned transition, reward head and contact constraints are retained.
This module never generates an action, reads an environment or assigns labels.
The learned discounted return is augmented by an explicit terminal task score.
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

    def validate(self):
        if min(self.distance_scale_m,self.goal_xy_scale_m,self.lift_scale_m,
               self.release_clearance_m,self.transport_xy_scale_m)<=0:
            raise ValueError('Task geometry scales must be positive metres')
        if min(self.goal_weight,self.reach_weight,self.lift_weight,self.release_weight)<0:
            raise ValueError('Task weights must be nonnegative')
        return self


def geometry_potential(state,goal,*,physics,cfg,settings):
    """Use only the model's predicted state and declared geometric priors."""
    p=settings.validate();position=state.object_position_m
    delta=position-goal;distance=delta.norm(dim=-1);xy=delta[...,:2].norm(dim=-1)
    gaps,_,_=physics.gaps_and_normals(state)
    finger_gap=gaps[...,:2].clamp_min(0)
    mean_gap=finger_gap.mean(-1);minimum_gap=finger_gap.amin(-1)
    # All terms are continuous scores. They do not switch action generators,
    # impose a trajectory or change contact/solver feasibility.
    at_goal=torch.exp(-(xy/p.goal_xy_scale_m).square())
    height=(position[...,2]-state.support_plane_z_m.reshape(-1)-cfg.cube_half_side_m).clamp_min(0)
    transport=1-torch.exp(-xy/p.transport_xy_scale_m)
    goal_term=-p.goal_weight*torch.log1p(distance/p.distance_scale_m)
    reach_term=-p.reach_weight*(1-at_goal)*torch.log1p(mean_gap/p.distance_scale_m)
    lift_term=p.lift_weight*transport*torch.tanh(height/p.lift_scale_m)
    release_term=p.release_weight*at_goal*torch.tanh(minimum_gap/p.release_clearance_m)
    total=goal_term+reach_term+lift_term+release_term
    return total,dict(goal=goal_term,reach=reach_term,lift=lift_term,release=release_term,
        predicted_goal_distance_m=distance,predicted_mean_finger_gap_m=mean_gap,
        predicted_lift_height_m=height,predicted_goal_xy_m=xy)


def install(model,settings=TaskPotential()):
    if getattr(model,'_visual_task_potential_installed',False):
        raise RuntimeError('Task potential is already installed')
    settings.validate();original=model.imagine
    receipt=dict(schema='qawm-predicted-visual-terminal-task-score-v1',settings=asdict(settings),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        neural_architecture_or_weights_changed=False,learned_reward_retained=True,
        scripted_action_generator=False,simulator_state_or_outcomes_used=False,
        training_supervision_changed=False,formal_evaluation_qualified=False)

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
