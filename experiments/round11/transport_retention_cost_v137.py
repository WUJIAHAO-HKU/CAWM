"""Soft MPC transport-risk cost; never an action generator or task script.

Opening while the model predicts unsupported transport away from the target
has a cost. All five actions remain admissible; the complete world model and
MPC still choose them. Opening at a supported placement or directly over the
target is unpenalized. The learned reward and original task potential remain.
"""
from pathlib import Path
from dataclasses import dataclass,asdict
import hashlib,sys,torch

@dataclass(frozen=True)
class RetentionCost:
    weight:float=30.
    height_scale_m:float=5e-6
    transport_xy_scale_m:float=25e-6
    def validate(self):
        if self.weight<0 or self.height_scale_m<=0 or self.transport_xy_scale_m<=0:raise ValueError('Nonnegative cost and positive SI scales required')
        return self

def values(states,initial,actions,goal,physics,settings):
    settings.validate();cost=[]
    for k,start in enumerate([initial]+list(states[:-1])):
        gap,_,_=physics.gaps_and_normals(start)
        height=gap[:,2].clamp_min(0)
        xy=(start.object_position_m[:,:2]-goal[:,:2]).norm(dim=-1)
        unsupported=torch.tanh(height/settings.height_scale_m)
        away=1-torch.exp(-xy/settings.transport_xy_scale_m)
        opening=actions[:,k,4].clamp_min(0)
        cost.append(settings.weight*unsupported*away*opening.square())
    return torch.stack(cost,1)

def install(policy,settings=RetentionCost()):
    settings.validate();model=policy.model
    if hasattr(model,'_transport_retention_cost'):raise RuntimeError('Use fresh model')
    previous=model.imagine
    module=next(sys.modules[c.__module__] for c in type(policy.planner).__mro__ if c.__module__ in sys.modules and hasattr(sys.modules[c.__module__],'trajectory_scores'))
    original_score=module.trajectory_scores
    receipt=dict(schema='qawm-soft-predicted-transport-retention-cost-v137',settings=asdict(settings),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        role='Additional deployment MPC task cost; learned world-model reward retained',
        source='Predicted physical states, visual target, candidate actions only',
        actual_actions_overridden=False,success_gates_changed=False,NN_architecture_or_weights_changed=False,
        training_or_QAT_loss_unchanged=True,QAT_rank_analysis_must_report_base_and_final_scores=True,
        scope='Prospective development choice; matched across float/ablations/precision profiles')
    def imagine(belief,actions,*args,**kwargs):
        p=previous(belief,actions,*args,**kwargs)
        p.transport_retention_cost=values(p.states,belief.physical.repeat_interleave(len(actions)//len(belief.hidden)) if len(actions)!=len(belief.hidden) else belief.physical,
            actions,belief.goal_position_m,model.physics,settings)
        return p
    def score(pred,budget):
        result,valid=original_score(pred,budget)
        cost=pred.transport_retention_cost
        discount=cost.new_tensor(budget.discount)**torch.arange(cost.shape[1],device=cost.device)
        penalty=(cost*discount).sum(1)
        return result-penalty,valid&torch.isfinite(penalty)
    model.imagine=imagine;module.trajectory_scores=score;model._transport_retention_cost=receipt
    return receipt
