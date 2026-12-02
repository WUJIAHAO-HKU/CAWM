"""Formal QAWM-Contact MPPI: learned reward, weighted updates, audited mean.

No analytic grasp/place controller and no best-sample substitution. A failed
candidate catalogue or returned mean is recorded as a planning failure. The
same implementation/budget is shared by the full model and fixed-budget
architectural ablations.
"""
from dataclasses import dataclass,asdict
import torch

@dataclass(frozen=True)
class MPPIBudget:
    horizon:int=10
    candidates:int=128
    iterations:int=2
    noise_std:float=.35
    temperature:float=1.
    discount:float=.99
    profile:str='FP32'

    def validate(self):
        if min(self.horizon,self.candidates,self.iterations)<1:
            raise ValueError('Positive MPPI dimensions required')
        if self.noise_std<=0 or self.temperature<=0 or not 0<self.discount<=1:
            raise ValueError('Invalid MPPI covariance/temperature/discount')
        if self.profile not in ('FP32','FP16','W8A8'):raise ValueError('Unknown precision profile')
        return self

class PlanningFailure(RuntimeError):
    def __init__(self,reason,record):
        super().__init__(reason);self.record=record

def trajectory_scores(prediction,budget):
    reward=prediction.reward
    if reward.ndim==3 and reward.shape[-1]==1:reward=reward[:,:,0]
    if reward.ndim!=2 or reward.shape[1]!=budget.horizon:raise ValueError('Reward must be[B,H,1]')
    flags=getattr(prediction,'step_validity',None)
    if not torch.is_tensor(flags) or flags.dtype!=torch.bool or flags.shape!=reward.shape:
        raise RuntimeError('Missing explicit per-control-step physical/model validity')
    valid=flags.all(1)&torch.isfinite(reward).all(1)
    for name in ('object_position_m','object_velocity_m_s','object_quaternion_wxyz'):
        value=getattr(prediction,name,None)
        if value is None:raise RuntimeError('Missing predicted state '+name)
        valid &=torch.isfinite(value).reshape(len(reward),-1).all(1)
    discount=reward.new_tensor(budget.discount)**torch.arange(budget.horizon,device=reward.device)
    score=(reward*discount).sum(1,dtype=torch.float32)
    return score,valid

def mppi_update(proposals,scores,valid,temperature,*,nominal=None,noise_std=None):
    if not bool(valid.any()):raise ValueError('No valid candidate')
    masked=torch.where(valid,scores,torch.full_like(scores,-float('inf')))
    logits=(masked-masked.max())/temperature
    if nominal is not None:
        if noise_std is None or noise_std<=0:raise ValueError('Importance correction requires noise scale')
        # Likelihood-ratio correction for Gaussian perturbations around the
        # current nominal sequence relative to the zero-action reference.
        # Bounded actions use the declared projected-Gaussian approximation.
        log_ratio=-(nominal[None]*(proposals-nominal[None])).sum((1,2))/(noise_std**2)
        logits=logits+log_ratio
    weights=torch.softmax(logits,0)
    return (weights[:,None,None]*proposals).sum(0),weights

class FormalMPPI:
    def __init__(self,model,*,budget=MPPIBudget(),mode='hybrid',qualification=None,
                 profile_setter=None,record_callback=None):
        self.model=model;self.budget=budget.validate();self.mode=mode
        self.qualification=qualification or {};self.profile_setter=profile_setter
        self.record_callback=record_callback;self._warm_sequence=None

    def reset(self):self._warm_sequence=None

    def _check_ready(self,belief):
        if self.model.training:raise RuntimeError('MPPI requires eval()')
        if len(belief.hidden)!=1:raise ValueError('One physical robot scene per planning call')
        if int(self.model.world_optimizer_steps)<=0:raise RuntimeError('No actual motion training')
        for key in ('learned_observation_validated','reward_head_trained','declared_native_condition_validated'):
            if self.qualification.get(key) is not True:raise RuntimeError('Unqualified formal planning component:'+key)
        if self.qualification.get('scope') not in ('formal_validation','formal_final_test'):
            raise RuntimeError('Explicit formal evaluation scope required')
        gate=self.model.cfg.geometry_confidence_gate
        confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
        if not bool(torch.isfinite(confidence).all() and (confidence>=gate).all()):
            raise RuntimeError('Current learned visual geometry invalid')

    def _record(self,record):
        if self.record_callback is not None:self.record_callback(record)

    @torch.no_grad()
    def plan(self,belief,*,budget=None,generator=None):
        self._check_ready(belief);b=(budget or self.budget).validate()
        if b.profile!='FP32' and self.profile_setter is None:
            raise RuntimeError('Selected precision lacks an explicit shared-weight profile setter')
        if self.profile_setter is not None:self.profile_setter(self.model,b.profile)
        like=belief.hidden
        if self._warm_sequence is None:mean=like.new_zeros(b.horizon,5)
        else:
            shifted=torch.cat((self._warm_sequence[1:],torch.zeros_like(self._warm_sequence[:1])),0)
            mean=torch.cat((shifted[:b.horizon],like.new_zeros(max(0,b.horizon-len(shifted)),5)),0).to(like)
        record=dict(optimizer='MPPI',budget=asdict(b),mode=self.mode,iterations=[],
            analytic_task_controller=False,best_sample_substitution=False,
            importance_correction='Gaussian reference likelihood ratio',
            bounded_sampling='projected Gaussian perturbations',
            qualification_scope=self.qualification['scope'])
        for iteration in range(b.iterations):
            noise=torch.randn(b.candidates,b.horizon,5,device=like.device,dtype=like.dtype,
                              generator=generator)*b.noise_std
            actions=(mean[None]+noise).clamp(-1,1);actions[0]=mean
            prediction=self.model.imagine(belief.repeat_interleave(b.candidates),actions,mode=self.mode)
            scores,valid=trajectory_scores(prediction,b)
            step=dict(iteration=iteration,proposals=actions.cpu().tolist(),scores=scores.cpu().tolist(),
                      feasible=valid.cpu().tolist(),feasible_count=int(valid.sum()))
            if not bool(valid.any()):
                record['iterations'].append(step);record.update(outcome='no_feasible_candidates',executed_actions=0)
                self._record(record);raise PlanningFailure(record['outcome'],record)
            mean,weights=mppi_update(actions,scores,valid,b.temperature,nominal=mean,noise_std=b.noise_std)
            step['weights']=weights.cpu().tolist();step['updated_nominal_sequence']=mean.cpu().tolist()
            record['iterations'].append(step)
        # A mixture of feasible modes can itself be infeasible. Validate the
        # sequence actually returned; never use a sampled score for the mean.
        returned=self.model.imagine(belief,mean[None],mode=self.mode)
        score,valid=trajectory_scores(returned,b)
        record.update(returned_sequence=mean.cpu().tolist(),returned_score=float(score[0]),
            returned_feasible=bool(valid[0]),returned_mean_re_evaluated=True,
            horizon=b.horizon,candidates=b.candidates,iterations_count=b.iterations)
        if not bool(valid[0]):
            record.update(outcome='weighted_mean_infeasible',executed_actions=0)
            self._record(record);raise PlanningFailure(record['outcome'],record)
        self._warm_sequence=mean.detach().clone()
        record.update(outcome='plan_ready',first_action=mean[0].cpu().tolist())
        self._record(record)
        return mean[0].clone(),record
