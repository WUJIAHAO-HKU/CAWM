"""Full-rank AR(1) MPPI proposals with the matching Gaussian correction.

This is an optimizer-only development candidate: no task direction, action
template, object pose truth, neural approximation or physical module removal.
Each time marginal retains the original standard deviation and all5 controls.
Bounds retain the baseline's disclosed projected-Gaussian approximation.
"""
from dataclasses import asdict
import hashlib
import math
import sys
from types import MethodType


def ar1_noise(epsilon,noise_std,rho):
    if not 0<=rho<1:raise ValueError('AR1 correlation must be in[0,1)')
    if noise_std<=0:raise ValueError('Positive marginal standard deviation required')
    if rho==0:return epsilon*noise_std
    values=[epsilon[:,0]*noise_std]
    innovation=noise_std*math.sqrt(1-rho*rho)
    for offset in range(1,epsilon.shape[1]):
        values.append(rho*values[-1]+innovation*epsilon[:,offset])
    import torch
    return torch.stack(values,1)


def whiten(sequence,noise_std,rho):
    import torch
    first=sequence[...,:1,:]/noise_std
    rest=(sequence[...,1:,:]-rho*sequence[...,:-1,:])/(noise_std*math.sqrt(1-rho*rho))
    return torch.cat((first,rest),-2)


def corrected_update(proposals,scores,valid,temperature,*,nominal=None,noise_std=None,rho):
    import torch
    if not bool(valid.any()):raise ValueError('No valid candidate')
    masked=torch.where(valid,scores,torch.full_like(scores,-float('inf')))
    logits=(masked-masked.max())/temperature
    if nominal is not None:
        if noise_std is None or noise_std<=0:raise ValueError('Importance correction requires noise scale')
        # The omitted quadratic nominal term is constant over candidates.
        # This equals log N(a;0,Sigma)-log N(a;nominal,Sigma), up to that
        # constant. Whitening uses the same AR(1) law as the proposals.
        ratio=-(whiten(nominal,noise_std,rho)[None]*whiten(proposals-nominal[None],noise_std,rho)).sum((1,2))
        logits=logits+ratio
    weights=torch.softmax(logits,0)
    return (weights[:,None,None]*proposals).sum(0),weights


def install(planner,rho=.8):
    import torch
    if not 0<=rho<1:raise ValueError('Full-rank AR1 covariance required')
    module=next(sys.modules[base.__module__] for base in planner.__class__.__mro__
        if base.__module__ in sys.modules and hasattr(sys.modules[base.__module__],'trajectory_scores')
        and hasattr(sys.modules[base.__module__],'mppi_update'))
    original_update=module.mppi_update
    if getattr(planner,'_correlated_mppi_installed',False):raise RuntimeError('Use a fresh planner')
    source_sha=hashlib.sha256(open(__file__,'rb').read()).hexdigest()
    configuration=dict(temporal_correlation=float(rho),marginal_noise_std_source='unchanged MPPI budget',
        covariance='sigma^2*rho^abs(t-s), independent control dimensions',
        full_rank=True,importance_correction='matching stationary AR1 Gaussian reference likelihood ratio',
        action_bounds='same projected-Gaussian approximation as the baseline',
        task_directions_or_action_scripts=False,NN_or_physical_modules_removed=False,
        source_sha256=source_sha,development_only=True)

    def update(proposals,scores,valid,temperature,**kwargs):
        if rho==0:return original_update(proposals,scores,valid,temperature,**kwargs)
        return corrected_update(proposals,scores,valid,temperature,rho=rho,**kwargs)
    module.mppi_update=update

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
            importance_correction=configuration['importance_correction'],
            bounded_sampling='projected Gaussian perturbations',
            qualification_scope=self.qualification['scope'],proposal_distribution=configuration)
        for iteration in range(b.iterations):
            epsilon=torch.randn(b.candidates,b.horizon,5,device=like.device,dtype=like.dtype,generator=generator)
            noise=ar1_noise(epsilon,b.noise_std,rho)
            actions=(mean[None]+noise).clamp(-1,1);actions[0]=mean
            prediction=self.model.imagine(belief.repeat_interleave(b.candidates),actions,mode=self.mode)
            scores,valid=module.trajectory_scores(prediction,b)
            step=dict(iteration=iteration,proposals=actions.cpu().tolist(),scores=scores.cpu().tolist(),
                feasible=valid.cpu().tolist(),feasible_count=int(valid.sum()))
            if not bool(valid.any()):
                record['iterations'].append(step);record.update(outcome='no_feasible_candidates',executed_actions=0)
                self._record(record);raise module.PlanningFailure(record['outcome'],record)
            mean,weights=module.mppi_update(actions,scores,valid,b.temperature,nominal=mean,noise_std=b.noise_std)
            step['weights']=weights.cpu().tolist();step['updated_nominal_sequence']=mean.cpu().tolist()
            record['iterations'].append(step)
        returned=self.model.imagine(belief,mean[None],mode=self.mode)
        score,valid=module.trajectory_scores(returned,b)
        record.update(returned_sequence=mean.cpu().tolist(),returned_score=float(score[0]),
            returned_feasible=bool(valid[0]),returned_mean_re_evaluated=True,
            horizon=b.horizon,candidates=b.candidates,iterations_count=b.iterations)
        if not bool(valid[0]):
            record.update(outcome='weighted_mean_infeasible',executed_actions=0)
            self._record(record);raise module.PlanningFailure(record['outcome'],record)
        self._warm_sequence=mean.detach().clone()
        record.update(outcome='plan_ready',first_action=mean[0].cpu().tolist())
        self._record(record)
        return mean[0].clone(),record

    planner.plan=MethodType(plan,planner)
    planner._correlated_mppi_installed=True
    return configuration
