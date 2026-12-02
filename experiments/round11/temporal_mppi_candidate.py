"""Development MPPI proposal with stationary AR(1) temporal covariance.

Only the Gaussian proposal and its matching likelihood ratio change. The
learned reward, complete world model, feasibility masks and returned-mean
rollout remain mandatory. No scene direction, state target or simulator input
is used to generate perturbations. Frozen running packages are not patched.
"""
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys
import types

import torch


def whiten_temporal(values, rho):
    if not -1 < rho < 1:
        raise ValueError('Temporal correlation must be strictly inside (-1,1)')
    if values.shape[-2] == 1:
        return values
    tail = (values[..., 1:, :] - rho*values[..., :-1, :])/math.sqrt(1-rho*rho)
    return torch.cat((values[..., :1, :], tail), -2)


def sample_temporal_noise(shape, like, generator, sigma, rho):
    if not -1 < rho < 1 or sigma <= 0:
        raise ValueError('Invalid Gaussian proposal parameters')
    independent = torch.randn(*shape, device=like.device, dtype=like.dtype, generator=generator)
    rows = [independent[:, 0]*sigma]
    innovation = sigma*math.sqrt(1-rho*rho)
    for t in range(1, shape[1]):
        rows.append(rho*rows[-1] + innovation*independent[:, t])
    return torch.stack(rows, 1)


def update(proposals, scores, valid, temperature, *, nominal, sigma, rho, normalize_scores):
    if not bool(valid.any()):
        raise ValueError('No feasible candidate')
    supported = scores[valid]
    scale = supported.std(unbiased=False) if len(supported) > 1 else scores.new_tensor(0.)
    use_scale = normalize_scores and bool(torch.isfinite(scale) and scale > 1e-6)
    actual_temperature = float(temperature)*float(scale) if use_scale else float(temperature)
    masked = torch.where(valid, scores, torch.full_like(scores, -float('inf')))
    logits = (masked-masked.max())/actual_temperature
    # R_H[i,j]=rho**|i-j|. Whitening implements R_H^{-1} without a
    # per-planning dense inverse. The nominal-only constant cancels in softmax.
    whitened_nominal = whiten_temporal(nominal, rho)
    whitened_delta = whiten_temporal(proposals-nominal[None], rho)
    log_ratio = -(whitened_nominal[None]*whitened_delta).sum((1, 2))/(sigma*sigma)
    weights = torch.softmax(logits+log_ratio, 0)
    mean = (weights[:, None, None]*proposals).sum(0)
    return mean, weights, dict(score_standard_deviation=float(scale),
        actual_temperature=actual_temperature, normalization_applied=use_scale,
        effective_candidates=float(1/weights.square().sum()))


@torch.no_grad()
def plan(self, belief, *, budget=None, generator=None):
    self._check_ready(belief)
    b = (budget or self.budget).validate()
    if b.profile != 'FP32' and self.profile_setter is None:
        raise RuntimeError('Precision profile needs its explicit shared-weight setter')
    if self.profile_setter is not None:
        self.profile_setter(self.model, b.profile)
    if generator is None:
        raise RuntimeError('An explicit reproducible MPPI generator is required')
    rho = self._temporal_proposal_recipe['rho']
    like = belief.hidden
    if self._warm_sequence is None:
        mean = like.new_zeros(b.horizon, 5)
    else:
        shifted = torch.cat((self._warm_sequence[1:], torch.zeros_like(self._warm_sequence[:1])), 0)
        mean = torch.cat((shifted[:b.horizon], like.new_zeros(max(0, b.horizon-len(shifted)), 5)), 0).to(like)
    base = self._temporal_proposal_base_module
    record = dict(optimizer='MPPI', budget=asdict(b), mode=self.mode, iterations=[],
        analytic_task_controller=False, best_sample_substitution=False,
        bounded_sampling='projected temporally correlated Gaussian; same bounded-density approximation as reference',
        importance_correction='AR(1) Gaussian reference likelihood ratio using inverse-covariance whitening',
        qualification_scope=self.qualification['scope'], proposal_recipe=self._temporal_proposal_recipe.copy())
    for iteration in range(b.iterations):
        noise = sample_temporal_noise((b.candidates, b.horizon, 5), like, generator, b.noise_std, rho)
        actions = (mean[None]+noise).clamp(-1, 1)
        actions[0] = mean
        prediction = self.model.imagine(belief.repeat_interleave(b.candidates), actions, mode=self.mode)
        scores, valid = base.trajectory_scores(prediction, b)
        step = dict(iteration=iteration, proposals=actions.cpu().tolist(), scores=scores.cpu().tolist(),
                    feasible=valid.cpu().tolist(), feasible_count=int(valid.sum()))
        if not bool(valid.any()):
            record['iterations'].append(step)
            record.update(outcome='no_feasible_candidates', executed_actions=0)
            self._record(record)
            raise base.PlanningFailure(record['outcome'], record)
        mean, weights, details = update(actions, scores, valid, b.temperature, nominal=mean,
            sigma=b.noise_std, rho=rho, normalize_scores=self._temporal_proposal_recipe['normalize_predicted_returns'])
        step.update(weights=weights.cpu().tolist(), updated_nominal_sequence=mean.cpu().tolist(), **details)
        record['iterations'].append(step)
    # Always re-run the actual weighted mean through the complete world model.
    returned = self.model.imagine(belief, mean[None], mode=self.mode)
    score, valid = base.trajectory_scores(returned, b)
    record.update(returned_sequence=mean.cpu().tolist(), returned_score=float(score[0]),
        returned_feasible=bool(valid[0]), returned_mean_re_evaluated=True,
        horizon=b.horizon, candidates=b.candidates, iterations_count=b.iterations)
    if not bool(valid[0]):
        record.update(outcome='weighted_mean_infeasible', executed_actions=0)
        self._record(record)
        raise base.PlanningFailure(record['outcome'], record)
    self._warm_sequence = mean.detach().clone()
    record.update(outcome='plan_ready', first_action=mean[0].cpu().tolist())
    self._record(record)
    return mean[0].clone(), record


def install(planner, *, rho=.8, normalize_predicted_returns=True):
    if not -1 < rho < 1:
        raise ValueError('Invalid temporal correlation')
    base = next((sys.modules.get(cls.__module__) for cls in type(planner).__mro__
        if sys.modules.get(cls.__module__) is not None and
        hasattr(sys.modules[cls.__module__], 'trajectory_scores') and
        hasattr(sys.modules[cls.__module__], 'PlanningFailure')), None)
    if base is None:
        raise RuntimeError('An existing audited MPPI implementation is required')
    if hasattr(planner, '_temporal_proposal_recipe'):
        raise RuntimeError('Do not install a development proposal twice')
    planner._temporal_proposal_base_module = base
    planner._temporal_proposal_recipe = dict(schema='qawm-AR1-proposal-development-v1', rho=float(rho),
        normalize_predicted_returns=bool(normalize_predicted_returns),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        covariance='sigma^2 * rho^abs(i-j) independently per action coordinate',
        full_architecture_unchanged=True, formal_admission=False,
        affects_candidate_sampling_and_importance_correction_only=True)
    planner.plan = types.MethodType(plan, planner)
    return planner._temporal_proposal_recipe
