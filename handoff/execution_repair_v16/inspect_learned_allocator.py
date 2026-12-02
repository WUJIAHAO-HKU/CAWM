"""Paper Eq. (allocator): learned trial utility, measured resource constraints."""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import time
import torch
from torch import nn

FEATURE_NAMES = (
    *('edge%d_%s' % (e, s) for e in range(3) for s in ('contact','slip','separation')),
    'event_entropy', 'geometry_valid_fraction', 'velocity_valid_fraction',
    'target_distance_scaled', 'recent_valid_fraction', 'recent_plan_seconds',
    'remaining_seconds', 'memory_budget_GiB')
PROFILES = ('FP32', 'FP16', 'W8A8')


def features(belief, *, remaining_seconds, memory_bytes, recent):
    logits = belief.event_logits
    if logits is None or logits.numel() != 9 or len(belief.hidden) != 1:
        raise ValueError('Allocator requires the single observed three-edge belief')
    p = logits.detach().reshape(9).sigmoid()
    q = p.clamp(1e-6, 1-1e-6)
    entropy = -(q*q.log()+(1-q)*(1-q).log()).mean()
    distance = (belief.physical.object_position_m-belief.goal_position_m).norm() / 150e-6
    extra = torch.stack((entropy, belief.geometry_valid.float().mean(),
                         belief.velocity_valid.float().mean(), distance,
                         p.new_tensor(recent.get('valid_fraction', 0.)),
                         p.new_tensor(recent.get('plan_seconds', 0.)),
                         p.new_tensor(remaining_seconds), p.new_tensor(memory_bytes/2**30)))
    x = torch.cat((p, extra)).float()
    if not bool(torch.isfinite(x).all()):
        raise ValueError('Nonfinite allocator input')
    return x


def config_features(config, device='cpu'):
    return torch.tensor([float(config['profile']==p) for p in PROFILES] +
                        [config['horizon']/10., config['candidates']/16.], device=device)


class UtilityRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(len(FEATURE_NAMES)))
        self.register_buffer('scale', torch.ones(len(FEATURE_NAMES)))
        self.net = nn.Sequential(nn.Linear(len(FEATURE_NAMES)+5, 32), nn.SiLU(),
                                 nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, c):
        return self.net(torch.cat(((x-self.mean)/self.scale, c), -1)).squeeze(-1)


class NoFeasibleConfiguration(RuntimeError):
    pass


class LearnedAllocator:
    def __init__(self, artifact, *, qat_sha256, device='cpu'):
        path = Path(artifact)
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload['label_source'] != 'matched_simulator_execution_return':
            raise ValueError('Utility must learn from executed trials, not stage rules or predicted returns')
        if payload['qat_sha256'] != qat_sha256:
            raise ValueError('Allocator belongs to a different frozen QAT model')
        if payload['feature_names'] != list(FEATURE_NAMES) or payload['optimizer_updates'] < 1:
            raise ValueError('Allocator untrained or incompatible')
        if set(payload['fit_groups']) & set(payload['validation_groups']):
            raise ValueError('Starting-condition leakage')
        self.model = UtilityRegressor().to(device)
        self.model.load_state_dict(payload['state_dict'], strict=True)
        self.model.eval().requires_grad_(False)
        self.catalogue = payload['catalogue']
        if not self.catalogue:
            raise ValueError('No measured configurations')
        for c in self.catalogue:
            if c['measurements'] < 1 or c['remaining_p95_seconds'] <= 0 or c['peak_resident_bytes'] <= 0:
                raise ValueError('Missing measured configuration costs')
        self.payload = payload
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()

    @torch.no_grad()
    def select(self, x, *, remaining_seconds, memory_bytes):
        choices = [c for c in self.catalogue
                   if c['remaining_p95_seconds']+c['reserve_seconds'] <= remaining_seconds
                   and c['peak_resident_bytes']+c.get('memory_reserve_bytes',0) <= memory_bytes]
        if not choices:
            raise NoFeasibleConfiguration('Measured catalogue exceeds remaining time or resident memory budget')
        device = self.model.mean.device
        scores = self.model(x.to(device).expand(len(choices), -1),
                            torch.stack([config_features(c, device) for c in choices]))
        if not bool(torch.isfinite(scores).all()):
            raise ValueError('Invalid learned utilities')
        selected = choices[int(scores.argmax())]
        return selected, {c['id']: float(s) for c, s in zip(choices, scores)}


def install(policy, executor, allocator, *, deadline_seconds, memory_bytes):
    """Wrap the actual observed-policy call so encoding consumes the same deadline."""
    if deadline_seconds <= 0 or memory_bytes <= 0:
        raise ValueError('Positive deployment resource budget required')
    original_plan, original_act = policy.planner.plan, policy.act
    recent = {}
    clock = {}

    def act(observation):
        clock['arrival'] = time.perf_counter()
        try:
            return original_act(observation)
        finally:
            clock.clear()

    def plan(belief, *, budget=None, generator=None):
        if 'arrival' not in clock:
            raise RuntimeError('Call policy.act: observation arrival is required for total deadline')
        start = time.perf_counter()
        remaining = deadline_seconds - (start-clock['arrival'])
        x = features(belief, remaining_seconds=remaining, memory_bytes=memory_bytes, recent=recent)
        # Account for feature construction and allocator execution before admission.
        chosen, utilities = allocator.select(x, remaining_seconds=remaining, memory_bytes=memory_bytes)
        remaining_now = deadline_seconds - (time.perf_counter()-clock['arrival'])
        if chosen['remaining_p95_seconds']+chosen['reserve_seconds'] > remaining_now:
            chosen, utilities = allocator.select(x, remaining_seconds=remaining_now, memory_bytes=memory_bytes)
        if chosen['remaining_p95_seconds']+chosen['reserve_seconds'] > deadline_seconds-(time.perf_counter()-clock['arrival']):
            raise NoFeasibleConfiguration('Allocation consumed remaining execution time')
        selected = replace(budget or policy.planner.budget, profile=chosen['profile'],
                           horizon=chosen['horizon'], candidates=chosen['candidates'],
                           iterations=chosen['iterations']).validate()
        try:
            with executor.profile(selected.profile):
                action, record = original_plan(belief, budget=selected, generator=generator)
        except Exception as error:
            if isinstance(getattr(error, 'record', None), dict):
                error.record['budget_allocation'] = dict(kind='learned_utility', selected=chosen)
            raise
        elapsed = time.perf_counter()-clock['arrival']
        record['budget_allocation'] = dict(kind='learned_utility', selected_budget=asdict(selected),
            utility_scores=utilities, allocator_sha256=allocator.sha256,
            qat_sha256=policy.qat_export_receipt['checkpoint_sha256'],
            elapsed_from_observation_seconds=elapsed, deadline_seconds=deadline_seconds,
            deadline_missed=elapsed>deadline_seconds, formal_results_eligible=False)
        iterations=record.get('iterations',[])
        denominators=[len(r.get('feasible',[])) for r in iterations]
        recent.update(plan_seconds=time.perf_counter()-start,
                      valid_fraction=(sum(r.get('feasible_count',0) for r in iterations)/sum(denominators)
                                      if sum(denominators) else 0.))
        return action, record

    policy.act, policy.planner.plan = act, plan
    return dict(kind='learned_utility', allocator_sha256=allocator.sha256,
                catalogue=allocator.catalogue, deadline_seconds=deadline_seconds, memory_bytes=memory_bytes)
