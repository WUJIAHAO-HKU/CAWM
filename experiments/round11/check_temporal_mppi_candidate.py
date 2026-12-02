"""CPU numerical proposal checks; no native task/latency/learning claims."""
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from temporal_mppi_candidate import update, whiten_temporal, sample_temporal_noise, install

root = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('checked_formal_mppi', '/opt/qawm-contact/formal-main-campaign-v1/formal_mppi.py')
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)
torch.set_num_threads(1)
g = torch.Generator().manual_seed(7421)
dtype = torch.float64
nominal = torch.randn(5, 5, generator=g, dtype=dtype)*.1
proposals = nominal[None]+torch.randn(16, 5, 5, generator=g, dtype=dtype)*.35
scores = torch.randn(16, generator=g, dtype=dtype)
valid = torch.ones(16, dtype=torch.bool)
valid[2] = False
m0, w0 = base.mppi_update(proposals, scores, valid, 1., nominal=nominal, noise_std=.35)
m1, w1, _ = update(proposals, scores, valid, 1., nominal=nominal, sigma=.35, rho=0., normalize_scores=False)
assert torch.equal(m0, m1) and torch.equal(w0, w1), 'rho0 must recover the original independent update'
rho = .8
index = torch.arange(5)
cov = rho**(index[:, None]-index[None, :]).abs().to(dtype)
precision = torch.linalg.inv(cov)
delta = proposals-nominal[None]
dense_ratio = -torch.einsum('hd,hj,bjd->b', nominal, precision, delta)/(.35**2)
whitened_ratio = -(whiten_temporal(nominal, rho)[None]*whiten_temporal(delta, rho)).sum((1, 2))/(.35**2)
assert torch.allclose(dense_ratio, whitened_ratio, rtol=1e-12, atol=1e-12)
noise = sample_temporal_noise((50000, 5, 1), nominal, g, 1., rho)[:, :, 0]
observed = noise.T@noise/len(noise)
assert float((observed-cov).abs().max()) < .03, 'Marginal variance and temporal covariance must match'


class ToyBelief:
    hidden = torch.zeros(1, 128)
    def repeat_interleave(self, n):
        return self


class ToyModel:
    def __init__(self, reject_mean=False):
        self.calls = []
        self.reject_mean = reject_mean
    def imagine(self, belief, actions, mode):
        self.calls.append(tuple(actions.shape))
        B, H, D = actions.shape
        return SimpleNamespace(reward=-actions.square().sum(-1),
            step_validity=torch.full((B, H), not (self.reject_mean and B == 1), dtype=torch.bool),
            object_position_m=torch.zeros(B, H, 3), object_velocity_m_s=torch.zeros(B, H, 3),
            object_quaternion_wxyz=torch.ones(B, H, 4))


budget = base.MPPIBudget(horizon=5, candidates=16, iterations=1)
world = ToyModel()
planner = base.FormalMPPI(world, budget=budget, qualification=dict(scope='development_numeric_check'))
planner._check_ready = lambda belief: None  # Numerical toy only; production method is never changed by install.
install(planner)
action, row = planner.plan(ToyBelief(), generator=torch.Generator().manual_seed(61))
assert world.calls == [(16, 5, 5), (1, 5, 5)]
assert row['returned_mean_re_evaluated'] and row['best_sample_substitution'] is False
assert torch.equal(action, torch.tensor(row['returned_sequence'])[0])
world = ToyModel(reject_mean=True)
planner = base.FormalMPPI(world, budget=budget, qualification=dict(scope='development_numeric_check'))
planner._check_ready = lambda belief: None
install(planner)
try:
    planner.plan(ToyBelief(), generator=torch.Generator().manual_seed(61))
except base.PlanningFailure as error:
    assert error.record['outcome'] == 'weighted_mean_infeasible'
else:
    raise AssertionError('An invalid weighted mean must not yield any action')
report = dict(phase='numeric_checks_passed', epoch=time.time(), formal=False,
    rho0_original_update_bitwise_equal=True, inverse_covariance_ratio_dense_error=float((dense_ratio-whitened_ratio).abs().max()),
    sampled_covariance_max_error=float((observed-cov).abs().max()),
    proposed_and_returned_mean_both_predicted=True, invalid_weighted_mean_rejected=True,
    native_task_qualification=False, actual_optimizer_updates=0, GPU_jobs_started=0,
    next='Independent development comparison at the same H/K/I after data collection; do not alter running/frozen planners')
(root/'NUMERICAL_PROPOSAL_CHECKS.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
