"""Check covariance and importance weights against Gaussian density values."""
from pathlib import Path
import hashlib
import json
import torch
from correlated_mppi_candidate import ar1_noise,corrected_update,whiten

torch.set_num_threads(2)
torch.manual_seed(20261102)
sigma=.35;rho=.8;horizon=10
epsilon=torch.randn(100000,horizon,5,dtype=torch.float64)
original=epsilon*sigma
assert torch.equal(ar1_noise(epsilon,sigma,0),original)
draws=ar1_noise(epsilon,sigma,rho)
empirical=draws[:,:,0].T@draws[:,:,0]/len(draws)
index=torch.arange(horizon,dtype=torch.float64)
covariance=sigma*sigma*rho**(index[:,None]-index[None]).abs()
covariance_error=float((empirical-covariance).abs().max())
assert covariance_error<.002
assert bool((torch.linalg.eigvalsh(covariance)>0).all())
nominal=torch.randn(horizon,5,dtype=torch.float64)*.1
proposals=ar1_noise(torch.randn(19,horizon,5,dtype=torch.float64),sigma,rho)+nominal
scores=torch.randn(19,dtype=torch.float64);valid=torch.ones(19,dtype=torch.bool);valid[[3,7]]=False
mean,weights=corrected_update(proposals,scores,valid,.7,nominal=nominal,noise_std=sigma,rho=rho)
zero=torch.distributions.MultivariateNormal(torch.zeros(horizon,dtype=torch.float64),covariance_matrix=covariance)
shifted=torch.distributions.MultivariateNormal(nominal.T,covariance_matrix=covariance)
zero_log=zero.log_prob(proposals.transpose(1,2)).sum(-1)
shift_log=shifted.log_prob(proposals.transpose(1,2)).sum(-1)
explicit_logits=torch.where(valid,scores/.7+zero_log-shift_log,torch.full_like(scores,-float('inf')))
explicit_weights=explicit_logits.softmax(0)
weight_error=float((weights-explicit_weights).abs().max())
assert weight_error<1e-12
assert weights[[3,7]].sum()==0 and torch.isfinite(mean).all()
# With one prediction step, correlation cannot alter the marginal law.
single=epsilon[:,:1]
assert torch.equal(ar1_noise(single,sigma,rho),single*sigma)
result=dict(phase='passed_full_rank_AR1_covariance_and_explicit_density_checks',
    empirical_covariance_maximum_error=covariance_error,
    importance_weight_maximum_error_against_explicit_MVN=weight_error,
    rho_zero_sampling_bitwise_equal_to_baseline=True,
    one_step_sampling_bitwise_equal_to_baseline=True,invalid_candidates_weight_zero=True,
    source_sha256=hashlib.sha256(Path(__file__).with_name('correlated_mppi_candidate.py').read_bytes()).hexdigest(),
    no_actions_executed=True,formal_admitted=False)
Path(__file__).with_name('PROBABILITY_TESTS.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
