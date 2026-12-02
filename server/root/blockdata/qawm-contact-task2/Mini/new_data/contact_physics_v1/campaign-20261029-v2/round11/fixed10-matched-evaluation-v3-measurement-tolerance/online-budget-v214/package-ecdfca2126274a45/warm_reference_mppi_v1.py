"""MPPI with a Gaussian reference centered near its warm-start sequence.

The proposal is N(mu,Sigma), and the reference is N((1-alpha)*mu,Sigma).
Its log density ratio is -alpha*mu.T*Sigma^-1*(a-mu), up to a candidate
independent constant. All scores, proposals and feasibility checks are retained.
"""
from pathlib import Path
import hashlib
import sys


def install(planner, alpha=.05):
    if not 0 < alpha <= 1:
        raise ValueError('Reference displacement fraction must be in (0,1]')
    if getattr(planner, '_warm_gaussian_reference', False):
        raise RuntimeError('Use a fresh planner')
    module = next(sys.modules[base.__module__] for base in type(planner).__mro__
                  if base.__module__ in sys.modules and
                  hasattr(sys.modules[base.__module__], 'mppi_update'))
    original = module.mppi_update
    receipt = dict(schema='qawm-warm-Gaussian-reference-v1', alpha=float(alpha),
                   reference_mean='(1-alpha)*shifted_previous_MPC_sequence',
                   covariance='same full-rank AR1 covariance as the proposals',
                   model_or_task_directions_changed=False,
                   selected_using_development_only=True,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), calls=0)

    def update(proposals, scores, valid, temperature, **kwargs):
        kwargs = dict(kwargs)
        nominal = kwargs.get('nominal')
        if nominal is not None:
            # The existing ratio uses this nominal in its two factors. Its
            # extra alpha*(1-alpha)*mu.T*Sigma^-1*mu is candidate independent
            # and cancels exactly in the softmax normalization.
            kwargs['nominal'] = alpha * nominal
        value = original(proposals, scores, valid, temperature, **kwargs)
        receipt['calls'] += 1
        return value

    module.mppi_update = update
    planner._warm_gaussian_reference = True
    return receipt
