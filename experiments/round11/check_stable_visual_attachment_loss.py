"""CPU regression for the observed any-finger positive-gradient dead zone."""
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

T = Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference')
sys.path[:0] = [str(T/'source'), '/opt/qawm-contact/source-v4-kernel5',
    '/opt/qawm-contact/round11/integrated-release-v7-margin2']
import joint_losses
from stable_visual_attachment_loss import visual_attachment_bag_loss, install

torch.set_num_threads(1)
original = joint_losses.visual_attachment_bag_loss
target = torch.full((1, 1, 1), .9)
mask = torch.ones(1, 1, 1)
rows = []
for value in [-1000., -80., -40., -20., -3., 0., 3., 80., 1000.]:
    left = torch.full((1, 3, 3), value, requires_grad=True)
    right = left.detach().clone().requires_grad_()
    a = original(left, target, mask)
    b = visual_attachment_bag_loss(right, target, mask)
    ga = torch.autograd.grad(a, left)[0]
    gb = torch.autograd.grad(b, right)[0]
    assert bool(torch.isfinite(b) and torch.isfinite(gb).all())
    if value <= -20:
        assert float(ga[:, :2, 0].abs().max()) == 0., 'Reproduce the real old cancellation/clamp problem'
        assert float(gb[:, :2, 0].abs().min()) > .4, 'Positive RGB evidence must recover either finger logit'
    if -3 <= value <= 3:
        assert torch.allclose(a, b, rtol=2e-5, atol=1e-6)
        assert torch.allclose(ga, gb, rtol=2e-5, atol=1e-6)
    rows.append(dict(logit=value, old_loss=float(a), stable_loss=float(b),
        old_contact_logit_gradients=ga[0, :2, 0].tolist(),
        stable_contact_logit_gradients=gb[0, :2, 0].tolist()))
# Check against the direct probability definition in FP64 away from rounding
# singularities and verify that swapping unknown finger identity changes no cue.
g = torch.Generator().manual_seed(397)
logits = (torch.randn(64, 3, 3, generator=g, dtype=torch.float64)*2).requires_grad_()
y = torch.rand(64, 1, 1, generator=g, dtype=torch.float64)
m = torch.ones_like(y)
p = 1-torch.sigmoid(-logits[:, :2, 0]).prod(-1)
expected = F.binary_cross_entropy(p, y[:, 0, 0])
observed = visual_attachment_bag_loss(logits, y, m)
assert torch.allclose(expected, observed, rtol=1e-12, atol=1e-12)
swap = logits[:, [1, 0, 2]]
assert torch.allclose(observed, visual_attachment_bag_loss(swap, y, m), rtol=1e-12, atol=1e-12)
z = visual_attachment_bag_loss(logits, y, torch.zeros_like(m))
gz = torch.autograd.grad(z, logits)[0]
assert float(z) == 0. and bool((gz == 0).all())
receipt = install()
import joint_objective
assert joint_objective.visual_attachment_bag_loss is visual_attachment_bag_loss
report = dict(phase='CPU_numerical_regression_passed', epoch=time.time(), formal=False,
    old_positive_gradient_dead_zone_reproduced=True, stable_finite_nonzero_positive_gradients=True,
    FP64_direct_likelihood_error=float((expected-observed).abs()),
    unknown_mask_produces_no_gradient=True, unknown_finger_swap_symmetric=True,
    actual_imported_caller_alias_fixed=True, rows=rows, installer=receipt,
    GPU_jobs_started=0, optimizer_updates=0, active_frozen_training_modified=False,
    next='Admit into a versioned matched M0/A2 phase with explicit provenance; current immutable runs stay unchanged')
Path(__file__).with_name('STABLE_ATTACHMENT_CHECKS.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('rows','installer')}), flush=True)
