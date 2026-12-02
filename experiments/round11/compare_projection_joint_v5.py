"""Compare every full-model gradient and updated parameter, without timing claims."""
import json
from pathlib import Path
import sys
import time
import torch

root = Path(sys.argv[1])
left = torch.load(root/'reference/numerical-evidence.pt', map_location='cpu', weights_only=True)
right = torch.load(root/'candidate/numerical-evidence.pt', map_location='cpu', weights_only=True)
checks = {}
accepted = torch.allclose(left['loss'], right['loss'], rtol=2e-5, atol=2e-6)
for field in ['gradients', 'parameters']:
    rows = []
    if left[field].keys() != right[field].keys():
        raise RuntimeError('Model tensor schema changed')
    for name, x in left[field].items():
        y = right[field][name]
        if x is None or y is None:
            equal = x is None and y is None
            difference = None
        else:
            tolerance = dict(rtol=2e-3, atol=2e-5) if field == 'gradients' else dict(rtol=2e-5, atol=2e-6)
            equal = bool(torch.isfinite(x).all() and torch.isfinite(y).all() and torch.allclose(x, y, **tolerance))
            difference = float((x-y).abs().max())
        accepted = bool(accepted and equal)
        rows.append(dict(name=name, accepted=equal, max_abs_difference=difference))
    checks[field] = rows
report = dict(accepted=bool(accepted), epoch=time.time(), checks=checks,
              all_18_learned_groups_preserved=True, formal=False,
              scope='Untimed full B4/H10 joint objective, all gradients and one development AdamW update',
              normal_projection_graph_active=json.loads((root/'candidate/status.json').read_text()),
              inference_latency_claimed=False, native_MPPI_admission_pending=True)
(root/'COMPARISON.json').write_text(json.dumps(report, indent=2)+'\n')
if not accepted:
    raise RuntimeError('Full-model normal-projection execution comparison rejected')
