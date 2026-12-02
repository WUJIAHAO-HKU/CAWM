"""Training-derived five-row contact QPs plus declared synthetic stress cases."""
from pathlib import Path
import torch


def make_cases(root):
    saved = torch.load(Path(root).parent/'support-qp-speed-v183/actual-support-QPs.pt',
                       map_location='cpu', weights_only=True)
    cases = []
    generator = torch.Generator().manual_seed(190)
    for i, r in enumerate(saved):
        A, b, w = r['A'], r['b'], r['w']
        # The main SQP uses the most restrictive current support vertex and
        # the two finger and two actuator-limit rows. The fallback saves all.
        support = b[:, 2:-2].argmax(-1) + 2
        indices = torch.stack([torch.zeros_like(support), torch.ones_like(support),
                               support, torch.full_like(support, A.shape[1]-2),
                               torch.full_like(support, A.shape[1]-1)], -1)
        aa = A.gather(1, indices[..., None].expand(-1, -1, A.shape[-1]))
        bb = b.gather(1, indices)
        cases.append((f'training-derived-{i}', aa, bb, w, r['kwargs']))
        for scale in [1e-6, 1e-4]:
            rhs = bb + torch.randn(bb.shape, dtype=bb.dtype, generator=generator) * scale
            cases.append((f'perturbed-{i}-{scale}', aa, rhs, w, r['kwargs']))
    for batch in [1, 4, 16]:
        for i in range(8):
            aa = torch.randn(batch, 5, 7, dtype=torch.float32, generator=generator)
            bb = torch.randn(batch, 5, dtype=torch.float32, generator=generator) * .1
            ww = torch.tensor([1., 1., 1., 1.5, 1.5, 1.5, 1e-8])
            if i in [2, 3]:
                aa[:, 1] = aa[:, 0] if i == 2 else -aa[:, 0]
            if i == 4:
                aa[:, 1] = aa[:, 0] + 1e-6 * aa[:, 1]
            if i == 5:
                bb = -bb.abs()
            cases.append((f'synthetic-{batch}-{i}', aa, bb, ww, {}))
    return cases
