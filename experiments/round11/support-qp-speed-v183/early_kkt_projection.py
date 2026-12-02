"""Inference-only candidate: stop enumeration after feasible KKT certificates.

The fixed positive metric gives a strictly convex QP. A feasible candidate with
nonnegative multipliers certifies the unique optimum. Numerical acceptance is
unchanged from the reference; empirical agreement must be checked separately.
Training and any gradient-enabled calls retain the complete reference solver.
"""
import inspect
import torch


def accelerated(reference):
    source = inspect.getsource(reference)
    # The original source is used rather than an independently coded solver.
    anchor = '    for size in range(1,min(constraints,dimension)+1):\n'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor +
        '        if bool(torch.isfinite(torch.cat(costs,1)).any(1).all()):break\n')
    namespace = dict(reference.__globals__)
    exec(compile(source, '<inference-KKT-early-exit-v183>', 'exec'), namespace)
    fast = namespace[reference.__name__]

    def project(*args, **kwargs):
        if torch.is_grad_enabled():
            return reference(*args, **kwargs)
        return fast(*args, **kwargs)

    return project
