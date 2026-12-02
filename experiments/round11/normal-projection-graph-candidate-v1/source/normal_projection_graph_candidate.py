"""Development executor for the unchanged complete normal KKT projection.

All active bases, maximal-rank tie selection, floating bounds and physical
constraints remain in the original tensor function. CUDA graphs only reduce
dispatch overhead. Training backward replays saved inputs for each invocation.
This candidate requires actual first-signature equality/VJP admission and is
not installed in the running M0/A2/QAT/native packages.
"""
import json
import time

import torch


class GraphNormalProjection:
    def __init__(self, reference, *, with_history=True, event=None):
        self.reference = reference
        self.with_history = with_history
        self.event = event
        self.entries = {}
        self.receipts = {}
        self.calls = 0

    def __call__(self, velocity, omega, *, gap, normal, lever, boundary,
                 side, dt, upstream_bound=None):
        if not velocity.is_cuda:
            kwargs = dict(gap=gap, normal=normal, lever=lever, boundary=boundary,
                          side=side, dt=dt)
            if self.with_history:
                kwargs['upstream_bound'] = upstream_bound
            return self.reference(velocity, omega, **kwargs)
        from raw_graph_ad import CanonicalGraphAD
        from cuda_graph_kernel import CapturedContactKernel

        if self.with_history:
            history = torch.zeros_like(gap) if upstream_bound is None else upstream_bound
            inputs = (velocity, omega, gap, normal, lever, boundary, history, dt)
        else:
            inputs = (velocity, omega, gap, normal, lever, boundary, dt)
        key = (side, torch.is_grad_enabled(), CapturedContactKernel.signature(inputs))
        if key not in self.entries:
            def original(*args):
                v, w, g, n, r, b = args[:6]
                kw = dict(gap=g, normal=n, lever=r, boundary=b, side=side, dt=args[-1])
                if self.with_history:
                    kw['upstream_bound'] = args[6]
                return self.reference(v, w, **kw)

            # Only scalar/string metadata is retained; no reference autograd
            # workspace or graph from an earlier control is kept as metadata.
            with torch.no_grad():
                schema = original(*inputs)
            tensor_keys = [k for k, value in schema[4].items() if torch.is_tensor(value)]
            metadata = {k: value for k, value in schema[4].items() if not torch.is_tensor(value)}
            del schema

            def packed(*args):
                values = original(*args)
                return (*values[:4], *(values[4][k] for k in tensor_keys))

            grad_enabled = torch.is_grad_enabled()
            handle = CanonicalGraphAD(packed, dt) if grad_enabled else CapturedContactKernel(packed)
            receipt = dict(accepted=False, grad_enabled=grad_enabled, batch=len(velocity),
                           dt=dt, complete_active_basis_enumeration=True,
                           boundary_KKT_branch_unchanged=True, physical_constraints_removed=False)
            left = tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) else v for v in inputs)
            right = tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) else v for v in inputs)
            expected, actual = packed(*left), handle(*right)
            receipt['forward_bitwise_identical'] = all(torch.equal(x, y) for x, y in zip(expected, actual))
            receipt['VJP_equal'] = True
            if grad_enabled:
                def objective(values):
                    loss = values[0].sum()*0
                    for i, value in enumerate(values):
                        if value.is_floating_point() and value.requires_grad:
                            factor = side if i == 1 else 1.
                            weight = torch.linspace(.25, 1., value.numel(), device=value.device,
                                dtype=value.dtype).reshape_as(value)
                            loss = loss+(value*weight).sum()*factor
                    return loss
                ga = torch.autograd.grad(objective(expected), left[:-1], allow_unused=True)
                gb = torch.autograd.grad(objective(actual), right[:-1], allow_unused=True)
                errors = []
                for x, y, lx, rx in zip(ga, gb, left, right):
                    x = torch.zeros_like(lx) if x is None else x
                    y = torch.zeros_like(rx) if y is None else y
                    equal = bool(torch.isfinite(x).all() and torch.isfinite(y).all()
                        and torch.allclose(x, y, rtol=2e-3, atol=2e-5))
                    receipt['VJP_equal'] = receipt['VJP_equal'] and equal
                    errors.append(float((x-y).abs().max()))
                receipt['VJP_error_by_input'] = errors
            receipt['accepted'] = receipt['forward_bitwise_identical'] and receipt['VJP_equal']
            receipt['epoch'] = time.time()
            self.receipts[str(key)] = receipt
            if self.event:
                self.event(receipt)
            if not receipt['accepted']:
                raise RuntimeError('Complete normal projection graph rejected: '+json.dumps(receipt))
            self.entries[key] = (handle, tensor_keys, metadata)

        handle, tensor_keys, metadata = self.entries[key]
        values = handle(*inputs)
        self.calls += 1
        audit = dict(metadata, **dict(zip(tensor_keys, values[4:])))
        return (*values[:4], audit)


def install_before_history_factory(*, event=None):
    """Install before the existing history helper builds its one shared factory."""
    import load_aware_step
    import normal_projection_history_candidate as history
    if getattr(load_aware_step, '_history_projection_factory_installed', False):
        raise RuntimeError('Install the graph factory before the unchanged history factory')
    if getattr(history, '_normal_graph_candidate_installed', False):
        return history._normal_graph_candidate_handles
    original = history.history_projection
    handles = []

    def factory():
        handle = GraphNormalProjection(original(), with_history=True, event=event)
        handles.append(handle)
        return handle

    history.history_projection = factory
    history._normal_graph_candidate_installed = True
    history._normal_graph_candidate_handles = handles
    return handles
