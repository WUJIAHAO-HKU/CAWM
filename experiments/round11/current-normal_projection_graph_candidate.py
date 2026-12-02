"""Development executor for the unchanged complete normal KKT projection.

All active bases, maximal-rank tie selection, floating bounds and physical
constraints remain in the original tensor function. CUDA graphs only reduce
dispatch overhead. Training backward replays saved inputs for each invocation.
This candidate requires actual first-signature equality/VJP admission and is
not installed in the running M0/A2/QAT/native packages.
"""
import json
import inspect
import sys
import time
import types

import torch


def _code_signature(code):
    return (code.co_code, code.co_names, code.co_varnames,
        tuple(_code_signature(v) if isinstance(v, types.CodeType) else v
              for v in code.co_consts))


def _prepared_projection(reference, velocity, with_history):
    """Create the same fixed metric before capture, retaining tensor arithmetic."""
    import normal_feasibility
    source = inspect.getsource(normal_feasibility.normal_project)
    if with_history:
        source = source.replace('side,dt):', 'side,dt,upstream_bound=None):', 1)
        source = source.replace('        return residual,bound',
            '        if upstream_bound is not None:bound=bound+upstream_bound[:,None]\n        return residual,bound', 1)
    namespace = dict(normal_feasibility.normal_project.__globals__)
    # CPython compiles torch.foo as a module attribute when this compilation
    # unit imports torch; compiling a standalone function instead emits a
    # different LOAD_METHOD sequence. Reproduce the raw module's import
    # context, while retaining the history helper's standalone compilation.
    # The strict code-signature check and actual forward/VJP checks remain.
    prefix = '' if with_history else 'import torch\n'
    exec(compile(prefix+source, '<unchanged-normal-projection-schema>', 'exec'), namespace)
    if _code_signature(namespace['normal_project'].__code__) != _code_signature(reference.__code__):
        raise RuntimeError('Prepared projection does not match the installed original function')
    token = 'inv_metric=y.new_tensor([1.,1.,1.,6.,6.,6.])'
    if source.count(token) != 1:
        raise RuntimeError('Unexpected fixed inverse-metric construction')
    namespace['_frozen_inverse_metric'] = velocity.new_tensor([1., 1., 1., 6., 6., 6.])
    source = source.replace(token, 'inv_metric=_frozen_inverse_metric', 1)
    signature = 'upstream_bound=None):' if with_history else 'side,dt):'
    replacement = 'upstream_bound=None,_eigen_values=None):' if with_history else 'side,dt,_eigen_values=None):'
    assert source.count(signature) == 1
    source = source.replace(signature, replacement, 1)
    source = source.replace('    for k in range(1,min(D,N)+1):',
        '    solve_infos=[]\n    for k in range(1,min(D,N)+1):', 1)
    assert source.count('eigen=torch.linalg.eigvalsh(W.detach())') == 1
    source = source.replace('eigen=torch.linalg.eigvalsh(W.detach())', 'eigen=_eigen_values[k-1]', 1)
    solve = "        lam=torch.linalg.solve(safe_W,-g[:,index].unsqueeze(-1)).squeeze(-1)"
    assert source.count(solve) == 1
    source = source.replace(solve,
        "        solved,info=torch.linalg.solve_ex(safe_W,-g[:,index].unsqueeze(-1),check_errors=False)\n"
        "        solve_infos.append(info)\n        lam=solved.squeeze(-1)", 1)
    tail = 'return result[:,:3],result[:,3:]/side,added,ok,audit'
    assert source.count(tail) == 1
    source = source.replace(tail, tail+',torch.cat(solve_infos,1)', 1)
    exec(compile(prefix+source, '<same-normal-projection-with-precreated-metric>', 'exec'), namespace)
    return namespace['normal_project']


class GraphNormalProjection:
    def __init__(self, reference, *, with_history=True, event=None, enabled=None):
        self.reference = reference
        self.with_history = with_history
        self.event = event
        self.enabled = enabled
        self.entries = {}
        self.receipts = {}
        self.calls = 0
        self.metrics = {}
        self.encountered_calls = 0
        self.enabled_calls = 0

    def __call__(self, velocity, omega, *, gap, normal, lever, boundary,
                 side, dt, upstream_bound=None):
        self.encountered_calls += 1
        enabled = self.enabled is None or self.enabled()
        self.enabled_calls += int(enabled)
        if not velocity.is_cuda or not enabled:
            kwargs = dict(gap=gap, normal=normal, lever=lever, boundary=boundary,
                          side=side, dt=dt)
            if self.with_history:
                kwargs['upstream_bound'] = upstream_bound
            return self.reference(velocity, omega, **kwargs)
        from raw_graph_ad import CanonicalGraphAD
        from cuda_graph_kernel import CapturedContactKernel
        from normal_feasibility import _indices

        # eigvalsh performs a host error check and cannot be captured. Compute
        # only its unchanged detached rank evidence outside the graph. The
        # differentiable matrix is recomputed inside the original tensor body.
        metric_key = (velocity.dtype, velocity.device)
        if metric_key not in self.metrics:
            self.metrics[metric_key] = velocity.new_tensor([1., 1., 1., 6., 6., 6.])
        with torch.no_grad():
            n, r = normal.detach(), lever.detach()
            A = torch.cat((n, torch.cross(r/side, n, dim=-1)), -1)
            eigen_values = []
            for k in range(1, min(6, gap.shape[1])+1):
                rows = A[:, _indices(gap.shape[1], k, velocity.device)]
                W = torch.einsum('bcid,d,bcjd->bcij', rows, self.metrics[metric_key], rows)
                eigen_values.append(torch.linalg.eigvalsh(W))

        if self.with_history:
            history = torch.zeros_like(gap) if upstream_bound is None else upstream_bound
            inputs = (velocity, omega, gap, normal, lever, boundary, history, *eigen_values, dt)
        else:
            inputs = (velocity, omega, gap, normal, lever, boundary, *eigen_values, dt)
        key = (side, torch.is_grad_enabled(), CapturedContactKernel.signature(inputs))
        if key not in self.entries:
            prepared = _prepared_projection(self.reference, velocity, self.with_history)
            def evaluate(function, args):
                v, w, g, n, r, b = args[:6]
                kw = dict(gap=g, normal=n, lever=r, boundary=b, side=side, dt=args[-1])
                if self.with_history:
                    kw['upstream_bound'] = args[6]
                if function is prepared:
                    kw['_eigen_values'] = args[7 if self.with_history else 6:-1]
                return function(v, w, **kw)
            def original(*args):
                return evaluate(self.reference, args)

            # Only scalar/string metadata is retained; no reference autograd
            # workspace or graph from an earlier control is kept as metadata.
            with torch.no_grad():
                schema = original(*inputs)
            tensor_keys = [k for k, value in schema[4].items() if torch.is_tensor(value)]
            metadata = {k: value for k, value in schema[4].items() if not torch.is_tensor(value)}
            del schema

            def packed(*args):
                values = evaluate(prepared, args)
                return (*values[:4], *(values[4][k] for k in tensor_keys), values[5])
            def packed_original(*args):
                values = original(*args)
                info_count = sum(len(_indices(gap.shape[1], k, velocity.device)) for k in range(1, min(6, gap.shape[1])+1))
                info = torch.zeros(len(velocity), info_count, device=velocity.device, dtype=torch.int32)
                return (*values[:4], *(values[4][k] for k in tensor_keys), info)

            grad_enabled = torch.is_grad_enabled()
            handle = CanonicalGraphAD(packed, dt) if grad_enabled else CapturedContactKernel(packed)
            receipt = dict(accepted=False, grad_enabled=grad_enabled, batch=len(velocity),
                           dt=dt, dtype=str(velocity.dtype), complete_active_basis_enumeration=True,
                           boundary_KKT_branch_unchanged=True, physical_constraints_removed=False)
            left = tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) else v for v in inputs)
            right = tuple(v.detach().clone().requires_grad_(True) if torch.is_tensor(v) else v for v in inputs)
            expected, actual = packed_original(*left), handle(*right)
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
        if not bool((values[-1] == 0).all()):
            raise RuntimeError('Original complete normal-projection linear solve failed')
        self.calls += 1
        audit = dict(metadata, **dict(zip(tensor_keys, values[4:-1])))
        return (*values[:4], audit)


class ProjectionGraphGroup:
    def __init__(self):
        self.handles = []
        self.receipts = {}
        self.routing = []

    @property
    def calls(self):
        return sum(h.calls for h in self.handles)

    @property
    def encountered_calls(self):
        return sum(h.encountered_calls for h in self.handles)

    @property
    def enabled_calls(self):
        return sum(h.enabled_calls for h in self.handles)


def install(model, *, event=None):
    """Install after history; an earlier reference-physics copy keeps raw math.

    Only the existing factory's pure projection callable changes. Its physical
    context, baseline-envelope propagation and fallback remain untouched.
    """
    import load_aware_step
    import normal_projection_history_candidate as history
    import normal_feasibility
    if not getattr(load_aware_step, '_history_projection_factory_installed', False):
        raise RuntimeError('Install the original history helper before this executor')
    model.physics._normal_projection_graph_enabled = True
    if hasattr(load_aware_step, '_normal_projection_graph_handle'):
        return load_aware_step._normal_projection_graph_handle
    original = load_aware_step.make_normal_projector
    cells = dict(zip(original.__code__.co_freevars, original.__closure__))
    if 'project_math' not in cells:
        raise RuntimeError('Unexpected unchanged history factory closure')

    def enabled():
        active = history._ACTIVE_PHYSICS.get()
        return active is not None and getattr(active, '_normal_projection_graph_enabled', False)

    group = ProjectionGraphGroup()
    def add(reference, with_history):
        def emit(record):
            record = dict(record, with_history=with_history)
            key = str((with_history, record['batch'], record['dt'], record['grad_enabled'], record['dtype']))
            group.receipts[key] = record
            if event:
                event(record)
        handle = GraphNormalProjection(reference, with_history=with_history,
            event=emit, enabled=enabled)
        group.handles.append(handle)
        return handle
    handle = add(cells['project_math'].cell_contents, True)
    raw_handle = add(normal_feasibility.normal_project, False)
    def cell(value):
        def capture():
            return value
        return capture.__closure__[0]
    fallback = cells['original_factory'].cell_contents
    fallback_namespace = dict(fallback.__globals__)
    if fallback_namespace.get('normal_project') is not normal_feasibility.normal_project:
        raise RuntimeError('Unexpected original complete projection factory')
    fallback_namespace['normal_project'] = raw_handle
    fallback_replacement = types.FunctionType(fallback.__code__, fallback_namespace,
        fallback.__name__, fallback.__defaults__, fallback.__closure__)
    fallback_replacement.__kwdefaults__ = fallback.__kwdefaults__
    closure = tuple(cell(handle) if name == 'project_math' else
                    cell(fallback_replacement) if name == 'original_factory' else cells[name]
                    for name in original.__code__.co_freevars)
    replacement = types.FunctionType(original.__code__, original.__globals__,
        original.__name__, original.__defaults__, closure)
    replacement.__kwdefaults__ = original.__kwdefaults__
    load_aware_step.make_normal_projector = replacement
    # The cone-certificate extension compiles a method with a copied globals
    # dictionary. Update its actual factory alias as well as the module alias.
    for cls in type(model.physics).__mro__:
        function = cls.__dict__.get('_velocity_solve')
        if hasattr(function, '__globals__') and function.__globals__.get('make_normal_projector') is original:
            function.__globals__['make_normal_projector'] = replacement
            group.routing.append(cls.__name__+'._velocity_solve.make_normal_projector')
    # Failed-contact completion imports the original projection by value.
    # Preserve the original module symbol used by seven-coordinate source
    # generation, and update only the callers' imported function aliases.
    for name in ['coupled_normal_completion', 'coupled_friction_completion_candidate',
                 'coupled_repair', 'pressure_selection', 'pressure_lower_bound']:
        module = sys.modules.get(name)
        if module is not None and getattr(module, 'normal_project', None) is normal_feasibility.normal_project:
            module.normal_project = raw_handle
            group.routing.append(name+'.normal_project')
    load_aware_step._normal_projection_graph_handle = group
    return group
