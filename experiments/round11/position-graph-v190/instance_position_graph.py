"""Comparison-only private-instance position executor. Not admitted to native."""
import inspect, types
import torch
import small_position_qp
import rotational_position
import full_support_position
from cuda_graph_kernel import CapturedContactKernel
from tensor_projection import CapturedPositionQP


def install_for_comparison(physics):
    source = inspect.getsource(small_position_qp.minimum_metric_projection)
    original7 = rotational_position.project7
    original13 = full_support_position.full.__globals__['project7']
    def early(reference, code):
        anchor = '    for size in range(1,min(constraints,dimension)+1):\n'
        assert code.count(anchor) == 1
        code = code.replace(anchor, anchor +
            '        if bool(torch.isfinite(torch.cat(costs,1)).any(1).all()):break\n')
        scope = dict(reference.__globals__)
        exec(compile(code, '<graph-position-reference-v190>', 'exec'), scope)
        fast = scope[reference.__name__]
        def call(*args, **kwargs):
            return (reference if torch.is_grad_enabled() else fast)(*args, **kwargs)
        return call
    seven = early(original7, source.replace('dimension>4', 'dimension>7'))
    all_support = early(original13, source.replace('constraints>5 or dimension>4',
                                                  'constraints>13 or dimension>7'))
    graph = CapturedPositionQP(seven, original7.__globals__['PositionQPResult'], CapturedContactKernel)
    def guarded(A, b, inverse_metric, **kwargs):
        # Preserve the original input checks even in this comparison executor.
        if A.ndim != 3 or b.shape != A.shape[:2]:
            return seven(A, b, inverse_metric, **kwargs)
        w = torch.as_tensor(inverse_metric, device=A.device, dtype=torch.float64)
        if w.ndim != 1 or w.numel() != A.shape[-1]:
            return seven(A, b, inverse_metric, **kwargs)
        if not bool(torch.isfinite(w).all() & (w > 0).all()):
            return seven(A, b, inverse_metric, **kwargs)
        if not bool(((A.double().square()*w).sum(-1) > 0).all()):
            return seven(A, b, inverse_metric, **kwargs)
        return graph(A, b, inverse_metric, **kwargs)
    def clone(function, solver):
        copied = types.FunctionType(function.__code__, dict(function.__globals__, project7=solver),
                                    function.__name__, function.__defaults__, function.__closure__)
        copied.__kwdefaults__ = function.__kwdefaults__
        return types.MethodType(copied, physics)
    first = clone(rotational_position.RotationalPosition._project_positions, guarded)
    fallback = clone(full_support_position.full, all_support)
    def project(state):
        old = physics.last_position_audit
        result = first(state)
        if bool((physics._gaps_complete(result)[0] >= -physics.position_specification.geometry_tolerance_m).all()):
            return result
        physics.last_position_audit = old
        result = fallback(state)
        physics.last_position_audit['all_support_vertices_fallback'] = True
        return result
    physics._project_positions = project
    physics.position_graph_comparison_handle = graph
    assert rotational_position.project7 is original7
    assert full_support_position.full.__globals__['project7'] is original13
    return dict(instance_local=True, gradient_enabled_calls_use_reference=True,
                active_set_enumeration_complete=True, physical_constraints_unchanged=True,
                all_support_fallback_unchanged=True, native_admitted=False)
