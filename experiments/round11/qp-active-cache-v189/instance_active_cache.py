"""Private-instance cache proposal; exhaustively checked native reference retained."""
import inspect, types
import torch
import small_position_qp
import rotational_position
import full_support_position
from cached_projection import cached_projection


def install_for_comparison(physics):
    source = inspect.getsource(small_position_qp.minimum_metric_projection)
    first_reference = rotational_position.project7
    fallback_reference = full_support_position.full.__globals__['project7']
    caches = []

    def create(reference, text):
        anchor = '    for size in range(1,min(constraints,dimension)+1):\n'
        assert text.count(anchor) == 1
        text = text.replace(anchor, anchor +
            '        if bool(torch.isfinite(torch.cat(costs,1)).any(1).all()):break\n')
        namespace = dict(reference.__globals__)
        exec(compile(text, '<certified-active-cache-v189>', 'exec'), namespace)
        early = namespace[reference.__name__]
        def project(*args, **kwargs):
            return (reference if torch.is_grad_enabled() else early)(*args, **kwargs)
        result = cached_projection(project, reference.__globals__['PositionQPResult'])
        caches.append(result)
        return result

    fast = create(first_reference, source.replace('dimension>4', 'dimension>7'))
    full = create(fallback_reference, source.replace('constraints>5 or dimension>4',
                                                    'constraints>13 or dimension>7'))
    def clone(function, solver):
        namespace = dict(function.__globals__, project7=solver)
        copied = types.FunctionType(function.__code__, namespace, function.__name__,
                                    function.__defaults__, function.__closure__)
        copied.__kwdefaults__ = function.__kwdefaults__
        return types.MethodType(copied, physics)
    first = clone(rotational_position.RotationalPosition._project_positions, fast)
    fallback = clone(full_support_position.full, full)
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
    physics.position_active_cache_statistics = [x.statistics for x in caches]
    assert rotational_position.project7 is first_reference
    assert full_support_position.full.__globals__['project7'] is fallback_reference
    return dict(instance_local=True, cached_indices_only=True,
                fresh_KKT_certificate_required=True, fallback_on_uncertified_rows=True,
                gradient_enabled_calls_use_reference=True, architecture_changed=False)
