"""Isolate compiled function code caches for the unchanged v148 math candidate."""
from pathlib import Path
import hashlib
import itertools
import types
import fused_pressure_contractions_v148 as implementation

_IDS = itertools.count()


def fresh_code(code, label):
    # Dynamo caches execution plans on code objects. Sharing a code object
    # between function clones with independent globals can reference a
    # __compiled_fn_N symbol that exists only in the other namespace.
    constants = tuple(fresh_code(value, label) if isinstance(value, types.CodeType)
                      else value for value in code.co_consts)
    return code.replace(co_consts=constants,
                        co_filename=code.co_filename + '::independent-pressure-' + label)


def clone_function(function, overrides):
    namespace = dict(function.__globals__)
    namespace.update(overrides)
    result = types.FunctionType(
        fresh_code(function.__code__, str(next(_IDS))), namespace,
        function.__name__, function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    result.__annotations__ = dict(function.__annotations__)
    return result


def install(policy):
    implementation.clone_function = clone_function
    bundle = implementation.install(policy)
    bundle['receipt'].update(
        compiler_namespace_revision='v155-independent-code-objects',
        compiler_adapter_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_pressure_math_and_candidate_tests_retained=True,
        NN_weights_or_physical_equations_changed=False)
    return bundle


def CPU_checks():
    import torch
    def sample(x, *, gain=2.):
        def inner(value):
            return value.square() + 1
        return inner(x) * gain
    left = clone_function(sample, {})
    right = clone_function(sample, {})
    assert left.__code__ is not sample.__code__ and left.__code__ is not right.__code__
    nested = lambda fn: [v for v in fn.__code__.co_consts if isinstance(v, types.CodeType)]
    assert nested(left)[0] is not nested(right)[0]
    a = torch.compile(left, backend='eager', fullgraph=True)
    b = torch.compile(right, backend='eager', fullgraph=True)
    x = torch.arange(8, dtype=torch.float64)
    with torch.no_grad():
        for _ in range(3):
            assert torch.equal(a(x, gain=3.), sample(x, gain=3.))
            assert torch.equal(b(x, gain=3.), sample(x, gain=3.))
    assert not torch.cuda.is_initialized()
    return dict(passed=True, separate_top_and_nested_code_objects=True,
                alternating_compiled_calls_same_values=True, CUDA_started=False,
                actual_model_qualification_still_required=True)


if __name__ == '__main__':
    import json
    print(json.dumps(CPU_checks()))
