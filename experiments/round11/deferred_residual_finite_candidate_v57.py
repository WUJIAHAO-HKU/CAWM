"""Defer inference-only residual finite-check host synchronization to a control.

All residuals are still checked. Training uses the original immediate checks.
No arithmetic, integration, solver, contact audit, neural module or action is
removed. This candidate needs actual CPU/GPU equivalence before deployment.
"""
import hashlib
import inspect
import textwrap
import types
from pathlib import Path
import torch


def _semantic_code(code):
    return (code.co_code,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,
            code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount,
            tuple(_semantic_code(v) if isinstance(v,types.CodeType) else v for v in code.co_consts))


def _compile_in_original_closure(source,function,namespace,filename):
    # Some installed solvers are dynamically compiled outside a class and
    # use explicit super(Class,self); others close over __class__. Recreate
    # exactly the original free-variable scope rather than inventing a class.
    assignments=''.join(name+'=None\n' for name in function.__code__.co_freevars)
    wrapped='def _original_scope():\n'+textwrap.indent(assignments+source+
        '\nreturn '+function.__name__+'\n','    ')
    exec(compile(wrapped,filename,'exec'),namespace)
    return namespace['_original_scope']().__code__


def _callback_is_finite(physics, control):
    valid = torch.isfinite(control).all()
    if not getattr(physics, '_deferred_callback_check_active_v57', False) or torch.is_grad_enabled():
        return bool(valid)
    old = physics._deferred_callback_check_valid_v57
    physics._deferred_callback_check_valid_v57 = valid if old is None else old & valid
    physics._deferred_callback_check_stats_v57['deferred_microstep_checks'] += 1
    return True


def install(physics):
    if hasattr(physics, '_deferred_callback_check_stats_v57'):
        raise RuntimeError('Install once on a fresh physics instance')
    owner = next((cls for cls in type(physics).__mro__ if cls.__name__ == 'LoadAwareResidualMixin'), None)
    if owner is None:
        raise RuntimeError('The unchanged load-aware residual mixin is required')
    function = owner.__dict__['_velocity_solve']
    if not getattr(function, '_deferred_callback_body_v57', False):
        try:source = textwrap.dedent(inspect.getsource(function))
        except (OSError,TypeError) as error:
            raise RuntimeError('Record the actual dynamic solver compile source before installing: '+function.__code__.co_filename) from error
        anchor = 'not bool(torch.isfinite(control).all())'
        if source.count(anchor) != 1:
            raise RuntimeError('Residual finite-check source changed')
        replacement = source.replace(anchor, 'not _qawm_callback_is_finite_v57(self,control)')
        # Reuse the original __class__ closure so zero-argument super() keeps
        # the exact same base solver. Existing bound wrappers retain this same
        # function object; other physics instances use immediate checks.
        namespace = dict(function.__globals__)
        reconstructed=_compile_in_original_closure(source,function,namespace,
            '<original-residual-finite-proof-v57>')
        if _semantic_code(reconstructed)!=_semantic_code(function.__code__):
            raise RuntimeError('Recorded source does not reproduce the actual installed solver bytecode')
        code=_compile_in_original_closure(replacement,function,namespace,
            '<deferred-residual-finite-candidate-v57>')
        if code.co_freevars != function.__code__.co_freevars:
            raise RuntimeError('Solver closure changed')
        function.__globals__['_qawm_callback_is_finite_v57'] = _callback_is_finite
        function.__code__ = code
        function._deferred_callback_body_v57 = True
        function._deferred_original_source_sha_v57 = hashlib.sha256(source.encode()).hexdigest()
    # Installed numerical adapters may expose either a bound method or an
    # instance function. Preserve its original call convention verbatim.
    previous = physics.step
    stats = dict(controls=0, deferred_microstep_checks=0, deferred_host_checks=0,
                 immediate_autograd_controls=0, numerical_equivalence_admitted=False,
                 original_solver_source_sha256=function._deferred_original_source_sha_v57,
                 installed_solver_bytecode_reconstruction_verified=True,
                 source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                 all_residual_finite_checks_retained=True,
                 neural_or_physical_arithmetic_changed=False)

    def step(self, *args, **kwargs):
        if torch.is_grad_enabled() or not getattr(self, '_deferred_callback_check_enabled_v57', True):
            if torch.is_grad_enabled(): self._deferred_callback_check_stats_v57['immediate_autograd_controls'] += 1
            return self._deferred_callback_original_step_v57(*args, **kwargs)
        self._deferred_callback_check_active_v57 = True
        self._deferred_callback_check_valid_v57 = None
        try:
            result = self._deferred_callback_original_step_v57(*args, **kwargs)
            valid = self._deferred_callback_check_valid_v57
            if valid is not None:
                self._deferred_callback_check_stats_v57['deferred_host_checks'] += 1
                if not bool(valid):
                    raise ValueError('Residual callback must return finite control-budget Ns[B,3,3] on the physical state device/dtype')
            self._deferred_callback_check_stats_v57['controls'] += 1
            return result
        finally:
            self._deferred_callback_check_active_v57 = False
            self._deferred_callback_check_valid_v57 = None

    physics._deferred_callback_original_step_v57 = previous
    physics.step = types.MethodType(step, physics)
    physics._deferred_callback_check_active_v57 = False
    physics._deferred_callback_check_valid_v57 = None
    physics._deferred_callback_check_enabled_v57 = True
    physics._deferred_callback_check_stats_v57 = stats
    return stats
