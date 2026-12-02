"""Explicit numerical-resolution candidate; every physical module is retained.

Native simulation, control period, contact laws, solver iterations, force/speed
limits and final feasibility checks stay fixed. This changes the predictor's
near-contact integration resolution and must be evaluated before admission.
"""
import hashlib
import inspect
import marshal
import types

_ORIGINALS={}


def install(physics,near_substep_s):
    if near_substep_s not in (.0005,.001,.002,.005,.01):
        raise ValueError('Only the declared numerical-resolution candidates')
    owner=next((cls for cls in type(physics).__mro__ if cls.__module__=='cad_contact_physics' and 'step' in cls.__dict__),None)
    if owner is None:
        raise ValueError('Conservative swept-contact selector owner not found')
    if owner not in _ORIGINALS:
        original=owner.__dict__['step']
        if .0005 not in original.__code__.co_consts or .01 not in original.__code__.co_consts:
            raise ValueError('Original numerical selector differs')
        _ORIGINALS[owner]=original
    original=_ORIGINALS[owner]
    constants=tuple(near_substep_s if type(value) is float and value==.0005 else
        'near'+str(round(near_substep_s*1e6))+'us' if value=='near500us' else value
        for value in original.__code__.co_consts)
    code=original.__code__.replace(co_consts=constants)
    replacement=types.FunctionType(code,original.__globals__,original.__name__,original.__defaults__,original.__closure__)
    replacement.__kwdefaults__=original.__kwdefaults__
    owner.step=replacement
    physics.integration_policy=dict(physics.integration_policy,near_substep_s=near_substep_s,
        scope='Explicit candidate predictor resolution; all original conservative sweep/physical constraints retained')
    return dict(near_substep_s=near_substep_s,original_near_substep_s=.0005,far_substep_s=.01,
        control_period_s=physics.cfg.dt_s,source_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),
        original_selector_source_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest(),
        effective_selector_bytecode_sha256=hashlib.sha256(marshal.dumps(code)).hexdigest(),
        solver_iterations_unchanged=True,all_contact_constraints_and_learned_modules_retained=True,
        native_simulation_rate_changed=False,admitted=False)
