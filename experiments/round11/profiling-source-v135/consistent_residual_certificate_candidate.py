"""Use the baseline's existing cone certificate through residual reconstruction.

The baseline and residual validators previously used different arithmetic
envelopes for the same accepted impulses. This carries the actual baseline
envelope through the convex impulse blend and rechecks the final cone. It does
not change friction coefficients, impulse budgets or mechanical force limits.
"""
import inspect,textwrap,functools
import torch

def install(model):
    import load_aware_residual as residual
    import load_aware_step as step
    from normal_projection_history_candidate import _ACTIVE_PHYSICS
    if hasattr(step,'_consistent_cone_certificate_counters'):return step._consistent_cone_certificate_counters
    counters=dict(calls=0,uses_actual_baseline_certificate=True,mechanical_limits_changed=False)
    source=inspect.getsource(residual.load_aware_proposal)
    signature='mu,limits:ResidualLimits,dt_s):'
    assert source.count(signature)==1
    source=source.replace(signature,'mu,limits:ResidualLimits,dt_s,baseline_cone_arithmetic_bound_per_mass=None):')
    needle='    base_feasible=(n>=0)'
    assert source.count(needle)==1
    source=source.replace(needle,"    if baseline_cone_arithmetic_bound_per_mass is not None:\n        cone_roundoff=torch.maximum(cone_roundoff,baseline_cone_arithmetic_bound_per_mass)\n"+needle)
    namespace=dict(residual.load_aware_proposal.__globals__)
    exec(compile(source,'<residual-proposal-with-existing-baseline-cone-certificate>','exec'),namespace)
    proposal=namespace['load_aware_proposal']
    source=inspect.getsource(residual.apply_load_aware_residual)
    signature='normal_projection,baseline_normal_arithmetic_bound_m_s=None):'
    assert source.count(signature)==1
    source=source.replace(signature,'normal_projection,baseline_normal_arithmetic_bound_m_s=None,baseline_cone_arithmetic_bound_per_mass=None):')
    needle='mu=mu,limits=limits,dt_s=dt_s)'
    assert source.count(needle)==1
    source=source.replace(needle,'mu=mu,limits=limits,dt_s=dt_s,baseline_cone_arithmetic_bound_per_mass=baseline_cone_arithmetic_bound_per_mass)')
    needle='    audit=dict(**proposal,'
    assert source.count(needle)==1
    extra='''    eps=torch.finfo(gap_m.dtype).eps
    base_radius=mu*(proposal['base_normal_per_mass']+proposal['cohesive_per_mass'])
    base_bound=eps*32*(proposal['base_tangent_per_mass'].norm(dim=-1)+base_radius.abs())
    if baseline_cone_arithmetic_bound_per_mass is not None:
        base_bound=torch.maximum(base_bound,baseline_cone_arithmetic_bound_per_mass)
    proposed_normal=proposal['normal_per_mass']+added_normal
    proposed_radius=mu*(proposed_normal+proposal['cohesive_per_mass'])
    proposed_bound=eps*64*(proposal['tangent_per_mass'].norm(dim=-1)+proposed_radius.abs())
    # Disabled contacts copy the baseline load bitwise, so they must also
    # inherit its existing certificate, including at an unloaded cone apex.
    proposed_bound=torch.where(proposal['active_loaded'],proposed_bound,torch.maximum(proposed_bound,base_bound))
    convex_t=(1-blend[:,None,None])*proposal['base_tangent_per_mass']+blend[:,None,None]*proposal['tangent_per_mass']
    convex_n=(1-blend[:,None])*proposal['base_normal_per_mass']+blend[:,None]*proposed_normal
    reconstruction=(t_final-convex_t).norm(dim=-1)+mu*(n_final-convex_n).abs()
    roundoff=eps*64*(t_final.norm(dim=-1)+mu*(n_final+proposal['cohesive_per_mass']).abs()+proposal['base_tangent_per_mass'].norm(dim=-1)+proposal['tangent_per_mass'].norm(dim=-1))
    final_cone_bound=(1-blend[:,None])*base_bound+blend[:,None]*proposed_bound+reconstruction+roundoff
'''
    source=source.replace(needle,extra+needle)
    source=source.replace('normal_final_per_mass=n_final,','normal_final_per_mass=n_final,final_cone_arithmetic_bound_per_mass=final_cone_bound,baseline_cone_arithmetic_bound_per_mass=base_bound,')
    namespace=dict(residual.apply_load_aware_residual.__globals__);namespace['load_aware_proposal']=proposal
    exec(compile(source,'<residual-with-propagated-convex-cone-certificate>','exec'),namespace)
    apply=namespace['apply_load_aware_residual']
    def checked(*args,**kwargs):
        physics=_ACTIVE_PHYSICS.get()
        if physics is not None:
            history=physics.last_pressure_audit['cone_tolerance_over_mass_m_s']
            if not bool(torch.isfinite(history).all()) or bool((history<0).any()):raise ValueError('Invalid actual baseline cone arithmetic certificate')
            kwargs['baseline_cone_arithmetic_bound_per_mass']=history
        counters['calls']+=1
        return apply(*args,**kwargs)
    step.apply_load_aware_residual=checked
    source=textwrap.dedent(inspect.getsource(step.LoadAwareResidualMixin._velocity_solve))
    assert source.count('super()._velocity_solve')==1
    source=source.replace('super()._velocity_solve','super(LoadAwareResidualMixin,self)._velocity_solve')
    needle='    motor=s[\'drive_j\'][:,:2]/dt'
    assert source.count(needle)==1
    source=source.replace(needle,"    cone_roundoff=torch.maximum(cone_roundoff,audit['final_cone_arithmetic_bound_per_mass'])\n"+needle)
    namespace=dict(step.LoadAwareResidualMixin._velocity_solve.__globals__)
    exec(compile(source,'<load-aware-step-with-consistent-final-cone-certificate>','exec'),namespace)
    step.LoadAwareResidualMixin._velocity_solve=namespace['_velocity_solve']
    step._consistent_cone_certificate_counters=counters
    return counters
