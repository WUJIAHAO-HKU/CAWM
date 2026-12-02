"""Propagate the baseline's existing arithmetic envelope into residual QP QA.

The rigid inequalities, candidate bases, solve and mechanical limits stay the
same. This is a development candidate until full-window and AD checks pass.
"""
import inspect
import torch
import normal_feasibility

def history_projection():
    source=inspect.getsource(normal_feasibility.normal_project)
    assert source.count('side,dt):')==1 and source.count('return residual,bound')==1
    source=source.replace('side,dt):','side,dt,upstream_bound=None):',1)
    source=source.replace('        return residual,bound',
        '        if upstream_bound is not None:bound=bound+upstream_bound[:,None]\n        return residual,bound',1)
    namespace=dict(normal_feasibility.normal_project.__globals__)
    exec(compile(source,'<normal-projection-with-baseline-arithmetic-history>','exec'),namespace)
    return namespace['normal_project']

def install(model):
    import load_aware_step
    project_math=history_projection()
    counters=dict(calls=0,baseline_arithmetic_history_propagated=True,physical_force_or_geometry_limits_changed=False)
    def factory(*,gap,normal,lever,boundary,side,dt):
        def project(v,w,total_normal_per_mass):
            history=model.physics.last_pressure_audit['normal_velocity_tolerance_m_s']
            if history.shape!=gap.shape or not bool(torch.isfinite(history).all()) or bool((history<0).any()):
                raise ValueError('Invalid actual baseline arithmetic envelope')
            result=project_math(v,w,gap=gap,normal=normal,lever=lever,boundary=boundary,side=side,dt=dt,upstream_bound=history)
            project.last_audit=dict(result[-1],baseline_arithmetic_history_m_s=history)
            counters['calls']+=1
            return result[:4]
        project.last_audit=None
        return project
    load_aware_step.make_normal_projector=factory
    return counters
