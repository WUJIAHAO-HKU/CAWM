"""Development: finite-mass shared finger response in a failed contact solve.

The rigid-body-only normal projection cannot reconcile a pinched part with
prescribed inward jaw velocity. A seven-coordinate contact projection includes
the declared shared prismatic coordinate. A retry replaces only the failed
boundary response and reruns the original full contact solve from its input.
Original normal/friction/force/work audits still decide acceptance. No gravity,
adhesion, drive or residual impulse from the discarded solve is retained.
"""
import inspect, textwrap
from contextvars import ContextVar
import torch

_BOUNDARY = ContextVar('joint_velocity_boundary', default=None)
_PROJECT = None


def joint_projection(velocity, omega, *, gap, normal, lever, boundary, side, dt,
                     joint_axes, joint_inverse_mass_ratio):
    global _PROJECT
    if _PROJECT is None:
        import normal_feasibility
        s = inspect.getsource(normal_feasibility.normal_project)
        s = s.replace('side,dt):', 'side,dt,joint_axes,joint_inverse_mass_ratio):', 1)
        s = s.replace('B,N=gap.shape;D=6', 'B,N=gap.shape;D=7')
        s = s.replace("y=torch.cat((velocity,omega*side),-1)",
                      "y=torch.cat((velocity,omega*side,velocity.new_zeros(len(velocity),1)),-1)")
        line = '    inv_metric=y.new_tensor([1.,1.,1.,6.,6.,6.])'
        assert s.count(line) == 1
        s = s.replace(line, "    joint_column=torch.cat((-(normal[:,:2]*joint_axes).sum(-1),torch.zeros_like(gap[:,2:])),1)\n"
                           "    A=torch.cat((A,joint_column[:,:,None]),-1)\n"
                           "    inv_metric=y.new_tensor([1.,1.,1.,6.,6.,6.,joint_inverse_mass_ratio])")
        s = s.replace("audit=dict(valid=ok,", "audit=dict(shared_joint_velocity_increment_m_s=result[:,6],valid=ok,")
        s = s.replace('result[:,3:]/side', 'result[:,3:6]/side')
        namespace = dict(normal_feasibility.normal_project.__globals__)
        exec(compile(s, '<seven-coordinate-body-and-shared-finger-contact>', 'exec'), namespace)
        _PROJECT = namespace['normal_project']
    return _PROJECT(velocity, omega, gap=gap, normal=normal, lever=lever,
                    boundary=boundary, side=side, dt=dt, joint_axes=joint_axes,
                    joint_inverse_mass_ratio=joint_inverse_mass_ratio)


class JointVelocityBoundaryMixin:
    def _contacts(self, state):
        gap, normal, lever, boundary = super()._contacts(state)
        current = _BOUNDARY.get()
        if current is not None and current[0] is self:
            boundary = current[1]
        return gap, normal, lever, boundary


def retry(physics, state, dt, attraction, gap, normal, lever, boundary, valid):
    if not isinstance(physics, JointVelocityBoundaryMixin) or _BOUNDARY.get() is not None:
        return None
    ids = (~valid).nonzero(as_tuple=False).flatten()
    if not len(ids):
        return None
    c = physics.cfg
    axes, _, _ = physics._position_axes_and_q(state)
    side = 2 * c.cube_half_side_m
    ratio = c.mass_kg / sum(physics.position_specification.finger_mass_kg)
    v, w, impulses, ok, audit = joint_projection(
        state.object_velocity_m_s[ids].double(), state.object_angular_velocity_rad_s[ids].double(),
        gap=gap[ids].double(), normal=normal[ids].double(), lever=lever[ids].double(),
        boundary=boundary[ids].double(), side=side, dt=dt, joint_axes=axes[ids].double(),
        joint_inverse_mass_ratio=ratio)
    dq = audit['shared_joint_velocity_increment_m_s']
    raw = state.finger_velocity_m_s
    if state.finger_angular_velocity_rad_s is not None:
        raw = raw + torch.cross(state.finger_angular_velocity_rad_s,
                              state.object_position_m[:,None]+lever[:,:2]-state.finger_tip_m, dim=-1)
    ctx = physics._position_context
    initial_q_dot = ((state.finger_joint_position_m-ctx['q_before']) / dt).mean(-1)
    boundary_q_adjustment = ((boundary[:,:2]-raw)*axes).sum(-1).mean(-1)
    final_q_dot = initial_q_dot[ids].double()+boundary_q_adjustment[ids].double()+dq
    speed_limit = physics.position_specification.maximum_joint_speed_m_s
    eps = torch.finfo(gap.dtype).eps
    force = impulses[:,:2]*c.mass_kg/dt
    ok = ok & (force <= c.hard_normal_reaction_guard_n*(1+32*eps)).all(-1)
    ok = ok & (final_q_dot.abs() <= speed_limit*(1+32*eps))
    physics.last_joint_boundary_attempt = dict(indices=ids.detach(), accepted=ok.detach(),
        q_velocity_increment_m_s=dq.detach(), final_q_velocity_m_s=final_q_dot.detach(),
        reaction_force_n=force.detach(), normal_projection=audit,
        joint_mass_kg=sum(physics.position_specification.finger_mass_kg),
        original_force_and_speed_limits_retained=True)
    if not bool(ok.any()):
        return None
    delta = torch.where(ok, dq, torch.zeros_like(dq)).to(gap.dtype)
    corrected = boundary[ids,:2] + axes[ids]*delta[:,None,None]
    replacement = boundary.clone()
    replacement = replacement.index_copy(0, ids, torch.cat((corrected,boundary[ids,2:]),1))
    token = _BOUNDARY.set((physics, replacement))
    try:
        # Only velocity contact math is retried; the input already contains
        # external impulses, which are never integrated again here.
        from fast_predictor import AcceleratedCAD
        answer = AcceleratedCAD._velocity_solve(physics, state, dt, attraction)
        physics.last_joint_boundary_attempt['final_solve_valid'] = physics.last_pressure_audit['feasible'].detach()
        return answer
    finally:
        _BOUNDARY.reset(token)


def install(model):
    import fast_predictor
    physics = model.physics
    if not isinstance(physics, JointVelocityBoundaryMixin):
        physics.__class__ = type('JointVelocity' + type(physics).__name__,
                                (JointVelocityBoundaryMixin, type(physics)), {})
    if getattr(fast_predictor, '_joint_velocity_retry_installed', False):
        return
    s = textwrap.dedent(inspect.getsource(fast_predictor.AcceleratedCAD._velocity_solve))
    needle = '    if self._valid_during_step is None:self._valid_during_step=torch.ones_like(valid)'
    assert s.count(needle) == 1
    s = s.replace(needle, "    retried=retry_joint_boundary(self,state,dt,attraction,gap,normal,lever,boundary,valid)\n"
                          "    if retried is not None:return retried\n" + needle)
    namespace = dict(fast_predictor.AcceleratedCAD._velocity_solve.__globals__)
    namespace['retry_joint_boundary'] = retry
    exec(compile(s, '<full-contact-solve-with-shared-joint-response-retry>', 'exec'), namespace)
    fast_predictor.AcceleratedCAD._velocity_solve = namespace['_velocity_solve']
    fast_predictor._joint_velocity_retry_installed = True
