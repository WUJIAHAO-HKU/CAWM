"""Match the existing post-contact jaw response to speculative contact.

The normal solver activates contacts that close during the actual microstep,
but the CAD boundary previously stopped opposed jaw closure only when both
initial gaps were inside the contact skin. That mismatch can prescribe two
incompatible inward boundary velocities before the position gap reaches zero.
This candidate extends the same jaw response by its declared closure sweep;
hand translation, yaw, opening, force limits and contact constraints are kept.
It is not installed in a formal run until complete-window training passes.
"""
from contextvars import ContextVar
import torch
import torch.nn.functional as F

_MICROSTEP = ContextVar('swept_boundary_microstep', default=None)


class SweptFingerBoundaryMixin:
    def _velocity_solve(self, state, dt, attraction):
        token = _MICROSTEP.set(float(dt))
        try:
            return super()._velocity_solve(state, dt, attraction)
        finally:
            _MICROSTEP.reset(token)

    def _contacts(self, state):
        gap, normal, lever, boundary = super()._contacts(state)
        dt = _MICROSTEP.get()
        if dt is None:
            return gap, normal, lever, boundary
        jaw = F.normalize(state.finger_tip_m[:, 1] - state.finger_tip_m[:, 0], dim=-1, eps=1e-12)
        line = F.normalize(lever[:, 1] - lever[:, 0], dim=-1, eps=1e-12)
        alignment = (jaw * line).sum(-1, keepdim=True)
        incompatible = ((boundary[:, 1] - boundary[:, 0]) * line).sum(-1, keepdim=True)
        spacing = (state.finger_tip_m[:, 1] - state.finger_tip_m[:, 0]).norm(dim=-1, keepdim=True)
        compression = spacing > state.commanded_aperture_m + self.cfg.finger_command_tip_offset_m
        safe = torch.where(alignment.abs() > .01, alignment, torch.ones_like(alignment))
        # The same symmetric aperture coordinate drives both fingers. This is
        # a swept activation distance, not an enlarged penetration tolerance.
        per_finger_sweep = (-incompatible / safe.abs()).clamp_min(0) * dt / 2
        swept = (gap[:, :2] <= self.cfg.contact_skin_m + per_finger_sweep).all(-1, keepdim=True)
        react = swept & compression & (incompatible < 0) & (alignment.abs() > .01)
        correction = torch.where(react, incompatible / safe, torch.zeros_like(incompatible)) * jaw
        fingers = boundary[:, :2] + torch.stack((correction / 2, -correction / 2), 1)
        return gap, normal, lever, torch.cat((fingers, boundary[:, 2:]), 1)


def install(model):
    physics = model.physics
    if isinstance(physics, SweptFingerBoundaryMixin):
        return
    physics.__class__ = type('SweptBoundary' + type(physics).__name__,
                            (SweptFingerBoundaryMixin, type(physics)), {})
