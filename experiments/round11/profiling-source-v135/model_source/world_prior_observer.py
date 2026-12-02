"""Causal missing-object process prior from the complete existing world model.

No learned tensor is introduced or replaced. This operator runs only after the
current image posterior, on rows retaining measured kinematic evidence within
the existing confidence lifetime. It never reclassifies a prediction as a new
RGB measurement. An uncached prior costs one complete physical control step.
"""
from dataclasses import dataclass, fields, is_dataclass, replace
import time
import torch


def _subset(value, index):
    if torch.is_tensor(value):
        return value.index_select(0, index)
    if is_dataclass(value):
        return type(value)(**{f.name: _subset(getattr(value, f.name), index)
                              for f in fields(value)})
    if value is None:
        return None
    raise TypeError('Only declared tensor/dataclass belief fields are supported')


def _scatter(base, index, value):
    if torch.is_tensor(base):
        return base.index_copy(0, index, value)
    if is_dataclass(base):
        return type(base)(**{f.name: _scatter(getattr(base, f.name), index,
                                             getattr(value, f.name))
                              for f in fields(base)})
    if base is None and value is None:
        return None
    raise TypeError('Incompatible observer state fields')


def install_world_prior_observer(model):
    """Mark the explicit class entrypoint; introduces no parameters or hooks."""
    model._world_prior_observer_installed = True
    model.observer_operator = dict(name='full-world-actual-action-prior-v1',
        current_image_posterior_retained=True, predicted_state_is_fresh=False,
        physical_horizon=1, new_learned_parameters=0,
        uncached_missing_observation_cost='one complete existing H1 physics rollout')
    return model


_PROCESS_TYPES = {}

def _process_type():
    from full_model import VisualBelief
    if VisualBelief not in _PROCESS_TYPES:
        @dataclass
        class ProcessBelief(VisualBelief):
            angular_velocity_valid: torch.Tensor | None = None
            world_prior_used: torch.Tensor | None = None
            world_prior_feasible: torch.Tensor | None = None

        _PROCESS_TYPES[VisualBelief] = ProcessBelief
    return _PROCESS_TYPES[VisualBelief]


def observe_with_world_prior(self, base_observe, observation, previous=None, *, initial_velocity_is_known_zero=False):
    from full_model import VisualBelief, _quaternion_yaw
    ProcessBelief = _process_type()
    # Always perform the original full current-image observation first.
    raw = base_observe(observation, previous,
        initial_velocity_is_known_zero=initial_velocity_is_known_zero)
    batch = len(raw.hidden)
    no = torch.zeros(batch, 1, dtype=torch.bool, device=raw.hidden.device)
    angular = no.clone()
    if previous is not None:
        age = previous.object_orientation_age_steps
        if age is not None:
            angular = ((raw.orientation_confidence > 0)
                & raw.fresh_geometry_valid[:, :1] & (age >= 0)
                & previous.geometry_valid[:, :1])
    values = {f.name: getattr(raw, f.name) for f in fields(VisualBelief)}
    result = ProcessBelief(**values, angular_velocity_valid=angular,
        world_prior_used=no.clone(), world_prior_feasible=no.clone())
    audit = dict(eligible=no.clone(), used=no.clone(), physical_valid=no.clone(),
        extra_full_control_rollouts=0, wall_s=0., cache_reused=False,
        no_fabricated_measurements=True, confidence_lifetime_extended=False)
    self.last_world_prior_observation_audit = audit
    if previous is None:
        return result
    previous_angular = getattr(previous, 'angular_velocity_valid', None)
    # An externally constructed belief without evidence metadata is refused.
    if previous_angular is None:
        return result
    eligible = ((~raw.fresh_geometry_valid[:, :1])
        & raw.geometry_valid.all(-1, keepdim=True)
        & previous.geometry_valid.all(-1, keepdim=True)
        & previous.velocity_valid & previous_angular
        & (raw.object_confidence >= self.cfg.geometry_confidence_gate)
        & (previous.orientation_confidence * .8 >= self.cfg.geometry_confidence_gate))
    audit['eligible'] = eligible.detach().clone()
    index = eligible[:, 0].nonzero(as_tuple=False).flatten()
    if not len(index):
        return result
    prior_input = _subset(previous, index)
    action = observation.previous_action.index_select(0, index)[:, None]
    abort = getattr(self, 'training_abort_on_invalid_chain', False)
    started = time.monotonic()
    try:
        self.training_abort_on_invalid_chain = False
        prediction = self.imagine(prior_input, action)
    finally:
        self.training_abort_on_invalid_chain = abort
    audit.update(extra_full_control_rollouts=1, wall_s=time.monotonic()-started)
    physical_valid = prediction.step_validity[:, 0:1].bool()
    for tensor in (prediction.object_position_m[:, 0],
                   prediction.object_velocity_m_s[:, 0],
                   prediction.object_quaternion_wxyz[:, 0],
                   prediction.object_angular_velocity_rad_s[:, 0],
                   prediction.uncertainty[:, 0]):
        physical_valid = physical_valid & torch.isfinite(tensor).all(-1, keepdim=True)
    audit['physical_valid'] = no.index_copy(0, index, physical_valid).detach()
    good_local = physical_valid[:, 0].nonzero(as_tuple=False).flatten()
    if not len(good_local):
        return result
    good = index.index_select(0, good_local)
    current = _subset(raw, good)
    p = prediction.object_position_m[:, 0].index_select(0, good_local)
    q = prediction.object_quaternion_wxyz[:, 0].index_select(0, good_local)
    state = replace(current.physical, object_position_m=p,
        object_velocity_m_s=prediction.object_velocity_m_s[:, 0].index_select(0, good_local),
        object_quaternion_wxyz=q, object_yaw_rad=_quaternion_yaw(q),
        object_angular_velocity_rad_s=prediction.object_angular_velocity_rad_s[:, 0].index_select(0, good_local))
    # Current robot telemetry/anchors are retained. Re-evaluate the original
    # current-image ROI branch at the process-predicted object location.
    obs = _subset(observation, good)
    _, _, spatial = self.vision.encode(obs.rgb)
    _, _, anchors = self._raw_graph(state, current.object_confidence)
    nv = self.node_roi_project(self._roi_visual(spatial, anchors, obs))
    ev = self.edge_roi_project(self._roi_visual(spatial, (anchors[:, :1]+anchors[:, 1:])*.5, obs))
    nodes, edges = self._graph_visual(state, current.object_confidence, nv, ev, current.hidden)
    logits = self._events(current.hidden, nodes, edges)
    gap, _, _ = self.physics.gaps_and_normals(state)
    state = replace(state, contact_probability=logits[..., 0].sigmoid()
        * torch.exp(-gap.abs()/self.cfg.contact_gate_m)*current.object_confidence)
    nodes, edges = self._graph_visual(state, current.object_confidence, nv, ev, current.hidden)
    old = _subset(previous, good)
    sigma = torch.maximum(current.geometry_uncertainty_m,
        torch.maximum(old.geometry_uncertainty_m,
            prediction.uncertainty[:, 0].index_select(0, good_local)))
    current = replace(current, physical=state, graph_nodes=nodes, graph_edges=edges,
        node_visual=nv, edge_visual=ev, event_logits=logits,
        predicted_visibility_logits=self.measurement_visibility_head(torch.cat((current.hidden, nodes[:, 0]), -1)),
        velocity_valid=torch.ones_like(current.velocity_valid),
        orientation_confidence=old.orientation_confidence*.8,
        geometry_uncertainty_m=sigma)
    # Refresh only accepted rows. Unaccepted/fresh rows remain exactly the
    # original observer result; measurement values/ages remain real-only.
    for f in fields(VisualBelief):
        setattr(result, f.name, _scatter(getattr(result, f.name), good, getattr(current, f.name)))
    result.angular_velocity_valid = angular.index_fill(0, good, True)
    result.world_prior_used = no.index_fill(0, good, True)
    result.world_prior_feasible = result.world_prior_used.clone()
    audit['used'] = result.world_prior_used.detach().clone()
    return result

