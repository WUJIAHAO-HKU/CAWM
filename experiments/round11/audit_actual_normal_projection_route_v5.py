"""Untimed CPU integration audit of actual full-model projection routing.

The inspected native development image remains excluded from all training.
No robot action, optimizer update or inference latency result is produced.
"""
from pathlib import Path
import sys
import json
import time
import hashlib
import copy

import torch

R = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
root = R/'normal-projection-graph-candidate-v5'
plan = json.loads((R/'intermediate-M0-native-v19-exact-projection/plan.json').read_text())
sys.path[:0] = [plan[k]['path'] for k in ['model_source', 'framework', 'runtime']]
sys.path.append(str(R/'operations'))
sys.path.append(str(root/'source'))
torch.set_num_threads(1)

from full_model import restore_full_model
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from coupled_friction_completion_candidate import install as install_friction
from normal_projection_history_candidate import install as install_history
from consistent_residual_certificate_candidate import install as install_cone
from joint_contact_velocity_candidate import install as install_jaw
from normal_projection_graph_candidate import install as install_graph
import load_aware_step

out = root/'CPU-INTEGRATION.json'
started = time.time()
state = dict(phase='setup', optimizer_updates=0, executed_actions=0, formal_SR=None,
             inspected_development_frame_never_training_authorized=True)
def save(**values):
    state.update(values, epoch=time.time(), elapsed_s=time.time()-started)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(out)
save()

payload = torch.load(plan['checkpoint']['path'], map_location='cpu', weights_only=True)
model = restore_full_model(payload, runtime_path=plan['runtime']['path'],
    runtime_sha256=plan['runtime']['sha256'], device='cpu', backend='tensor').eval()
install_friction(model)
install_history(model)
install_cone(model)
install_jaw(model)
original_factory = load_aware_step.make_normal_projector
aliases = []
for cls in type(model.physics).__mro__:
    fn = cls.__dict__.get('_velocity_solve')
    if hasattr(fn, '__globals__') and 'make_normal_projector' in fn.__globals__:
        aliases.append(dict(cls=cls.__name__, same_factory=fn.__globals__['make_normal_projector'] is original_factory,
            copied_globals=fn.__globals__ is not load_aware_step.__dict__, code_file=fn.__code__.co_filename))
reference = copy.deepcopy(model.physics)
handle = install_graph(model)
raw = torch.load(R/'intermediate-M0-native-v19-exact-projection/seed202610901/public-observation-000.pt',
                 map_location='cpu', weights_only=True)
o = PublicObservation.from_dict(raw, model.cfg.image_size)
with torch.no_grad():
    belief = model.observe(o, initial_velocity_is_known_zero=True)
    action = o.previous_action[:, None]*0
    save(phase='full_model_reference_CPU_H1', actual_caller_aliases=aliases,
         updated_routes=handle.routing, geometry_valid=belief.geometry_valid.tolist())
    active = model.physics
    model.physics = reference
    expected = model.imagine(belief, action)
    reference_counts = dict(encountered=handle.encountered_calls, enabled=handle.enabled_calls,
                            GPU_captures=handle.calls)
    model.physics = active
    save(phase='full_model_installed_CPU_H1', reference_counts=reference_counts)
    observed = model.imagine(belief, action)
    counts = dict(encountered=handle.encountered_calls-reference_counts['encountered'],
                  enabled=handle.enabled_calls-reference_counts['enabled'], GPU_captures=handle.calls)
    tensor_equal = {}
    for name in expected.__dataclass_fields__:
        a, b = getattr(expected, name), getattr(observed, name)
        if torch.is_tensor(a):
            tensor_equal[name] = torch.equal(a, b)
    assert reference_counts['enabled'] == 0
    assert counts['enabled'] > 0
    assert tensor_equal and all(tensor_equal.values())
    save(phase='complete', actual_route_exercised=True, candidate_counts=counts,
         whole_H1_prediction_tensor_equality=tensor_equal, all_forward_tensors_bitwise_equal=True,
         checkpoint_sha256=plan['checkpoint']['sha256'], logical_parameters=sum(p.numel() for p in model.parameters()),
         no_CUDA_capture_tested_in_this_CPU_audit=True)
print(json.dumps(state, indent=2), flush=True)
