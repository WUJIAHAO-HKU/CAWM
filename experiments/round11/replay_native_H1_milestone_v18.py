"""CPU-only replay of an inspected development frame at the fixed H1 milestone.

The observation is never added to a training dataset. This uses the unchanged
model source, observation checks and geometry gates from the training package.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time

import torch

T = Path('/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference')
RUNTIME = Path('/opt/qawm-contact/round11/integrated-release-v7-margin2')
OUT = Path('/opt/qawm-contact/round11/H1-complete-native-replay-v18')
OBS = OUT / 'public-observation-000.pt'
sys.path[:0] = [str(T / 'source'), str(RUNTIME), '/opt/qawm-contact/source-v4-kernel5']
torch.set_num_threads(2)
from full_model import restore_full_model, _keypoint_pixels, _triangulate
from Mini.contact_physics_v1.native_model.contracts import PublicObservation


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def serial(value):
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


status = json.loads((T / 'runs/M0/seed0/H1/status.json').read_text())
expected = dict(grounding=5000, H1=100, H5=0, H10=0)
assert status['complete'] and status['phase_updates'] == expected
checkpoint = T / 'runs/M0/seed0/H1/checkpoint.pt'
digest = sha(checkpoint)
assert digest == status['checkpoint_sha256']
frozen = OUT / 'checkpoint.pt'
if frozen.exists():
    assert sha(frozen) == digest
else:
    shutil.copyfile(checkpoint, frozen)
assert sha(frozen) == digest
payload = torch.load(frozen, map_location='cpu', weights_only=True)
assert payload['resume']['phase_updates'] == expected
runtime_binding = json.loads((T / 'campaign/runtime-binding-v7.json').read_text())
model = restore_full_model(payload, runtime_path=str(RUNTIME),
    runtime_sha256=runtime_binding['sha256'], device='cpu', backend='tensor').eval()
raw = torch.load(OBS, map_location='cpu', weights_only=True)
observation = PublicObservation.from_dict(raw, model.cfg.image_size)
with torch.no_grad():
    visual, heatmap, spatial = model.vision.encode(observation.rgb)
    pixel, _ = _keypoint_pixels(heatmap, model.cfg.image_size)
    visibility = model.visibility_head(visual).sigmoid()
    point, ray, triangulation = _triangulate(pixel, observation.intrinsic,
        observation.camera_to_world, return_diagnostics=True)
    belief = model.observe(observation, initial_velocity_is_known_zero=True)
report = dict(phase='fixed_H1_milestone_CPU_development_replay_complete',
    checkpoint_sha256=digest, phase_updates=payload['resume']['phase_updates'],
    full_training_curriculum_completed=False, optimizer_updates=0,
    inspected_development_frame_never_training_authorized=True,
    observation_sha256=sha(OBS), source_manifest_sha256=sha(T/'source/source-manifest.json'),
    runtime_manifest_sha256=sha(RUNTIME/'source-manifest.json'),
    pixels=serial(pixel), visibility=serial(visibility), triangulation=serial(triangulation),
    geometry_valid=serial(belief.geometry_valid),
    object_confidence=serial(belief.object_confidence), goal_confidence=serial(belief.goal_confidence),
    goal_audit=serial(model.last_goal_observation_audit),
    velocity_audit=serial(model.last_object_velocity_audit),
    object_position_m=serial(belief.physical.object_position_m),
    goal_position_m=serial(belief.goal_position_m),
    formal_SR=None, epoch=time.time())
(OUT/'REPORT.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2), flush=True)
