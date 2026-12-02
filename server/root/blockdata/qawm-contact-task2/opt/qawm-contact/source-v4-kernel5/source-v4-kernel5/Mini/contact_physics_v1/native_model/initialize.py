"""Create a deterministic, UNTRAINED native-cube model artifact.

Run from repository root with PYTHONPATH=.  This never starts Isaac or training.
"""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import hashlib
import json
import torch
from .contracts import NativeCubeModelConfig
from .model import NativeCubeQAWMContact

def sha256(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    root=Path(__file__).resolve().parent
    artifact=root/"artifacts"
    artifact.mkdir(exist_ok=True)
    torch.manual_seed(20261029)
    config=NativeCubeModelConfig()
    model=NativeCubeQAWMContact(config).eval()
    weights=artifact/"qawm_contact_native_cube_untrained.pt"
    torch.save(dict(schema="qawm-contact-native-cube-init-v1",
        config=asdict(config),state_dict=model.state_dict(),
        trained=False,optimizer_steps=0,
        source_scene="Mini/contact_physics_v1/arm_environment.py",
        camera_order=["fixed_detail","wrist"]),weights)
    files=["contracts.py","adapter.py","physics.py","model.py","planner.py","initialize.py"]
    manifest=dict(schema="qawm-contact-native-cube-init-v1",
        scene="native arm, 50 um metal cube on 350 um support",
        trained=False,optimizer_steps=0,scene_physics_qualified=False,
        target_marker_and_camera_qualified=False,
        evaluation_performed=False,checkpoint=weights.name,
        checkpoint_sha256=sha256(weights),parameter_count=sum(p.numel() for p in model.parameters()),
        input_boundary="dual RGB + fixed calibration + robot telemetry/action memory only",
        camera_order=["fixed_detail","wrist"],
        source_sha256={name:sha256(root/name) for name in files},
        scene_source_sha256=sha256(root.parent/"arm_environment.py"),
        scene_config_sha256=sha256(root.parent/"arm_config.py"),
        required_before_control=["resolve native contact penetration",
            "validate RGB marker visibility and camera calibration",
            "collect permitted training data and train",
            "independently validate geometry, events, rollout, reward and closed-loop safety"])
    (artifact/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({k:manifest[k] for k in
        ("checkpoint","checkpoint_sha256","parameter_count","trained","scene_physics_qualified")},indent=2))

if __name__=="__main__":
    main()

