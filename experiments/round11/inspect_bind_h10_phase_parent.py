"""Bind the actual completed own H5 checkpoint, without resetting its optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--role', choices=['M0','A2'], required=True)
    parser.add_argument('--phase-ready', type=Path, required=True)
    parser.add_argument('--parent', type=Path, required=True)
    args = parser.parse_args()
    import torch
    phase = json.loads(args.phase_ready.read_text())
    payload = torch.load(args.parent, map_location='cpu', weights_only=True)
    previous = payload['training_protocol']
    if previous['variant_id'] != args.role or previous['seed'] != 0 or not previous['formal']:
        raise ValueError('An own-variant formal parent is required')
    if payload['resume']['phase_key'] != 'H5' or payload['resume']['pending']:
        raise ValueError('Require a finished H5 effective batch')
    if payload['resume']['phase_updates'] != {'grounding':5000,'H1':100,'H5':100,'H10':0}:
        raise ValueError('Require exact completed predecessor update budgets')
    folder = args.phase_ready.parent/'parents'/args.role
    folder.mkdir(parents=True, exist_ok=True)
    parent_sha = sha(args.parent)
    snapshot = folder/'H5-complete.pt'
    if not snapshot.exists():
        try:
            os.link(args.parent, snapshot)
        except OSError:
            shutil.copy2(args.parent, snapshot)
    if sha(snapshot) != parent_sha:
        raise ValueError('Frozen H5 checkpoint differs from the actual completed parent')
    expected = phase['expected_new_protocol']
    old = {key:previous[key] for key in ['architecture','model_source','model_source_manifest_sha256',
           'runtime_manifest_sha256','training_recipe_sha256','full_source_sha256','dataset_manifest_sha256',
           'weak_image_label_manifest_sha256','quality_sha256','event_manifest_sha256',
           'reward_sidecar_manifest_sha256','campaign_manifest_hashes']}
    value = dict(schema='qawm-matched-expanded-H10-parent-v1', role=args.role,
        parent=dict(path=str(args.parent.resolve()),sha256=parent_sha,immutable_snapshot=str(snapshot)),
        allowed_binding_changes=['full_source_sha256','dataset_manifest_sha256','weak_image_label_manifest_sha256',
            'quality_sha256','event_manifest_sha256','reward_sidecar_manifest_sha256','campaign_manifest_hashes'],
        expected_old_protocol=old, expected_new_protocol=expected,
        frozen_phase_ready_sha256=sha(args.phase_ready),optimizer_reset=False)
    output = folder/'RESUME_AMENDMENT.json'
    if output.exists() and json.loads(output.read_text()) != value:
        raise ValueError('An existing phase-parent contract cannot be overwritten')
    output.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps(dict(role=args.role,parent_sha256=parent_sha,contract=str(output))))


if __name__ == '__main__':
    main()
