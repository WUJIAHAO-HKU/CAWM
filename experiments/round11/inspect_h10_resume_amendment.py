"""Admit one matched H5->H10 data/numerical-likelihood phase transition."""
from pathlib import Path
import hashlib
import json


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(path, payload, resume_path, protocol, stable_keys, phase_key):
    contract = json.loads(Path(path).read_text())
    previous = payload['training_protocol']
    parent = contract['parent']
    if phase_key != 'H10' or payload['resume']['phase_key'] != 'H5':
        raise ValueError('Only the completed H5 to H10 transition is admitted')
    if contract['schema'] != 'qawm-matched-expanded-H10-parent-v1':
        raise ValueError('Unexpected H10 parent contract')
    if str(Path(resume_path).resolve()) != parent['path'] or sha(resume_path) != parent['sha256']:
        raise ValueError('H10 parent path/hash differs from the completed own checkpoint')
    counts = payload['resume']['phase_updates']
    if counts != {'grounding':5000, 'H1':100, 'H5':100, 'H10':0} or payload['resume']['pending']:
        raise ValueError('Require all committed predecessor budgets and no pending effective batch')
    if previous['variant_id'] != protocol['variant_id'] or previous['seed'] != protocol['seed']:
        raise ValueError('Own variant and seed must continue')
    if protocol['seed'] != 0 or protocol['variant_id'] != contract['role']:
        raise ValueError('Unexpected role/seed for the registered phase parent')
    allowed = {'full_source_sha256', 'dataset_manifest_sha256', 'weak_image_label_manifest_sha256',
               'quality_sha256', 'event_manifest_sha256', 'reward_sidecar_manifest_sha256',
               'campaign_manifest_hashes'}
    if set(contract['allowed_binding_changes']) != allowed:
        raise ValueError('Unrecognized additional amendment permission')
    for key in stable_keys:
        if previous[key] != protocol[key] and key not in allowed:
            raise ValueError('Neural architecture, physical runtime or training recipe changed: '+key)
    for key, value in contract['expected_new_protocol'].items():
        if protocol.get(key) != value:
            raise ValueError('H10 protocol differs from frozen phase: '+key)
    for key, value in contract['expected_old_protocol'].items():
        if previous.get(key) != value:
            raise ValueError('H5 protocol differs from registered predecessor: '+key)
    if previous['effective_batch'] != protocol['effective_batch'] or protocol['effective_batch'] != 4:
        raise ValueError('The full effective B4 recipe must remain unchanged')
    if previous['physical_microbatch'] != protocol['physical_microbatch'] or protocol['physical_microbatch'] != 4:
        raise ValueError('No hidden physical microbatch reduction')
    if set(protocol['full_source_files']) != {'train_full_joint.py','h10_resume_amendment.py'}:
        raise ValueError('Unexpected H10 entry source members')
    return dict(contract=str(Path(path).resolve()), contract_sha256=sha(path),
                parent_checkpoint=parent, retained_actual_updates=counts,
                retained_optimizer_sampler_RNG=True,
                phase='Matched expanded RGB replay and stable any-finger likelihood at H10',
                neural_model_source_unchanged=True, original_recordings_unchanged=True)
