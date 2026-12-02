"""Actual deployment entry: shared QAT weights + trained utility + MPPI."""
import json
from pathlib import Path
import torch
from prepare import D
from qualify_export import create_policy
from learned_allocator import LearnedAllocator, install


def make_policy(*, deadline_seconds=1800., memory_bytes=23*2**30):
    receipt=json.loads((D/'EXPORT_RECEIPT.json').read_text())
    if not receipt['full_physics_rollout_qualified']:
        raise ValueError('Unqualified complete QAT rollout')
    if not (D/'utility.pt').is_file():
        raise RuntimeError('Learned utility weights are not trained yet; no rule fallback')
    policy, executor, actual=create_policy()
    if actual['checkpoint_sha256']!=receipt['checkpoint_sha256'] or actual['source_sha256']!=receipt['source_sha256']:
        raise ValueError('Export qualification belongs to another executable')
    allocator=LearnedAllocator(D/'utility.pt',qat_sha256=actual['checkpoint_sha256'],device='cuda:0')
    if torch.cuda.get_device_name(0)!='NVIDIA GeForce RTX 4090 D':
        # The catalogue comes from this EB GPU; moving hosts requires profiling.
        raise ValueError('Measured cost catalogue must be reprofiled for this GPU')
    policy.learned_budget_receipt=install(policy,executor,allocator,
        deadline_seconds=deadline_seconds,memory_bytes=memory_bytes)
    return policy
