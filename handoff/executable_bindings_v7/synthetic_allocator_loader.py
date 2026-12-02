"""Synthetic-only artifact loader; does not weaken the production loader guard."""
from pathlib import Path
import hashlib,torch
from learned_allocator import LearnedAllocator,UtilityRegressor,FEATURE_NAMES
class SyntheticExecutionAllocator(LearnedAllocator):
    def __init__(self,artifact,*,qat_sha256,device='cpu'):
        p=Path(artifact);a=torch.load(p,map_location=device,weights_only=False)
        if a.get('data_origin')!='synthetic_component_execution' or a.get('label_source')!='synthetic_transition_execution_return':raise ValueError('Synthetic fixture artifact required')
        if a['qat_sha256']!=qat_sha256 or a['feature_names']!=list(FEATURE_NAMES) or a['optimizer_updates']<1:raise ValueError('Binding mismatch')
        if set(a['fit_groups'])&set(a['validation_groups']):raise ValueError('Split leakage')
        for c in a['catalogue']:
            if c['measurements']<1 or c['remaining_p95_seconds']<=0 or c['peak_resident_bytes']<=0:raise ValueError('Missing bounded probe measurements')
        self.model=UtilityRegressor().to(device);self.model.load_state_dict(a['state_dict'],strict=True)
        self.model.eval().requires_grad_(False);self.catalogue=a['catalogue'];self.payload=a;self.sha256=hashlib.sha256(p.read_bytes()).hexdigest()
