"""Explain a rejected execution comparison using saved CPU predictions."""
from pathlib import Path
import json,torch
ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
a=torch.load(ROOT/'reference/predictions.pt',map_location='cpu',weights_only=True)
b=torch.load(ROOT/'candidate/predictions.pt',map_location='cpu',weights_only=True)
rows=[]
for i,(left,right) in enumerate(zip(a['predictions'],b['predictions'])):
    rows.append(dict(call=i,bank_actions_identical=torch.equal(left['actions'],right['actions']),
        action_delta=float((left['actions']-right['actions']).abs().max()),
        per_offset_max_position_error_um=((left['object_position_m']-right['object_position_m']).norm(dim=-1).amax(0)*1e6).tolist(),
        per_offset_max_tip_error_um=((left['finger_tip_m']-right['finger_tip_m']).norm(dim=-1).amax((0,2))*1e6).tolist(),
        both_physical_flags=left['step_validity'].tolist()==right['step_validity'].tolist()))
result=dict(phase='rejected_fusion_drift_inspected',rows=rows,
    physical_tolerances_or_old_admission_changed=False,live_native_kernel_changed=False)
(ROOT/'PREDICTION_DRIFT_DIAGNOSIS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
