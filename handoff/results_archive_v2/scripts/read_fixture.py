"""Minimal data-loader example with an explicit synthetic guard."""
from pathlib import Path
import argparse,json,h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('episode',type=Path);p.add_argument('--step',type=int,default=65);a=p.parse_args()
m=json.loads((a.episode/'manifest.json').read_text());assert m['data_origin']=='synthetic'
steps=[json.loads(x) for x in (a.episode/'controls.jsonl').read_text().splitlines()];s=steps[a.step]
with h5py.File(a.episode/'streams.h5') as f:
    record=dict(data_origin='synthetic',time_s=float(f['observation/time_s'][a.step]),rgb_shape=list(f['observation/rgb'][a.step].shape),
        cube_estimate_um=(f['belief/state'][a.step,:3]*1e6).tolist(),contact_scores=f['belief/events'][a.step,:,0].tolist(),
        physical_force_nN=(f['physics/contact_force_N'][a.step*60]*1e9).tolist())
with h5py.File(a.episode/s['plan_file']) as f:
    record.update(H=s['H'],K=s['K'],I=s['I'],precision_label=s['actual_backend_precision'],candidate_shape=list(f['actions'].shape),
        best_indices=f['best_sample_index'][:].tolist(),returned_first_action=f['returned_sequence'][0].tolist())
print(json.dumps(record,indent=2))
