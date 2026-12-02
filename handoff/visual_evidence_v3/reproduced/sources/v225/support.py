from pathlib import Path
import json,torch,numpy as np
V=Path('/root/blockdata/qawm-video-v222')
b={round(x['t']*10):x for x in map(json.loads,(V/'belief.jsonl').read_text().splitlines())}
f=next(Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/jobs/M0-frozen-current-v213-final_test-H10').glob('checkpoint.pt'))
cfg=torch.load(f,map_location='cpu',weights_only=True)['config']
out=[]
for i in (5,20,50,80,120,250):
    s=torch.load(V/'snapshots'/f'b-{i:03d}.pt',map_location='cpu',weights_only=False)['fields']
    p=s['physical']['fields'];w,x,y,z=p['object_quaternion_wxyz'][0];bottom_extent=cfg['cube_half_side_m']*(abs(2*(x*z-y*w))+abs(2*(y*z+x*w))+abs(1-2*(x*x+y*y)))
    out.append(dict(t=i/10,confidence=float(s['object_confidence'].flatten()[0]),valid=b[i]['valid'][0],
        centroid_z_um=float(p['object_position_m'][0,2]*1e6),estimated_oriented_bottom_gap_um=float((p['object_position_m'][0,2]-p['support_plane_z_m'].flatten()[0]-bottom_extent)*1e6),
        gate_scale_um=cfg['contact_gate_m']*1e6,event=b[i]['events'][2][0],contact=b[i]['contact'][2]))
Path('support.json').write_text(json.dumps(out,indent=2));print(out)
