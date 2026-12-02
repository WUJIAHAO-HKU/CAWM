from pathlib import Path
import sys,json,numpy as np
C=Path(sys.argv[1]);rows=[]
for line in (C/'physics_ticks.jsonl').read_text().splitlines():
    try:rows.append(json.loads(line))
    except json.JSONDecodeError:pass
p=np.array([r['kinematic_tool_poses_stage'] for r in rows])[:,:,:3]*.001
v=np.array([r['kinematic_tool_velocities_stage'] for r in rows])[:,:,:3]*.001
dt=1/json.loads((C/'DISCLOSURE.json').read_text())['physics_hz']
residual=np.linalg.norm(np.diff(p,axis=0)-v[1:]*dt,axis=-1)
print(json.dumps(dict(ticks=len(rows),max_target_speed_um_s=float(np.linalg.norm(v,axis=-1).max()*1e6),
    max_position_velocity_residual_um=float(residual.max()*1e6),
    max_tool_visual_offset_um=max(r['tool_visual_offset_m'] for r in rows)*1e6,
    last_stage=rows[-1]['stage']),indent=2))
