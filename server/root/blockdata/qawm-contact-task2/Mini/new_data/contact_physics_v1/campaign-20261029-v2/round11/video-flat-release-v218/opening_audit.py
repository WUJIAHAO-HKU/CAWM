from pathlib import Path
import json,sys,numpy as np
C=Path(sys.argv[1]);rows=[]
with (C/'physics_ticks.jsonl').open() as f:
 for line in f:
  try:r=json.loads(line)
  except json.JSONDecodeError:continue
  if r['stage']=='OPENING STILL ADHERES':rows.append(r)
assert len(rows)>1
start=np.asarray(rows[0]['tips']);end=np.asarray(rows[-1]['tips'])
axis=start[1]-start[0];axis/=np.linalg.norm(axis)
delta=(end-start)*1e6;signed=delta@axis
mid=(end.mean(0)-start.mean(0))*1e6
result=dict(start_s=rows[0]['time_s'],end_s=rows[-1]['time_s'],
 left_tip_delta_um=delta[0].tolist(),right_tip_delta_um=delta[1].tolist(),
 left_opening_axis_displacement_um=float(signed[0]),right_opening_axis_displacement_um=float(signed[1]),
 midpoint_translation_um=mid.tolist(),midpoint_translation_norm_um=float(np.linalg.norm(mid)),
 both_move_outward=bool(signed[0]<-3 and signed[1]>3),
 approximately_symmetric=bool(signed[0]<-3 and signed[1]>3 and np.linalg.norm(mid)<1))
(C/'OPENING_AUDIT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
