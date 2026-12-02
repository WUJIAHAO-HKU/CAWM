from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent.parent
c=json.loads((R/'task2-baseline-sticky-v1/CONDITION.json').read_text())
p=json.loads(Path(c['nominal_plan']).read_text())
cad=json.loads(Path(p['declared_robot_CAD']['path']).read_text())
print(json.dumps(cad['needle_metadata'],indent=2))
for row in cad['colliders']:
 v=np.array(row['local_vertices_m'])*1e6
 print(row['collider_path'],v.min(0),v.max(0))
