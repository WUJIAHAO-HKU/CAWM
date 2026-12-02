import sys,json
from pathlib import Path
import numpy as np
C=Path(__file__).parent/sys.argv[1]
groups={}
for line in (C/'physics_ticks.jsonl').open():
 r=json.loads(line);groups.setdefault(r['stage'],[]).append(r)
goal=np.array(json.loads((C/'SCENE.json').read_text())['goal_center_m'])*1e6
print('goal',goal.tolist())
for st,rr in groups.items():
 p=np.array([r['position_m'] for r in rr])*1e6
 strains=[v['shear_m']*1e6 for r in rr for v in r['bond_strain'] if v]
 print(st,'t',round(rr[0]['time_s'],3),round(rr[-1]['time_s'],3),'start',np.round(p[0]-goal,3).tolist(),'end',np.round(p[-1]-goal,3).tolist(),'maxshear',round(max(strains,default=0),3),'tip',np.round(np.array(rr[-1]['tips'])*1e6,2).tolist())
