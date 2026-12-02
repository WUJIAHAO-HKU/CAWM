import json,sys,numpy as np
from pathlib import Path
p=Path('/root/blockdata/qawm-video-v217/dense-r8/physics_ticks.jsonl')
for line in p.open():
 r=json.loads(line)
 if r['tick'] in [60000,70000,78000,82000,83000,83500,83540,83550,83555,83560,83561,83562,83563,83564,83565]:
  print(json.dumps({k:r[k] for k in ['tick','stage','position_m','velocity_m_s','tips','support_gap_m','bonds','adhesion','contacts']}))
