import json,sys
from pathlib import Path
p=Path('/root/blockdata/qawm-video-v217')/sys.argv[1]/'physics_ticks.jsonl'
from collections import deque
for l in deque(p.open(),maxlen=8):
 r=json.loads(l)
 print(json.dumps({k:r.get(k) for k in ['tick','position_m','tips','action','commanded_arm_joints','actual_joint_position','actual_joint_velocity']}))
