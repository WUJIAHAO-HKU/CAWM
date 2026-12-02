"""Declared illustrative search configuration, using only current and past jaw motion."""
import json,numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent;C=D/'native-r1'
r=[json.loads(l) for l in (C/'trace.jsonl').read_text().splitlines()];assert len(r)==4662
s=[];cfg=('FP16',8,16)
with (D/'mounts.dat').open('w') as f:
 print(*json.loads((C/'binding.json').read_text())['initial_um'],file=f)
 for i,row in enumerate(r):
  mounts=np.array(row['mount_um']);last=np.array(r[max(0,i-12)]['mount_um'])
  old=np.array(r[max(0,i-24)]['mount_um'])
  v=(mounts-last)*10;dv=(mounts-2*last+old)*10
  motion=float(np.linalg.norm(v,axis=1).mean());variation=float(np.linalg.norm(dv,axis=1).mean())
  if i%12==0:
   cfg=('FP16',10,16) if motion>20 or variation>8 else ('FP16',8,16) if motion>3 or variation>2 else ('W8A8',8,8)
  profile,h,k=cfg
  anchor=(i==0 or (i+1)%72==0 or any(abs(row['t']-x)<.001 for x in (25.05,28.05,31.35,32.55)))
  s.append(dict(t=row['t'],K=k,H=h,profile=profile,speed=motion,variation=variation,anchor=anchor))
  print(row['t'],k if anchor else 0,h,*mounts.ravel(),*row['y'][:3],file=f)
(D/'schedule.json').write_text(json.dumps(s))
