"""Illustrative precision request; search effort actually used in the local simulator."""
from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent;C=Path('/root/blockdata/qawm-video-v220/native-r1')
rows=[json.loads(x) for x in (C/'trace.jsonl').read_text().splitlines()]
b=[json.loads(x) for x in (D/'original-observer.jsonl').read_text().splitlines()];assert len(b)==259
schedule=[];f=(D/'mounts.dat').open('w')
print(*json.loads((C/'binding.json').read_text())['initial_um'],file=f)
prev=None
for i,r in enumerate(rows):
 j=max(0,(i+1)//12-1);m=b[j];p=np.clip(np.array(m['events'])[:,0],1e-6,1-1e-6)
 entropy=float(np.mean(-(p*np.log2(p)+(1-p)*np.log2(1-p))))
 active=np.array(r['mount_um'])
 past=np.array(rows[max(0,i-12)]['mount_um']);speed=float(np.linalg.norm(active-past,axis=1).mean()*10)
 variation=0 if j==0 else float(np.abs(p-np.array(b[j-1]['events'])[:,0]).max())
 uncertainty=1. if not all(m['valid']) else 0.
 # Explicit illustrative policy; these are requested resource profiles,
 # never represented as a measured trained allocator or executed QAT kernels.
 risk=min(1.,.48*entropy+.28*uncertainty+.17*min(1,speed/45)+.45*min(1,variation*4))
 if j==0 and i<11:risk=.5
 if prev is None or (i+1)%12==0:
  prev=('W8A8',3,8) if risk<.24 else ('FP16',5,8) if risk<.47 else ('FP16',5,16)
 prof,h,k=prev
 anchor=(i+1)%60==0 or i==0 or abs(r['t']-18.7)<.001
 schedule.append(dict(i=i,t=r['t'],profile=prof,H=h,K=k,risk=risk,entropy=entropy,speed_um_s=speed,change=variation,ready=all(m['valid']),anchor=anchor))
 print(r['t'],k if anchor else 0,h,*active.ravel(),*r['y'][:3],file=f)
f.close();(D/'schedule.json').write_text(json.dumps(schedule))
