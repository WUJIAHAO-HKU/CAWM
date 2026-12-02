"""Encode distinct physical RGB samples; no temporal interpolation."""
from pathlib import Path
import sys,json,cv2,numpy as np
from render_substeps import Encoder

C=Path(sys.argv[1]);r=json.loads((C/'RESULT.json').read_text());assert r['passed']
cv2.setNumThreads(1)
rows=[json.loads(x) for x in (C/'timeline.jsonl').read_text().splitlines()]
assert len({x['time_s'] for x in rows})==len(rows)
assert np.allclose(np.diff([x['time_s'] for x in rows]),1/120)
w=Encoder(C/'short_60fps.mp4',60,(1024,576))
stages=list(dict.fromkeys(x['stage'] for x in rows))
selected={next(i for i,x in enumerate(rows) if x['stage']==s) for s in stages}
selected.add(len(rows)-1)
tiles=[]
for i,x in enumerate(rows):
 if i%2 and i not in selected:continue
 frames=[cv2.imread(str(C/'frames'/f'{x["frame"]:06d}_{v}.jpg')) for v in ['fixed_detail','wrist']]
 assert all(z is not None for z in frames)
 im=np.full((576,1024,3),25,np.uint8);im[:512]=np.hstack(frames)
 cv2.putText(im,'SCRIPTED PHYSICS / FLAT PLATFORM / NOT MODEL RESULTS',(10,535),cv2.FONT_HERSHEY_SIMPLEX,.48,(80,205,245),1,cv2.LINE_AA)
 cv2.putText(im,f'{x["time_s"]:.3f}s | {x["stage"]}',(10,560),cv2.FONT_HERSHEY_SIMPLEX,.48,(235,235,235),1,cv2.LINE_AA)
 if i%2==0:w.write(im)
 if i in selected:tiles.append(cv2.resize(im,(512,288)))
w.release()
sheet=np.full((((len(tiles)+1)//2)*288,1024,3),245,np.uint8)
for i,z in enumerate(tiles):sheet[(i//2)*288:(i//2+1)*288,(i%2)*512:(i%2+1)*512]=z
cv2.imwrite(str(C/'short_contactsheet.jpg'),sheet)
(C/'SHORT_VIDEO.json').write_text(json.dumps(dict(fps=60,frames=(len(rows)+1)//2,source_Hz=120,
    interpolated=False,repeated_frames_added=False,full_task=False,result=r),indent=2))
print('SHORT_VIDEO_READY',C,flush=True)
