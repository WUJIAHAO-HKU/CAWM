"""Slow motion of the observed release only; no generated model overlays."""
from pathlib import Path
import json,sys,hashlib,cv2,numpy as np
from render_substeps import Encoder
C=Path(sys.argv[1]);rows=[json.loads(x) for x in (C/'timeline.jsonl').read_text().splitlines()]
assert json.loads((C/'RESULT.json').read_text())['passed']
assert json.loads((C/'OPENING_AUDIT.json').read_text())['approximately_symmetric']
start=next(r['time_s'] for r in rows if r['stage']=='OPENING STILL ADHERES')-.3
rows=[r for r in rows if r['time_s']>=start];times=[r['time_s'] for r in rows]
assert np.allclose(np.diff(times),1/120)
dest=C/'release_closeup_4x.mp4';w=Encoder(dest,30,(1024,592));cv2.setNumThreads(1)
for row in rows:
 i=row['frame'];views=[cv2.imread(str(C/'frames'/f'{i:06d}_{v}.jpg')) for v in ['fixed_detail','wrist']]
 im=np.full((592,1024,3),(28,32,37),np.uint8);im[:512]=np.hstack(views)
 for x,label in [(10,'FIXED VIEW'),(522,'WRIST VIEW')]:
  cv2.rectangle(im,(x,8),(x+132,34),(28,32,37),-1)
  cv2.putText(im,label,(x+6,27),cv2.FONT_HERSHEY_SIMPLEX,.47,(243,238,225),1,cv2.LINE_AA)
 attached=any(b['active'] for b in row['bonds'])
 for y,label,color in [(535,'SCRIPTED PHYSICS  /  FLAT PLATFORM  /  NOT MODEL RESULTS',(105,205,236)),
  (558,f"t = {row['time_s']:.3f} s   |   {row['stage']}   |   RIGHT BOND: {'ATTACHED' if attached else 'DETACHED'}",(245,242,238)),
  (581,'0.25x playback   /   120 Hz native dual RGB   /   measured bond state',(163,185,184))]:
  cv2.putText(im,label,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
 w.write(im)
w.release()
(C/'CLOSEUP_MANIFEST.json').write_text(json.dumps(dict(source='Native RGB and simulated right-pad bond state; scripted physics',
 first_t_s=times[0],last_t_s=times[-1],frames=len(times),fps=30,input_Hz=120,repeated_frames_added=False,
 file=dest.name,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()),indent=2))
