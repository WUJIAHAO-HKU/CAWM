"""Use only newly recorded Isaac frames. Overlay the projected material point on the slow clip."""
from pathlib import Path
import json,sys,hashlib,subprocess
import cv2,numpy as np,imageio_ffmpeg
C=Path(sys.argv[1]).resolve()
res=json.loads((C/'result.json').read_text());assert res['passed'],res
binding=json.loads((C/'binding.json').read_text());origin=np.array(binding['origin_m'])
rows=[json.loads(l) for l in (C/'trace.jsonl').read_text().splitlines()]
times=np.array([r['t'] for r in rows]);assert len(times)==4662 and np.allclose(np.diff(times),1/120)
def writer(name,rate):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y',
        '-f','rawvideo','-pix_fmt','bgr24','-s','1024x624','-r',str(rate),'-i','-','-an',
        '-c:v','libx264','-preset','fast','-crf','17','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(C/name)],stdin=subprocess.PIPE)
normal=writer('full_dual_rgb.mp4',60);slow=writer('release_dual_rgb_4x.mp4',30)
def label(im,text,x,y,scale=.51,colour=(238,236,231)):
    cv2.putText(im,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,colour,1,cv2.LINE_AA)
def stage(t):
    for end,phrase in [(6.7,'Approach'),(11.4,'Grasp and lift'),(15.1,'Transport'),(16.7,'Lower to platform'),
                        (18.7,'Both jaws open'),(19,'Probe'),(20.9,'Forward / downward pass'),(22.6,'Withdraw'),(26,'Stable observation')]:
        if t/1.5<=end:return phrase
marker=json.loads((C/'marker.json').read_text())
touch=res['edge_placement']['first_placement']['t']
first=next(i for i,r in enumerate(rows) if r['t']>=touch)
xy=np.array([r['y'][:2] for r in rows])-marker['center_um']
def overhead(im,i):
    # Inset uses the same 2D target coordinates as the distance readout.
    cx,cy=951,549
    scale=1.03
    p=np.stack([cx+scale*xy[:,0],cy-scale*xy[:,1]],1)
    q=np.rint(p).astype(np.int32)
    size=round(scale*marker['inner_half_span_um'])
    cv2.rectangle(im,(875,513),(1023,622),(40,38,32),-1)
    cv2.rectangle(im,(cx-size,cy-size),(cx+size,cy+size),(195,198,73),1,cv2.LINE_AA)
    cv2.polylines(im,[q[first:i+1]],False,(177,148,107),1,cv2.LINE_AA)
    cv2.circle(im,tuple(q[first]),4,(235,231,217),1,cv2.LINE_AA)
    cv2.circle(im,tuple(q[i]),3,(52,180,245),-1,cv2.LINE_AA)
    label(im,'Target / top view',886,600,.41)
def base(row):
    photos=[cv2.imread(str(C/'frames'/f"{row['i']:04d}_{view}.jpg")) for view in ['fixed_detail','wrist']]
    assert all(p is not None for p in photos)
    im=np.full((624,1024,3),(33,30,28),np.uint8);im[:512]=np.hstack(photos)
    for x,title in [(10,'FIXED CAMERA'),(522,'WRIST CAMERA')]:
        cv2.rectangle(im,(x,10),(x+161,36),(36,33,30),-1);label(im,title,x+8,29)
    y=row['y'];t=row['t'];label(im,f'{t:05.2f} s    {stage(t)}',14,543,.74,(166,221,217))
    if t>=res['edge_placement']['first_placement']['t']:
        inset=marker['inner_half_span_um']-max(abs(np.array(y[:2])-marker['center_um']))
        label(im,f'Cube center: {inset:.1f} um inside target edge  |  Physics trace  |  Scripted demo',14,573,.52)
    else:
        label(im,'Isaac Sim RGB  |  Live local dispersion solver  |  Scripted demonstration',14,573,.52)
    if t>=touch: overhead(im,row['i'])
    return im
def point(im,row):
    y=row['y']
    if not y[29]:return
    p=origin+np.array(y[25:28])*1e-6
    for j in range(2):
        T=np.array(row['T'][j]);K=np.array(row['K'][j]);camera=T[:3,:3].T@(p-T[:3,3])
        if camera[2]<=0:continue
        uv=(K@camera);u,v=np.round(uv[:2]/uv[2]).astype(int)
        if 8<u<504 and 8<v<504:
            cv2.circle(im,(u+512*j,v),6,(229,100,226),2,cv2.LINE_AA)
cv2.setNumThreads(1);counts=[0,0]
for row in rows:
    i,t=row['i'],row['t'];release=t>=16.4*1.5
    if i%2!=0 and not release:continue
    im=base(row);y=row['y']
    if i%2==0:
        realtime=im.copy();label(realtime,'1x playback   /   60 fps   /   original camera pixels',14,603,.51)
        normal.stdin.write(realtime.tobytes());counts[0]+=1
    if release:
        point(im,row)
        label(im,f"0.25x   |   Ring: initial contact point (projection)   |   Right attraction: {y[20]:.2f} nN   |   Support: {y[23]:.1f} nN",14,605,.49)
        slow.stdin.write(im.tobytes());counts[1]+=1
for w in (normal,slow):
    w.stdin.close();assert w.wait()==0
receipt=dict(frames=counts,sha256={f:hashlib.sha256((C/f).read_bytes()).hexdigest() for f in ['full_dual_rgb.mp4','release_dual_rgb_4x.mp4']})
(C/'exports.json').write_text(json.dumps(receipt,indent=2))
print(receipt)
