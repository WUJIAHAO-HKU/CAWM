"""Validate complete video decoding and the camera / physical registration."""
from pathlib import Path
import cv2,numpy as np,json,hashlib,sys
C=Path(sys.argv[1]);bound=json.loads((C/'binding.json').read_text());origin=np.array(bound['origin_m'])
rows=[json.loads(l) for l in (C/'trace.jsonl').read_text().splitlines()]
assert [r['i'] for r in rows]==list(range(3108))
times=np.array([r['t'] for r in rows]);assert np.allclose(np.diff(times),1/120)
Y=np.array([r['y'] for r in rows])
poses=np.array([r['T'] for r in rows])
fixed_change=float(np.max(abs(poses[:,0]-poses[0,0])))
wrist_motion=float(np.ptp(poses[:,1,:3,3],axis=0).max()*1e6)
assert fixed_change<2e-6 and wrist_motion>100
def project(r,j,world):
    T=np.array(r['T'][j]);K=np.array(r['K'][j]);uv=K@T[:3,:3].T@(world-T[:3,3]);return uv[:2]/uv[2]
manifest=json.loads((C/'exports.json').read_text());proof={}
for name,rate,n in [('full_dual_rgb.mp4',60,1554),('release_dual_rgb_4x.mp4',30,1141)]:
    assert hashlib.sha256((C/name).read_bytes()).hexdigest()==manifest['sha256'][name]
    cap=cv2.VideoCapture(str(C/name));assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==rate
    i=0
    while True:
        ok,im=cap.read()
        if not ok:break
        assert im.shape==(624,1024,3);i+=1
    cap.release();assert i==n;proof[name]=dict(fps=rate,decoded=i)
cap=cv2.VideoCapture(str(C/'full_dual_rgb.mp4'))
sheet=np.full((4*268,2*512,3),(32,30,28),np.uint8)
registration=[]
for i,t in enumerate([1.,11.35,15.,16.7,18.68,20.15,21.73,25.7]):
    cap.set(cv2.CAP_PROP_POS_MSEC,(t-.00833)*1000)
    ok,im=cap.read();assert ok;tile=cv2.resize(im[:512],(512,256))
    x=i%2*512;y=i//2*268;sheet[y:y+256,x:x+512]=tile
    cv2.putText(sheet,f'{t:.2f} s',(x+4,y+267),cv2.FONT_HERSHEY_SIMPLEX,.35,(235,235,235),1,cv2.LINE_AA)
    # Independent RGB sanity check: the projected cube centre should be
    # on or near a gold rendered cube pixel in the overhead/wrist view.
    r=rows[round(t*120)-1];uv=project(r,1,origin+np.array(r['y'][:3])*1e-6)
    if 5<min(uv) and max(uv)<506:
        a,b=np.rint(uv).astype(int)
        crop=im[b-4:b+5,512+a-4:512+a+5].astype(float)
        gold=np.mean((crop[:,:,2]>crop[:,:,0]+12)&(crop[:,:,1]>crop[:,:,0]+8))
        registration.append(dict(t=t,projected_pixel=uv.tolist(),gold_fraction=float(gold)))
cap.release();(C/'keyframes.jpg').write_bytes(cv2.imencode('.jpg',sheet)[1].tobytes())
if registration:assert sum(r['gold_fraction']>.4 for r in registration)>=4,registration
proof.update(fixed_pose_change=fixed_change,wrist_translation_range_um=wrist_motion,registration_samples=registration,
             material_point_delta_um=float(Y[round(18.7*120)-1,26]-Y[round(16.7*120)-1,26]),
             edges=dict(actual_last_drop_s=float(Y[-1,28]),withdraw_start_s=20.9))
(C/'video_QA.json').write_text(json.dumps(proof,indent=2));print(json.dumps(proof,indent=2))
