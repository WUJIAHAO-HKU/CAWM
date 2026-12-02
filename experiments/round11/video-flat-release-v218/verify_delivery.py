from pathlib import Path
import sys,json,cv2,numpy as np
D=Path(__file__).resolve().parent;O=D/(sys.argv[1]+'-videos')
m=json.loads((O/'VIDEO_MANIFEST.json').read_text());n=m['unique_RGB_samples'];checks=[]
for item in m['files']:
 p=O/item['name'];c=cv2.VideoCapture(str(p));assert c.isOpened(),p
 fps=c.get(cv2.CAP_PROP_FPS);expected=60 if p.name.startswith('00_') else 30
 count=int(c.get(cv2.CAP_PROP_FRAME_COUNT));assert fps==expected;assert count==((n+1)//2 if expected==60 else n),(p,count,n)
 decoded=0
 while True:
  ok,f=c.read()
  if not ok:break
  decoded+=1
 c.release();assert decoded==count
 checks.append(dict(file=p.name,fps=fps,frames=count,decoded=decoded,duration_s=count/fps))
print(json.dumps(checks,indent=2),flush=True)
(O/'LOCAL_VIDEO_QA.json').write_text(json.dumps(checks,indent=2))
a=json.loads((O/'MOTION_AUDIT.json').read_text());events=[e for e in a['bond_events'] if any(b['broken'] for b in e['after'])];assert events
when=events[0]['time_s'];c=cv2.VideoCapture(str(O/'00_physics_realtime.mp4'))
times=[max(0,when-m.get('first_RGB_time_s',0)-.12+i*.02) for i in range(12)]
sheet=np.full((4*295,3*512,3),245,np.uint8)
for i,t in enumerate(times):
 c.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,f=c.read();assert ok
 tile=cv2.resize(f,(512,280));x=i%3*512;y=i//3*295;sheet[y:y+280,x:x+512]=tile
 cv2.putText(sheet,f't = {t:.3f}s',(x+8,y+292),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,0,0),1,cv2.LINE_AA)
c.release();(O/'release_continuity_qa.jpg').write_bytes(cv2.imencode('.jpg',sheet)[1].tobytes())
starts=m['stage_start_times_s'];duration=m['result']['simulated_seconds']
samples=[('START',0),('LIFT',starts['TRANSPORT TO TARGET']-.1),
         ('TRANSPORT',(starts['TRANSPORT TO TARGET']+starts['LOWER ON TARGET'])/2),
         ('AT TARGET',starts['OPENING STILL ADHERES']),
         ('OPEN / BOND RETAINED',starts['SUPPORTED RELEASE']-.1),
         ('BOND BROKEN',when+.1),('WITHDRAWN',starts['STABLE OBSERVATION']),
         ('STABLE END',duration-.05)]
sheet=np.full((4*308,2*512,3),245,np.uint8)
c=cv2.VideoCapture(str(O/'00_physics_realtime.mp4'))
for i,(label,t) in enumerate(samples):
 c.set(cv2.CAP_PROP_POS_MSEC,max(0,t-m.get('first_RGB_time_s',0))*1000);ok,f=c.read();assert ok
 tile=cv2.resize(f,(512,280));x=i%2*512;y=i//2*308;sheet[y:y+280,x:x+512]=tile
 cv2.putText(sheet,f'{label} / {t:.2f}s',(x+8,y+301),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA)
c.release();(O/'full_task_contactsheet.jpg').write_bytes(cv2.imencode('.jpg',sheet)[1].tobytes())
