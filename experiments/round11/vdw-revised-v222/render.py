"""Three synchronized figures over the native 120 Hz dual-view RGB sequence."""
from pathlib import Path
import subprocess,sys,json,collections,hashlib
import numpy as np,cv2,imageio_ffmpeg
D=Path(__file__).resolve().parent;C=Path('/root/blockdata/qawm-video-v222/native-r1')
W,H=1600,900
BG=(31,25,21);PANEL=(48,39,32);TXT=(241,242,232);MUTED=(169,163,146);TEAL=(182,218,65)
GOLD=(76,194,247);CORAL=(119,113,243);BLUE=(231,169,106)
rows=[json.loads(s) for s in (C/'trace.jsonl').read_text().splitlines()];times=np.array([r['t'] for r in rows])
beliefs=[json.loads(l) for l in (D/'original-observer.jsonl').read_text().splitlines()]
bt=np.array([b['t'] for b in beliefs]);assert len(beliefs)==259 and np.allclose(np.diff(bt),.1)
sch=json.loads((D/'schedule.json').read_text())
raw=[json.loads(l) for l in (D/'physics_branches.jsonl').read_text().splitlines()]
short=[a for a in raw if not a['long']];at=np.array([a['t'] for a in short]);long=next(a for a in raw if a['long'])
origin=np.array(json.loads((C/'binding.json').read_text())['origin_m'])
mrows=[json.loads(l) for l in (D/'m0_display.jsonl').read_text().splitlines()] if (D/'m0_display.jsonl').exists() else []
mrows=sorted(mrows,key=lambda a:a['t']);mt=np.array([a['t'] for a in mrows])
def text(im,s,x,y,size=.57,c=TXT,bold=1):
 cv2.putText(im,str(s),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,size,c,bold,cv2.LINE_AA)
def box(im,x,y,w,h):
 cv2.rectangle(im,(x,y),(x+w,y+h),PANEL,-1)
def stage(t):
 return next(n for end,n in [(6.7,'Approach'),(11.4,'Grasp / lift'),(15.1,'Transport'),(16.7,'Lower'),(18.7,'Symmetric opening'),(19.,'Probing lift'),(20.9,'Forward / downward pass'),(22.6,'Withdraw'),(26,'Stable observation')] if t<=end)
def uv(row,j,local):
 T=np.asarray(row['T'][j]);K=np.asarray(row['K'][j]);pts=origin+1e-6*np.asarray(local)
 cam=(pts-T[:3,3])@T[:3,:3];xy=cam@K.T
 return np.clip(np.rint(xy[...,:2]/np.maximum(xy[...,2:],1e-9)),-5000,5000).astype(np.int32)
def drawline(im,px,color,w=2):
 if len(px)>1:cv2.polylines(im,[np.asarray(px,dtype=np.int32)],False,color,w,cv2.LINE_AA)
def palette(x):
 c=np.array((220,143,87)) if x<0 else np.array((74,150,246));return tuple(int(z) for z in np.array((80,73,64))*(1-abs(x))+c*abs(x))
def cam_panels(im,row,views,painter):
 for j,photo in enumerate(views):
  x=20+j*790;y=97
  im[y:y+512,x:x+512]=photo;p=im[y:y+512,x:x+512]
  painter(p,j)
  xz=x+525;center=uv(row,j,row['y'][:3]);lo=np.clip(center-56,0,400)
  crop=p[lo[1]:lo[1]+112,lo[0]:lo[0]+112]
  im[180:395,xz:xz+215]=cv2.resize(crop,(215,215),interpolation=cv2.INTER_LINEAR)
  cv2.rectangle(im,(xz,180),(xz+214,394),TEAL,1);text(im,'CONTACT DETAIL',xz,418,.48,MUTED)
  text(im,['FIXED RGB','WRIST RGB'][j],x,84,.62,TEAL,2)
def panels(im):
 box(im,20,627,764,215);box(im,810,627,768,215)
def base(i,n):
 r=rows[i];im=np.full((H,W,3),BG,np.uint8)
 text(im,['QAWM-Contact  /  Visual history and contact graph','QAWM-Contact  /  Candidate trajectories','QAWM-Contact  /  Precision and search budget'][n],20,44,.97,TXT,2)
 text(im,f"{r['t']:05.2f} s   |   {stage(r['t'])}",1090,42,.62,GOLD)
 return im
def visual(i,b):
 r=rows[i];im=base(i,0);p=np.array(b['events'])[:,0] if b else np.zeros(3)
 y=np.array(r['y']);estimated=(np.array(b['position'])-origin)*1e6 if b and b['valid'][0] else None
 def painter(v,j):
  if estimated is None:return
  center=uv(r,j,estimated);tips=np.asarray(r['mount_um'])
  for k,dest in enumerate([tips[0],tips[1],[*estimated[:2],0]]):
   if p[k]>.05:drawline(v,uv(r,j,[estimated,dest]),(TEAL, CORAL,BLUE)[k],1+int(3*p[k]))
  cv2.circle(v,center,5,GOLD,2,cv2.LINE_AA)
 cam_panels(im,r,[photos[0].copy(),photos[1].copy()],painter);panels(im)
 text(im,'Measured right attraction',1335,464,.48,MUTED)
 text(im,f"{y[20]:.2f} nN",1335,501,.72,GOLD,2)
 text(im,'CONTACT GRAPH  /  learned edge probabilities',40,660,.66,TEAL,2)
 for k,(name,x) in enumerate(zip(['Left jaw','Right jaw','Platform'],[150,390,628])):
  color=(TEAL,CORAL,BLUE)[k];a=(x,735);cv2.line(im,(390,705),a,color,1+int(4*p[k]),cv2.LINE_AA);cv2.circle(im,a,7,color,-1,cv2.LINE_AA)
  text(im,name,x-34,771,.55);text(im,f'{p[k]:.3f}' if b else '--',x-27,796,.56,color)
 cv2.circle(im,(390,705),8,GOLD,-1);text(im,'Cube',409,707,.49,GOLD)
 text(im,'Events: contact head at the most recent 10 Hz observation',40,827,.47,MUTED)
 text(im,'GRU HISTORY  /  128 checkpoint activations',831,660,.66,TEAL,2)
 if b:
  arr=np.asarray(b['hidden']).reshape(8,16)
  for a in range(8):
   for k in range(16):
    x=832+k*43;y0=681+a*16;cv2.rectangle(im,(x,y0),(x+40,y0+13),palette(float(np.clip(arr[a,k],-1,1))),-1)
 text(im,'-1    blue                                  0                                  amber    +1',832,829,.49,MUTED)
 text(im,'Frozen M0 offline inference on both RGB views and reconstructed robot telemetry. Camera detail is a crop of the recorded scene.',20,878,.56,MUTED)
 return im
def rank(a):
 p=np.array(a['paths']);end=p[:,-1];dist=np.linalg.norm(end[:,:2],axis=1)
 if a['long']:return np.array([0 if x[7]>.01 and x[6]<.001 else 1 for x in end])*1000+dist
 if a['t']<6.7:return np.linalg.norm(end[:,3:6]-end[:,:3],axis=1)
 if a['t']<11.4:return -end[:,2]+.3*np.linalg.norm(end[:,3:6]-end[:,:3],axis=1)
 if a['t']<16.7:return dist+np.abs(end[:,2]-(55 if a['t']<15.1 else 25))*.3
 return dist+np.maximum(0,end[:,2]-25)+end[:,6]*.33
def futures(i,a,m):
 r=rows[i];im=base(i,1);curves=np.array(a['paths']);cost=rank(a);best=int(cost.argmin());L=a['long']
 colors=[CORAL,BLUE,TEAL] if L else [GOLD if k==best else BLUE for k in range(len(curves))]
 def painter(v,j):
  for k,p in enumerate(curves):
   if not L and k==best:continue
   drawline(v,uv(r,j,np.vstack([a['initial'],p[:,:3]])),colors[k],3 if L else 1)
   if not L:drawline(v,uv(r,j,p[:,3:6]),(134,111,82),1)
  if not L:drawline(v,uv(r,j,np.vstack([a['initial'],curves[best,:,:3]])),GOLD,3)
  for k,p in enumerate(curves):
   cv2.circle(v,uv(r,j,p[-1,:3]),3,colors[k],-1,cv2.LINE_AA)
  start=max(0,min(i,int(round(a['t']*120))-1))
  trail=np.asarray([rows[z]['y'][:3] for z in range(start,i+1,3)]+[r['y'][:3]])
  drawline(v,uv(r,j,trail),TXT,2)
  cv2.circle(v,uv(r,j,r['y'][:3]),4,TXT,1,cv2.LINE_AA)
  if m and m['status']=='imagined' and r['t']-m['t']<.51:
   for p,f in zip(m['p'],m['flags']):
    pts=np.array(p)[np.array(f,dtype=bool)]
    if len(pts):drawline(v,uv(r,j,(np.vstack([m['initial'],pts])-origin)*1e6),(225,120,212),1)
 cam_panels(im,r,[photos[0].copy(),photos[1].copy()],painter);panels(im)
 text(im,'White: executed cube',1335,466,.47,TXT)
 text(im,'CONTACT-SOLVER FUTURES',40,660,.66,TEAL,2)
 if L:
  text(im,f"Shared branch at {a['t']:.1f} s   /   5 s forecast",40,693,.57)
  for k,label in enumerate(['Direct retreat','Horizontal pass + retreat','Forward / down + retreat']):
   end=curves[k,-1];text(im,label,42,728+k*36,.56,colors[k]);text(im,'supported' if end[7]>.01 else 'off platform',365,728+k*36,.54,colors[k])
 else:
  text(im,f"Anchor {a['t']:.2f} s   /   {len(curves)} proposals   /   horizon {curves.shape[1]*.1:.1f} s",40,697,.56)
  text(im,'Gold: lowest proxy cost    Blue: alternative cube futures',40,739,.57,GOLD)
  text(im,'Thin lines: proposed right-jaw paths',40,779,.54,MUTED)
 text(im,'M0 WORLD MODEL  /  offline forecast sample',832,660,.64,(225,145,221),2)
 if m:
  text(im,f"Anchor {m['t']:.1f} s   |   {m['status']}",832,696,.56)
  if m['status']=='imagined':
   flags=np.asarray(m['flags'],bool);rew=np.asarray(m['reward']);score=rew.sum(axis=1);score=(score-score.min())/max(1e-9,np.ptp(score));valid=flags.all(axis=1) & (flags.shape[1]==3)
   for k,(v,ok) in enumerate(zip(score,valid)):
    x=840+k*87;cv2.rectangle(im,(x,791-int(42*v)),(x+48,798),GOLD if ok else MUTED,-1)
   text(im,f'{valid.sum()} / {len(valid)} feasible through H=3  |  relative predicted returns',832,830,.48,MUTED)
  else:text(im,'Geometry or velocity gate closed; no accepted rollout.',832,760,.52,MUTED)
 else:text(im,'No earlier forecast sample.',832,735,.53,MUTED)
 text(im,'Colored branches: physics-based alternatives from the same state. Magenta: valid M0 prefixes at recent sampled anchors. The recorded action is scripted.',20,879,.51,MUTED)
 return im
def budget(i,b):
 r=rows[i];s=sch[i];im=base(i,2)
 def painter(v,j):
  center=uv(r,j,r['y'][:3]);cv2.circle(v,center,7,TEAL,2,cv2.LINE_AA)
 cam_panels(im,r,[photos[0].copy(),photos[1].copy()],painter);box(im,20,627,1558,215)
 text(im,'BUDGET REQUEST  /  illustrative allocator',40,659,.65,TEAL,2)
 for x,lab,val in [(44,'Precision requested',s['profile']),(400,'Candidates K',s['K']),(762,'Steps H',s['H']),(1120,'State predictions K x H',s['K']*s['H'])]:
  text(im,lab,x,708,.59,MUTED);text(im,val,x,760,1.10,GOLD,2)
 text(im,f"Visual edge entropy  {s['entropy']:.2f}          Jaw speed  {s['speed_um_s']:.1f} um/s          Demand index  {s['risk']:.2f}",44,820,.58)
 for n in range(0,i+1,6):
  frame=sch[n];colour=BLUE if frame['profile']=='W8A8' else GOLD if frame['K']==16 else TEAL
  x=44+round(1490*n/3108);cv2.rectangle(im,(x,775),(x+3,782),colour,-1)
 text(im,'Illustrative profile request from current belief and motion. K and H size the short physics search at sampled anchors; QAT kernels and hardware latency are not measured.',20,878,.50,MUTED)
 return im
def open_writer(f):
 return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast','-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(D/f)],stdin=subprocess.PIPE)
names=['01_dualRGB_GRU_contact_graph.mp4','02_candidate_trajectories_world_model.mp4','03_illustrative_budget_allocation.mp4']
chosen=[int(s)-1 for s in sys.argv[1:]] or list(range(3))
cv2.setNumThreads(1);writers={j:open_writer(names[j]) for j in chosen}
for i in range(0,len(rows),2):
 r=rows[i];photos=[cv2.imread(str(C/'frames'/f'{i:04d}_{v}.jpg')) for v in ['fixed_detail','wrist']]
 bi=bt.searchsorted(r['t'],side='right')-1;mi=mt.searchsorted(r['t'],side='right')-1
 a=long if 18.7<=r['t']<=23.7 else short[max(0,at.searchsorted(r['t'],side='right')-1)]
 for j in chosen:
  img=visual(i,beliefs[bi] if bi>=0 else None) if j==0 else futures(i,a,mrows[mi] if mi>=0 else None) if j==1 else budget(i,None)
  writers[j].stdin.write(img.tobytes())
  if i==2400:cv2.imwrite(str(D/f'preview_{j+1}.jpg'),img)
 if i%240==0:print(i,flush=True)
for w in writers.values():w.stdin.close();assert w.wait()==0
(D/('exports-'+''.join(str(j+1) for j in chosen)+'.json')).write_text(json.dumps({names[j]:hashlib.sha256((D/names[j]).read_bytes()).hexdigest() for j in chosen},indent=2))
