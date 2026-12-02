"""The reference dual-RGB layout with projected 3-D geometry and scored proposals."""
from pathlib import Path
import json,sys,hashlib,subprocess
import numpy as np,cv2,imageio_ffmpeg
from reference_layout import plate,label,path,project,contact_inset,ghost_cube
D=Path(__file__).resolve().parent;C=D/'native-r1'
NAVY=(42,30,19);TEAL=(197,203,53);ORANGE=(44,169,255);WHITE=(245,245,245);GRAY=(155,155,155)
rows=[json.loads(x) for x in (C/'trace.jsonl').read_text().splitlines()];assert len(rows)==4662
origin=np.array(json.loads((C/'binding.json').read_text())['origin_m'])
cfg=json.loads((D/'schedule.json').read_text())
marker=json.loads((C/'marker.json').read_text())
touch=json.loads((C/'result.json').read_text())['edge_placement']['first_placement']['t']
mode=int(sys.argv[1])
preview='--preview' in sys.argv
if mode==1:
    beliefs=[json.loads(x) for x in (D/'belief.jsonl').read_text().splitlines()];assert preview or len(beliefs)==388
    bt=np.array([b['t'] for b in beliefs])
if mode==2:
    anchors=[json.loads(x) for x in (D/'search.jsonl').read_text().splitlines()]
    assert len(anchors)==sum(s['anchor'] for s in cfg)
    neural=[json.loads(f.read_text()) for f in sorted(D.glob('m0-[0-9]*.json'))]
    assert preview or len(neural)==6
def canvas(i,kind):
    r=rows[i];im=np.full((1080,1920,3),NAVY,np.uint8)
    for j,(v,name) in enumerate(zip(['fixed_detail','wrist'],['FIXED RGB  |  global workspace','WRIST RGB  |  local contact'])):
        photo=cv2.imread(str(C/'frames'/f'{i:04d}_{v}.jpg'));assert photo is not None
        im[80:1040,960*j:960*(j+1)]=cv2.resize(photo,(960,960))
        plate(im,(960*j+20,98,700,42));label(im,name,(960*j+36,126),.67,WHITE,2)
    label(im,'QAWM-Contact / '+kind,(30,43),.95,TEAL,2)
    label(im,f"simulation t={r['t']:.1f} s | control {int(r['t']*10):03d}",(1280,43),.62)
    if r['t']>=touch:
        inset=marker['inner_half_span_um']-max(abs(np.asarray(r['y'][:2])-marker['center_um']))
        plate(im,(20,145,457,34));label(im,f'Center inside target: {inset:.1f} um  |  sim',(36,168),.56,WHITE)
    return im,r,np.array(r['K']),np.array(r['T'])
def line(im,pts,k,T,j,col,w=1):
    path(im,np.array(pts)*1e-6+origin,k[j],T[j],512,(960*j,80),col,w)
def rot(q):
    w,x,y,z=q
    return np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def graph(i):
    im,r,k,T=canvas(i,'visual history -> contact graph')
    y=np.array(r['y']);idx=bt.searchsorted(r['t'],side='right')-1;b=beliefs[idx] if idx>=0 else None
    ok=b is not None and b['valid'][0]
    p=np.array(b['contact']).reshape(3) if b else np.zeros(3)
    physical=[]
    for hand in y[13:19].reshape(2,3):
        u=rot(y[3:7]).T@(hand-y[:3]);gap=np.linalg.norm(u-u.clip(-25,25))-3.9
        physical.append(gap<=0)
    physical.append(y[23]>.01)
    if ok:
        center=(np.array(b['position'])-origin)*1e6
        for j in range(2):
            for e,v in enumerate([*np.array(r['mount_um']),[*center[:2],0]]):
                if p[e]>.01:line(im,[center,v],k,T,j,TEAL if e<2 else ORANGE,1+int(5*p[e]))
    contact_inset(im,origin+y[:3]*1e-6,k,T,512)
    plate(im,(28,741,897,277));plate(im,(988,741,897,277))
    label(im,'VISUALLY GROUNDED CONTACT BELIEF',(48,777),.63,TEAL,2)
    label(im,'Platform: dual-view surface fit   |   Under each node: simulator contact',(48,805),.48)
    pos=[(460,872),(147,872),(775,872),(460,963)]
    for n in range(3):
        col=tuple(int(a) for a in np.array(GRAY)*(1-p[n])+np.array(TEAL)*p[n])
        cv2.line(im,pos[0],pos[n+1],col,1+round(6*p[n]) if ok else 1,cv2.LINE_AA)
        xy=(int((pos[0][0]+pos[n+1][0])/2),int((pos[0][1]+pos[n+1][1])/2))
        value=(' <0.001' if p[n]<.001 else f'{p[n]:.3f}') if ok else 'n/a'
        label(im,value,(xy[0]+13 if n==2 else xy[0]-22,xy[1]-10),.50)
    for n,(x,y0) in enumerate(pos):
        cv2.circle(im,(x,y0),11,TEAL,-1,cv2.LINE_AA);cv2.circle(im,(x,y0),11,WHITE,1,cv2.LINE_AA)
        label(im,['Cube','Left jaw','Right jaw','Platform'][n],(x-35,y0-22 if n!=3 else y0+21),.50)
        if n:label(im,('in contact' if physical[n-1] else 'clear') if n<3 else ('supporting' if physical[2] else 'clear'),(x-32,y0+24 if n<3 else y0+42),.40,ORANGE)
    label(im,'GRU HISTORY  |  128 latent activations',(1009,777),.64,TEAL,2)
    if b:
        h=np.asarray(b['hidden']).reshape(8,16,1);mid=np.array([230,239,239]);col=mid*(1-abs(h))+np.where(h<0,[168,125,63],[83,132,239])*abs(h)
        im[802:954,1010:1850]=cv2.resize(np.uint8(np.clip(col,0,255)),(840,152),interpolation=cv2.INTER_NEAREST)
    label(im,'Signed hidden coordinates   |   fixed scale -1 to +1',(1010,991),.50)
    label(im,'Offline M0 posterior on new Isaac RGB   |   Support edge uses image-estimated gap and plane-fit evidence',(28,1066),.59)
    return im
def normalized_m0(a):
    source=a['paths'];score=a.get('scores',np.asarray(source['reward']).sum(1))
    def read(p,j):
        cube=(np.array(p['pos'][j])-origin)*1e6;tool=(np.array(p['tool'][j])-origin)*1e6
        steps=np.column_stack((cube,tool,np.array(p['orient'][j])))
        return dict(steps=steps,valid=len(steps)==a['H'] and bool(np.all(p['flags'][j])))
    opts=[dict(**read(source,j),score=float(score[j])) for j in range(a['K'])]
    return dict(t=a['t'],H=a['H'],K=a['K'],best=a['best'],initial=(np.array(a['initial'])-origin)*1e6,tool=(np.array(a['tool'])-origin)*1e6,
        mean=read(a['mean'],0) if a.get('mean') else None,paths=opts,type='Frozen M0')
def candidates(i):
    im,r,k,T=canvas(i,'candidate futures -> imagined evaluation');t=r['t'];y=np.array(r['y'])
    a=anchors[np.searchsorted([x['t'] for x in anchors],t,side='right')-1]
    source='Local contact model'
    # Only show neural plans over their declared forecast period. Other
    # frames show a fresh or held contact-solver plan with its own source.
    m=[x for x in neural if x['status']=='imagined' and 0<=t-x['t']<.60 and x['best']>=0]
    if m:a=normalized_m0(max(m,key=lambda x:x['t']));source='Frozen M0'
    best=a['best'];mean=a.get('mean');mean_ok=mean is not None and mean['valid']
    # Show full predicted horizon at its physical length.
    for j in range(2):
        for n in sorted(range(a['K']),key=lambda n:n==best):
            x=a['paths'][n];z=np.array(x['steps']);col=ORANGE if n==best else TEAL if x['valid'] else GRAY
            if not len(z):continue
            for start,pts in [(a['initial'],z[:,:3]),(a['tool'],z[:,3:6])]:
                line(im,np.vstack((start,pts)),k,T,j,col,4 if n==best else 1)
        if mean_ok:
            z=np.asarray(mean['steps'])
            for start,pts in [(a['initial'],z[:,:3]),(a['tool'],z[:,3:6])]:
                line(im,np.vstack((start,pts)),k,T,j,WHITE,2)
        # Current pose is the registered scene box, not a detector result.
        ghost_cube(im,origin+y[:3]*1e-6,y[3:7],k[j],T[j],512,(960*j,80),WHITE)
    contact_inset(im,origin+y[:3]*1e-6,k,T,512)
    valid=np.array([x['valid'] for x in a['paths']]);scores=np.array([x['score'] for x in a['paths']])
    for j in range(2):
        x=960*j
        if t-a['t']>.11:label(im,f"LAST ROLLOUT  |  anchor {a['t']:.1f} s",(x+47,727),.51,ORANGE,2)
        plate(im,(x+28,750,880,270))
        label(im,f"IMAGINED +{a['H']/10:.1f} s  |  {source}  |  projected in current camera",(x+48,787),.60,TEAL,2)
        label(im,'Orange: highest-return sample     White line: validated weighted sequence' if mean_ok else 'Orange: highest-return sample    Weighted sequence unavailable or infeasible',(x+48,821),.47)
        label(im,'Tool center + cube futures   |   Teal: feasible   Gray: rejected   White box: current cube',(x+48,850),.48)
        lo=scores[valid].min() if valid.any() else 0;span=np.ptp(scores[valid]) if valid.any() else 1.
        for n,v in enumerate(scores):
            u=(v-lo)/max(span,1e-10) if valid[n] else 0;px=x+55+round(816*n/a['K']);barw=min(40,int(816/a['K']*.57))
            col=ORANGE if n==best else TEAL if valid[n] else GRAY
            cv2.rectangle(im,(px,967-max(1,int(74*u))),(px+barw,968),col,-1)
            label(im,str(n),(px,988),.36)
        label(im,'candidate return  (relative scale)',(x+48,1008),.43)
    label(im,'Isaac RGB   |   Scripted execution   |   Actions ranked offline   |   Box projected from simulator pose',(28,1066),.59)
    return im
def budget(i):
    im,r,k,T=canvas(i,'precision and search allocation');s=cfg[i];y=r['y']
    contact_inset(im,origin+np.array(y[:3])*1e-6,k,T,512)
    plate(im,(28,742,1856,275));label(im,'BUDGET REQUEST  /  illustrative precision profile',(49,781),.65,TEAL,2)
    for x,title,value in [(52,'Precision requested',s['profile']),(513,'Candidates K',s['K']),(970,'Forecast steps H',s['H']),(1410,'Predictions K x H',s['K']*s['H'])]:
        label(im,title,(x,840),.59);label(im,value,(x,911),1.17,ORANGE,2)
    label(im,f"Jaw speed: {s['speed']:.1f} um/s     |     Speed change: {s['variation']:.1f} um/s",(53,974),.59)
    label(im,'K/H apply to contact-solver searches   |   Precision requests are illustrative   |   Hardware latency and QAT kernels are not measured',(28,1066),.55)
    return im
cv2.setNumThreads(1)
if preview:
    for i in [660,1440,2400]:
        im=[graph,candidates,budget][mode-1](i);cv2.imwrite(str(D/f'layout-{mode}-{i}.jpg'),im)
    sys.exit(0)
file=['01_contact_graph.mp4','02_candidate_futures.mp4','03_budget.mp4'][mode-1]
w=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(D/file)],stdin=subprocess.PIPE)
for i in range(0,len(rows),2):
    im=[graph,candidates,budget][mode-1](i);w.stdin.write(im.tobytes())
    if i in [1440,2268,2400]:cv2.imwrite(str(D/f'preview-{mode}-{i}.jpg'),im)
    if i%600==0:print(i,flush=True)
w.stdin.close();assert w.wait()==0
(D/f'export-{mode}.json').write_text(json.dumps(dict(file=file,sha256=hashlib.sha256((D/file).read_bytes()).hexdigest(),frames=len(rows)//2,fps=30)))
