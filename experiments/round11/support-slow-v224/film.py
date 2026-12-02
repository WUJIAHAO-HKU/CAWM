"""Render measured precision errors and clearly separate budget requests from profiling."""
from pathlib import Path
import subprocess,json,hashlib
import numpy as np,cv2,imageio_ffmpeg
from PIL import Image,ImageDraw,ImageFont
D=Path(__file__).resolve().parent;C=D/'native-r1'
rows=[json.loads(l) for l in (C/'trace.jsonl').read_text().splitlines()];probes=json.loads((D/'probe.json').read_text())
ts=np.array([r['t'] for r in probes]);assert len(rows)==4662 and len(probes)>=50
BG='#101b24';CARD='#192935';INK='#f0f4f3';DIM='#a7bbc3';TEAL='#73ddc9';GOLD='#ffbc72';LINE='#37515e'
fontroot=Path('/usr/share/fonts/truetype/dejavu')
fonts={}
def font(n,b=False):
    k=(n,b)
    if k not in fonts:fonts[k]=ImageFont.truetype(str(fontroot/('DejaVuSans-Bold.ttf' if b else 'DejaVuSans.ttf')),n)
    return fonts[k]
def txt(d,x,y,s,n=20,fill=INK,b=False):d.text((x,y),str(s),font=font(n,b),fill=fill,anchor='lt')
def panel(d,x,y,w,h):d.rounded_rectangle((x,y,x+w,y+h),radius=14,fill=CARD)
def color(x):
    # Fixed log1p scale for both precision profiles, across the whole clip.
    u=np.clip(np.log1p(np.maximum(x,0)/1e-5)/np.log1p(.06/1e-5),0,1)
    lut=np.array([[25,36,52],[56,48,111],[117,56,142],[202,81,116],[249,162,84],[255,239,158]],float)
    f=u*(len(lut)-1);idx=np.minimum(f.astype(int),len(lut)-2)
    return np.uint8(lut[idx]+(lut[idx+1]-lut[idx])*(f-idx)[...,None])
def wire(d,a,b,col,width=2):
    x,y=a;u,v=b;points=[]
    for e in np.linspace(0.,1.,25):
        f=e*e*(3-2*e);points.append((int(x+(u-x)*e),int(y+(v-y)*f)))
    d.line(points,fill=col,width=width)
def heat(im,d,probe,name,x,requested):
    panel(d,x,535,584,470);txt(d,x+22,557,name,32,TEAL if name=='FP16' else GOLD,True)
    if requested:
        d.rounded_rectangle((x+392,557,x+557,585),radius=6,fill='#304b54')
        txt(d,x+405,563,'Requested profile',15,INK)
    txt(d,x+22,603,'| latent activation − matched FP32 |',20,DIM)
    if probe is None:
        txt(d,x+22,721,'Awaiting first belief sample',21);return
    z=probe[name];a=np.array(z['map']);rgb=color(a)
    for i in range(16):
        for j in range(16):
            px=x+51+31*j;py=652+14*i
            d.rectangle((px,py,px+28,py+12),fill=tuple(rgb[i,j]))
    txt(d,x+22,651,'1',12,DIM);txt(d,x+18,855,'16',12,DIM)
    txt(d,x+51,889,'16 actions ↓     128 hidden channels grouped by 8 →',16,DIM)
    txt(d,x+22,942,'Hidden MAE',18,DIM);txt(d,x+172,929,f"{z['h_mae']:.2e}",30,INK,True)
    txt(d,x+22,978,f"Top reward probe   #{z['best']:02d}     /     FP32 reference   #{probe['fp32_best']:02d}",16,DIM)
def network(d,p,mode):
    panel(d,814,104,1074,393)
    txt(d,842,127,'IMAGINATION NETWORK   /   MATCHED ACTION PROBE',20,TEAL,True)
    txt(d,842,164,'Shared weights across precision profiles',30,INK,True)
    txt(d,842,212,'Input',18,DIM);txt(d,1169,212,'Imagination GRU',18,DIM);txt(d,1545,212,'Output heads',18,DIM)
    for j,name in enumerate(['Belief  ·  128','Cube node  ·  64','Action  ·  5']):
        y=270+j*59;d.rounded_rectangle((846,y-11,1029,y+28),8,fill='#263d4a');txt(d,858,y-3,name,17)
        for k in range(4):wire(d,(1029,y+9),(1152,275+38*k),'#466273')
    a=np.array(p[mode]['map']).mean(0) if p is not None else np.zeros(16)
    for k in range(4):
        for j in range(4):
            x=1152+j*48;y=275+k*38;c=tuple(color(np.array([a[4*k+j]]))[0]);d.ellipse((x-11,y-11,x+11,y+11),fill=c,outline=DIM,width=1)
    for j,(name,key) in enumerate([('Contact logits','contact_mae'),('Reward','reward_mae'),('Residual output','residual_mae')]):
        y=262+j*60
        for k in range(4):wire(d,(1309,275+38*k),(1492,y+14),'#486475')
        d.rounded_rectangle((1492,y-3,1848,y+36),8,fill='#273e49')
        txt(d,1506,y+5,name,17);txt(d,1716,y+5,f"{p[mode][key]:.2e}" if p else '—',16,GOLD)
    txt(d,842,457,f"GRU nodes show channel-group error for {mode}; head values are mean absolute differences.",16,DIM)
def stage(t):
    return next(n for end,n in [(6.7,'Approach'),(11.4,'Grasp / lift'),(15.1,'Transport'),(16.7,'Lower'),(18.7,'Symmetric opening'),(20.9,'Forward / downward pass'),(22.6,'Retreat'),(26,'Stable observation')] if t/1.5<=end)
def layout(p,mode,k,h,t):
    im=Image.new('RGB',(1920,1080),BG);d=ImageDraw.Draw(im)
    txt(d,34,27,'QAWM-Contact',37,TEAL,True);txt(d,362,31,'Precision inside the world model',33)
    network(d,p,mode);heat(im,d,p,'FP16',32,mode=='FP16');heat(im,d,p,'W8A8',636,mode=='W8A8')
    panel(d,1240,535,648,470);txt(d,1265,561,'COMPUTE REQUEST',19,TEAL,True)
    txt(d,1265,613,mode,47,GOLD if mode=='W8A8' else TEAL,True)
    txt(d,1502,615,f'K  {k}',30);txt(d,1668,615,f'H  {h}',30)
    txt(d,1265,691,f"Motion → illustrative request → {k*h} forecast states",18,DIM)
    d.line((1265,740,1858,740),fill=LINE,width=2)
    txt(d,1265,770,'Shared error scale',21,INK,True)
    # A common logarithmic legend prevents separate normalization hiding the gap.
    vals=1e-5*np.expm1(np.linspace(0,np.log1p(.06/1e-5),490))
    im.paste(Image.fromarray(color(vals)[None,:,:]).resize((490,21)),(1267,821))
    for v,lab in [(0,'0'),(.0001,'10⁻⁴'),(.001,'10⁻³'),(.01,'10⁻²'),(.06,'≥0.06')]:
        x=1267+int(np.log1p(v/1e-5)/np.log1p(.06/1e-5)*489);txt(d,x-5,852,lab,15,DIM)
    txt(d,1265,922,'FP32 reference uses the same QAT weights.',18,DIM)
    txt(d,1265,953,'Measured neural error; success rate is not plotted.',16,DIM)
    txt(d,34,1032,'QAT checkpoint: 178 updates   /   CUDA FP16 + INT8 GEMM   /   Fixed belief, geometry and 16 action probes',19,DIM)
    return im
def budgets(i):
    start=(i//12)*12
    def m(n):return np.asarray(rows[max(0,n)]['mount_um'])
    v=np.linalg.norm((m(start)-m(start-12))*10,axis=1).mean()
    dv=np.linalg.norm((m(start)-2*m(start-12)+m(start-24))*10,axis=1).mean()
    return ('FP16',16,10) if v>20 or dv>8 else ('FP16',16,8) if v>3 or dv>2 else ('W8A8',8,8)
cv2.setNumThreads(1)
file='03_QAT_precision_atlas.mp4'
w=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1920x1080','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-preset','veryfast','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(D/file)],stdin=subprocess.PIPE)
last=None;template=None
for i in range(0,len(rows),2):
    t=rows[i]['t'];j=ts.searchsorted(t,side='right')-1;mode,k,h=budgets(i)
    key=j,mode,k,h
    if key!=last:template=layout(probes[j] if j>=0 else None,mode,k,h,t);last=key
    im=template.copy();dr=ImageDraw.Draw(im);txt(dr,1457,38,f'{t:05.2f} s   /   {stage(t)}',21,DIM)
    for v,x,title in [('fixed_detail',32,'Fixed RGB'),('wrist',421,'Wrist RGB')]:
        with Image.open(C/'frames'/f'{i:04d}_{v}.jpg') as frame:im.paste(frame.resize((369,369),Image.Resampling.BILINEAR),(x,104))
        dr.rounded_rectangle((x+9,113,x+145,146),radius=6,fill=BG);txt(dr,x+17,120,title,17)
    txt(dr,33,487,'Native Isaac frames',16,DIM)
    txt(dr,420,487,(('Probe %.1f s'%probes[j]['t'])+('   ·   Pose unavailable' if not probes[j]['geometry_valid'] else '')) if j>=0 else 'Waiting for probe',16,DIM)
    w.stdin.write(im.tobytes())
    if i==2400:im.save(D/'precision_preview.jpg',quality=92)
w.stdin.close();assert w.wait()==0
(D/'export.json').write_text(json.dumps(dict(file=file,frames=len(rows)//2,fps=30,sha256=hashlib.sha256((D/file).read_bytes()).hexdigest())))
