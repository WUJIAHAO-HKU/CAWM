"""Render explicitly labelled mechanism illustrations over a scripted Isaac capture.

The RGB and mechanical trajectory are simulator records. History encodings,
belief probabilities, alternative futures and budgets are illustrative only.
No neural or allocator output is invented as a measured result.
"""
from pathlib import Path
import argparse,json,hashlib,shutil,subprocess
import cv2,numpy as np

BG=(31,24,16);WHITE=(242,242,239);MUTED=(187,178,163)
TEAL=(188,205,67);GOLD=(69,200,247);RED=(109,117,242);BLUE=(225,165,92)
W,H=1920,1080

def text(im,s,x,y,scale=.65,color=WHITE,weight=1):
    cv2.putText(im,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,weight,cv2.LINE_AA)

def panel(im,x,y,w,h,alpha=.9):
    roi=im[y:y+h,x:x+w];cv2.addWeighted(roi,1-alpha,np.full_like(roi,BG),alpha,0,dst=roi)

def project(p,f,v):
    p=np.asarray(p).reshape(-1,3);pose=f['camera_to_world'][v];k=f['intrinsic'][v]
    c=(p-pose[:3,3])@pose[:3,:3];uv=c@k.T
    return uv[:,:2]/np.maximum(c[:,2,None],1e-12)*960/f['rgb'].shape[-1]+[960*v,100],c[:,2]>0

def line3(im,points,f,color,width=3):
    for v in range(2):
        uv,valid=project(points,f,v)
        for i in range(1,len(uv)):
            if valid[i-1:i+1].all() and np.isfinite(uv[i-1:i+1]).all():
                a,b=np.clip(uv[i-1:i+1],-10000,10000).astype(int)
                ok,a,b=cv2.clipLine((v*960,100,960,950),tuple(a),tuple(b))
                if ok:cv2.line(im,a,b,color,width,cv2.LINE_AA)

def phase(row,control,events):
    if control<events['lift']:return 0,'APPROACH AND GRASP','Bring both fingers into contact with the particle.'
    if control<events['open']:return 1,'LIFT AND LOWER','Grasped particle is lifted, then returned to support.'
    if control<events['shear']:return 2,'OPENING DOES NOT RELEASE','The open jaw still carries the particle through the adhesive bond.'
    if control<events['break']:return 3,'SUPPORT ASSISTED SHEAR','Support limits particle motion while tangential offset loads the bond.'
    if control<events['observe']:return 4,'DETACH AND WITHDRAW','The bond has ruptured; the tool retreats from the supported particle.'
    return 5,'STABLE OBSERVATION','Hold the tool clear and observe the particle for one simulated second.'

def events_for(rows):
    lifted=next((r['control'] for r in rows if r['support_gap_m']>22e-6 and any(b['active'] for b in r['bonds'])),0)
    opening_at_lift=rows[lifted]['opening']
    opened=next(r['control'] for r in rows if r['control']>lifted and r['opening']>opening_at_lift+5e-6)
    broken=next((r['control'] for r in rows if any(b['broken']>0 for b in r['bonds'])),len(rows)-21)
    # The source script has four opening controls followed by eight withdrawal
    # controls. Then it lowers to support before starting the shear segment.
    support_reset=next(r['control'] for r in rows if r['control']>opened+11 and r['support_gap_m']<.5e-6)
    shear=support_reset+1
    return dict(lift=lifted,open=opened,shear=shear,**{'break':broken},observe=max(0,rows[-1]['control']-9))

def base(f,row,stage,title,kind):
    im=np.full((H,W,3),BG,np.uint8)
    for v in range(2):
        im[100:1060,960*v:960*(v+1)]=cv2.resize(f['rgb'][v].transpose(1,2,0)[...,::-1],(960,960))
    panel(im,0,0,W,100,1)
    text(im,'QAWM-Contact  /  '+kind,28,40,.92,WHITE,2)
    text(im,'SCRIPTED SIMULATION + ILLUSTRATIVE OVERLAYS  |  NOT MODEL RESULTS',28,80,.67,GOLD,2)
    text(im,'t = %.1f s   |   0.25x playback'%row['time_s'],1350,40,.64,MUTED)
    for v,name in enumerate(['FIXED RGB  /  global workspace','WRIST RGB  /  local contact']):
        panel(im,v*960+20,112,690,44,.83);text(im,name,v*960+36,143,.69,WHITE,2)
    panel(im,24,169,1150,80,.78)
    text(im,f'{stage+1:02d}  {title}',42,202,.81,TEAL,2)
    text(im,'50 um particle  |  contact-formed breakable right-finger bond',42,232,.52)
    obj=np.asarray(row['object_position_m'])
    for v in range(2):
        uv,ok=project([obj],f,v)
        if ok[0] and np.isfinite(uv).all():
            x,y=np.rint(uv[0]).astype(int)
            if 960*v<=x<960*(v+1) and 100<=y<1050:cv2.circle(im,(x,y),15,TEAL,2,cv2.LINE_AA)
    # Original RGB crop: no image synthesis or retouched motion.
    for v in range(2):
        uv,ok=project([obj],f,v)
        if not ok[0]:continue
        x,y=(uv[0]-[v*960,100])*f['rgb'].shape[-1]/960
        raw=f['rgb'][v].transpose(1,2,0)[...,::-1]
        if not (0<=x<raw.shape[1] and 0<=y<raw.shape[0]):
            text(im,'Particle outside this camera view',v*960+590,560,.47,GOLD)
            continue
        half=55 if v==0 else 110;x=int(np.clip(x,half,raw.shape[1]-half));y=int(np.clip(y,half,raw.shape[0]-half))
        crop=raw[y-half:y+half,x-half:x+half]
        x0=v*960+652;y0=270
        im[y0:y0+260,x0:x0+260]=cv2.resize(crop,(260,260),interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(im,(x0,y0),(x0+260,y0+260),TEAL,2)
        text(im,'RECORDED CONTACT DETAIL',x0,553,.45,TEAL)
    return im

def graph(im,row,prob):
    panel(im,24,735,925,287)
    text(im,'CONTACT BELIEF  /  illustrative probabilities',44,773,.67,TEAL,2)
    nodes=[(475,861),(172,861),(779,861),(475,965)]
    for j in range(3):
        a,b=nodes[0],nodes[j+1];c=tuple(map(int,np.array(MUTED)*(1-prob[j])+np.array(RED)*prob[j]))
        cv2.line(im,a,b,c,2+int(7*prob[j]),cv2.LINE_AA)
        x,y=(np.array(a)+b)//2;text(im,f'{prob[j]:.2f}',int(x+30 if j==2 else x-20),int(y-12),.52)
    for n,name in zip(nodes,['Particle','Left finger','Right finger','Support']):
        cv2.circle(im,n,14,TEAL,-1,cv2.LINE_AA);text(im,name,n[0]-45,n[1]+32,.48)
    active=any(b['active'] for b in row['bonds'])
    text(im,'SIMULATOR BOND: '+('ATTACHED' if active else 'BROKEN' if any(b['broken'] for b in row['bonds']) else 'NOT FORMED'),45,807,.55,GOLD)

def history(im,hidden,stage):
    panel(im,973,735,923,287)
    text(im,'HISTORY ENCODING  /  illustrative 128-D proxy',994,773,.66,TEAL,2)
    text(im,'Not a measured GRU activation or an attention map',994,804,.53,GOLD)
    v=np.tanh(hidden).reshape(8,16,1)
    mid=np.array([222,232,231]);neg=np.array([174,124,66]);pos=np.array([86,137,239])
    heat=np.uint8(mid*(1-abs(v))+np.where(v<0,neg,pos)*abs(v))
    im[825:961,997:1861]=cv2.resize(heat,(864,136),interpolation=cv2.INTER_NEAREST)
    text(im,'Analytic temporal filtering of simulator events; no trained network called.',994,995,.48)

def candidates(im,f,row,rows,index,stage):
    obj=np.asarray(row['object_position_m']);tip=np.asarray(row['tips']).mean(0)
    t=np.linspace(0,1,6)[:,None]
    # Hand-authored hypothesis curves, NOT model-scored trajectories.
    normal=np.asarray(row['tips'][1])-np.asarray(row['tips'][0]);normal/=max(np.linalg.norm(normal),1e-12)
    shear=np.cross(normal,[0,0,1.]);shear/=max(np.linalg.norm(shear),1e-12)
    pull=normal*38e-6+np.array([0,0,12e-6])
    paths=[obj+t*np.array([0,0,35e-6]),obj+t*pull,obj+t*np.array([0,0,-max(row['support_gap_m'],0)])]
    tool=[tip+t*np.array([0,0,35e-6]),tip+t*pull,tip+t*(shear*40e-6-np.array([0,0,min(max(row['support_gap_m'],0),15e-6)]))]
    if stage<2 or stage>3:
        future=np.array([r['object_position_m'] for r in rows[index:min(index+6,len(rows))]])
        line3(im,future,f,GOLD,5)
    else:
        for p,q,c in zip(paths,tool,[RED,BLUE,TEAL]):
            line3(im,p,f,c,4);line3(im,q,f,c,2)
    panel(im,24,735,1872,287)
    text(im,'COUNTERFACTUAL MOTION SKETCHES  /  qualitative mechanism hypotheses',46,773,.72,TEAL,2)
    cards=[('01  STRAIGHT WITHDRAWAL','Risk: attached particle follows the tool.',RED),
           ('02  OPEN AND PULL','Normal motion may keep the bond loaded.',BLUE),
           ('03  SUPPORT THEN SHEAR','Tangential displacement can rupture the bond.',TEAL)]
    for j,(name,desc,c) in enumerate(cards):
        x=46+j*615;cv2.rectangle(im,(x,800),(x+575,911),c,2)
        text(im,name,x+16,837,.62,c,2);text(im,desc,x+16,879,.47)
    text(im,'Colored paths are authored sketches, not QAWM predictions; no numerical candidate scores are asserted.',46,951,.59,GOLD)
    text(im,'Gold path outside the release phase: actual future simulator positions shown retrospectively.',46,986,.56)

def budget(im,row,stage,history_rows):
    configs=[('W8A8',3,8),('FP16',5,8),('FP32',5,16),('FP32',5,16),('FP16',5,16),('IDLE',0,0)]
    precision,h,k=configs[stage]
    panel(im,24,715,1872,307)
    text(im,'BUDGET ALLOCATION  /  hand-authored example schedule',46,754,.72,TEAL,2)
    text(im,'NOT trained allocator output; actual hardware latency is not simulated or claimed.',46,786,.56,GOLD)
    fields=[('PRECISION',precision),('CANDIDATES  K',str(k)),('HORIZON  H',str(h)),('K x H / iteration',str(h*k))]
    for j,(label,val) in enumerate(fields):
        x=45+j*340;cv2.rectangle(im,(x,810),(x+307,935),MUTED,1)
        text(im,label,x+15,840,.51,MUTED);text(im,val,x+15,902,1.38,GOLD,2)
    text(im,'MPPI I = '+('0' if stage==5 else '1'),1450,846,.78,TEAL,2)
    text(im,'More rollout work',1450,884,.58)
    text(im,'near ambiguous release',1450,913,.58)
    for j in range(6):
        x=46+j*302;c=GOLD if j==stage else MUTED
        cv2.line(im,(x,964),(x+273,964),c,7)
        text(im,['Grasp','Lift / lower','Stuck','Shear','Withdraw','Observe'][j],x,994,.54,c)
    return dict(control=row['control'],precision=precision,horizon=h,candidates=k,iterations=0 if stage==5 else 1,
                meaning='illustrative_schedule_not_learned_or_executed_budget')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--capture',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    rows=[json.loads(x) for x in (a.capture/'timeline.jsonl').read_text().splitlines()]
    ready=json.loads((a.capture/'CAPTURE_READY.json').read_text());assert ready['complete'] and ready['probe']['passed']
    events=events_for(rows);(a.output/'MECHANISM_EVENTS.json').write_text(json.dumps(events,indent=2))
    names=['ILLUSTRATIVE_01_dualRGB_history_contact','ILLUSTRATIVE_02_candidate_futures','ILLUSTRATIVE_03_budget_allocation']
    kinds=['visual history and contact','counterfactual motion and release','precision and search allocation']
    writers=[cv2.VideoWriter(str(a.output/(n+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),30,(W,H)) for n in names]
    assert all(w.isOpened() for w in writers)
    hidden=np.zeros(128);prob=np.zeros(3);budgets=[];counts=[0]*3
    for i,row in enumerate(rows):
        f=np.load(a.capture/'frames'/f"{row['control']:03d}.npz")
        stage,title,desc=phase(row,row['control'],events)
        active=any(b['active'] for b in row['bonds']);spacing=np.linalg.norm(np.diff(row['tips'],axis=0))
        target=np.array([.9 if spacing<53e-6 and active else .05,.97 if active else .03,.95 if row['support_gap_m']<1e-6 else .02])
        prob=.65*prob+.35*target
        features=np.array([*prob,np.clip(row['support_gap_m']/30e-6,0,2),min(spacing/80e-6,2),stage/5])
        basis=np.sin(np.arange(128)[:,None]*.37+np.arange(6)[None,:]*1.71)
        hidden=.82*hidden+.18*(basis@features*.6)
        for j,w in enumerate(writers):
            im=base(f,row,stage,title,kinds[j])
            if j==0:
                obj=np.asarray(row['object_position_m']);dest=[*np.asarray(row['tips']),obj-[0,0,max(row['support_gap_m'],0)+25e-6]]
                for n,q in enumerate(dest):
                    if prob[n]>.15:line3(im,[obj,q],f,TEAL if n==2 else RED,2+int(prob[n]*4))
                graph(im,row,prob);history(im,hidden,stage)
            elif j==1:candidates(im,f,row,rows,i,stage)
            else:budgets.append(budget(im,row,stage,budgets))
            panel(im,0,1031,1920,49,1);text(im,desc,28,1065,.70)
            for _ in range(12):w.write(im);counts[j]+=1
            if row['control'] in {0,events['open']+3,events['break'],rows[-1]['control']}:
                cv2.imencode('.jpg',im)[1].tofile(a.output/f'{names[j]}_control{row["control"]:03d}.jpg')
        f.close()
    for w in writers:w.release()
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    for n in names:
        source=a.output/(n+'.mp4');encoded=a.output/(n+'.h264.mp4')
        subprocess.run([ffmpeg,'-y','-loglevel','error','-i',str(source),'-c:v','libx264',
            '-preset','fast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',
            '-threads','2',str(encoded)],check=True)
        encoded.replace(source)
    (a.output/'ILLUSTRATIVE_BUDGET_SCHEDULE.json').write_text(json.dumps(budgets,indent=2))
    report=dict(schema='qawm-scripted-mechanism-video-v216',disclosure='NOT MODEL RESULTS',
        physics='Actual recorded Isaac simulation with scripted actions',
        control='Recorded development approach plus authored mechanical probe; no autonomous policy',
        history='Analytic 128-D low-pass feature illustration, not GRU activations',
        graph='Illustrative probabilities filtered from simulator events, not visual model predictions',
        futures='Hand-authored geometric hypotheses, not world model outputs or validated counterfactual rollouts',
        allocation='Hand-authored stage schedule, not learned allocation',
        target_task_success_claimed=False,probe=ready['probe'],events=events,
        simulated_seconds=rows[-1]['time_s'],fps=30,playback_speed=.25,files=[])
    for n,count in zip(names,counts):
        p=a.output/(n+'.mp4');c=cv2.VideoCapture(str(p));assert int(c.get(cv2.CAP_PROP_FRAME_COUNT))==count
        for index in [0,count//2,count-1]:c.set(cv2.CAP_PROP_POS_FRAMES,index);assert c.read()[0]
        c.release();report['files'].append(dict(name=p.name,frames=count,seconds=count/30,
            bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    (a.output/'VIDEO_MANIFEST.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
