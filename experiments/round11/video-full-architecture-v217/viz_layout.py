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



def base(f,row,stage,title,kind):
    im=np.full((H,W,3),BG,np.uint8)
    for v in range(2):
        im[100:1060,960*v:960*(v+1)]=cv2.resize(f['rgb'][v].transpose(1,2,0)[...,::-1],(960,960))
    panel(im,0,0,W,100,1)
    text(im,'QAWM-Contact  /  '+kind,28,40,.92,WHITE,2)
    text(im,'SCRIPTED / PASSIVE RELEASE FIXTURE + ILLUSTRATIVE OVERLAYS | NOT MODEL RESULTS',28,80,.60,GOLD,2)
    text(im,'t = %.1f s   |   0.25x playback'%row['time_s'],1350,40,.64,MUTED)
    for v,name in enumerate(['FIXED RGB  /  global workspace','WRIST RGB  /  local contact']):
        panel(im,v*960+20,112,690,44,.83);text(im,name,v*960+36,143,.69,WHITE,2)
    panel(im,24,169,1150,80,.78)
    text(im,f'{stage+1:02d}  {title}',42,202,.81,TEAL,2)
    text(im,'50 um particle  |  contact-formed breakable right-finger bond',42,232,.52)
    obj=np.asarray(row['object_position_m'])
    if 'goal_center' in row:
        error=np.linalg.norm(obj[:2]-np.asarray(row['goal_center'])[:2])*1e6
        panel(im,1200,169,696,80,.78)
        text(im,f'GOAL XY ERROR: {error:.2f} um',1220,202,.68,TEAL,2)
        attached=any(b['active'] for b in row['bonds'])
        bond_state='ATTACHED' if attached else 'BROKEN' if any(b['broken'] for b in row['bonds']) else 'NOT FORMED'
        text(im,'RECORDED PHYSICAL BOND: '+bond_state,1220,232,.52,GOLD)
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
        half=55 if v==0 else 110;x=float(np.clip(x,half,raw.shape[1]-half));y=float(np.clip(y,half,raw.shape[0]-half))
        # Subpixel crop within THIS frame avoids integer ROI jitter; no temporal interpolation.
        crop=cv2.getRectSubPix(np.ascontiguousarray(raw),(2*half,2*half),(x,y))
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
    release_tool=np.vstack([tip,tip+normal*5e-6,*[tip+normal*5e-6+np.array([0,0,-z*70e-6]) for z in [.25,.5,.75,1.]]])
    tool=[tip+t*np.array([0,0,35e-6]),tip+t*pull,release_tool]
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
           ('03  SUPPORTED SHEAR RELEASE','Support holds the part as the tip enters a slot.',TEAL)]
    for j,(name,desc,c) in enumerate(cards):
        x=46+j*615;cv2.rectangle(im,(x,800),(x+575,911),c,2)
        text(im,name,x+16,837,.62,c,2);text(im,desc,x+16,879,.47)
    text(im,'Colored paths are authored sketches, not QAWM predictions; no numerical candidate scores are asserted.',46,951,.59,GOLD)
    text(im,'Gold path outside the release phase: actual future simulator positions shown retrospectively.',46,986,.56)



