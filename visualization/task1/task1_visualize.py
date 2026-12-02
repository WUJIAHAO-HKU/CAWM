"""Record and render Task 1 model tensors. No model execution or physics replay.

python task1_visualize.py validate --input RUN
python task1_visualize.py render --input RUN --output VIDEOS
See README.txt for the inference hook and schema. Python >= 3.10.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path
import numpy as np
import cv2
import imageio_ffmpeg

NAMES = ['01_contact_belief.mp4', '02_candidate_futures.mp4', '03_budget_precision.mp4']
BG = (37,27,17)
PANEL = (53,41,25)
WHITE = (240,244,243)
DIM = (165,180,183)
TEAL = (201,218,103)
GOLD = (100,185,255)
GRAY = (134,134,134)

def require(ok, message):
    if not ok:
        raise ValueError(message)

def plain(x):
    """Detach tensors without importing torch; call AFTER the measured inference region."""
    if hasattr(x, 'detach'):
        return plain(x.detach().cpu().numpy())
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {str(k):plain(v) for k,v in x.items()}
    if isinstance(x, (list,tuple)):
        return [plain(v) for v in x]
    return x

def dump(path, value):
    Path(path).write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def hash_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def array(x, shape=None, name='array'):
    a=np.asarray(x, dtype=float)
    require(np.isfinite(a).all(), f'{name}: non-finite value')
    if shape is not None:
        require(a.shape==shape, f'{name}: expected {shape}, got {a.shape}')
    return a

def integer(x, name, minimum=0):
    require(type(x) is int and x>=minimum, f'{name}: integer >= {minimum} required')

def sha_string(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdefABCDEF' for c in x)

def safe_path(root, relative):
    require(isinstance(relative,str), 'image path must be a string')
    p=(root/relative).resolve()
    require(p.is_relative_to(root.resolve()), 'image path escapes input directory')
    return p

def read_image(p):
    # imread/imwrite on non-ASCII Windows paths are not reliable in all builds.
    im=cv2.imdecode(np.fromfile(p,dtype=np.uint8), cv2.IMREAD_COLOR)
    require(im is not None, f'Cannot decode image: {p}')
    return im

def save_image(p, bgr):
    ok, data=cv2.imencode('.png', bgr)
    require(ok, 'PNG encoding failed')
    data.tofile(p)

class InferenceRecorder:
    """Append-only writer. Pass actual arrays explicitly; no automatic field guesses.

    Frames are RGB uint8, [2,height,width,3]. Calibrations correspond to those
    exact (possibly resized) pixels. World positions are meters. Recording never
    changes the executed action or performs an extra forward pass.
    """
    def __init__(self, directory, metadata):
        self.root=Path(directory)
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root/'frames').mkdir()
        self.meta={'schema_version':1,'task':'Task1','position_unit':'m',
                   'camera_convention':'opencv_c2w','view_names':['Global RGB','Wrist RGB'],**plain(metadata)}
        dump(self.root/'metadata.json',self.meta)
        self.frames=(self.root/'frames.jsonl').open('x',encoding='utf-8')
        self.events=(self.root/'events.jsonl').open('x',encoding='utf-8')
        self.last_t=-math.inf
        self.next_id=0

    def frame(self, t_s, rgb, intrinsic, camera_to_world):
        require(float(t_s)>self.last_t, 'frame timestamps must strictly increase')
        rgb=np.asarray(plain(rgb))
        require(rgb.ndim==4 and rgb.shape[0]==2 and rgb.shape[-1]==3, 'RGB shape must be [2,H,W,3]')
        require(np.isfinite(rgb).all() and np.equal(rgb,np.floor(rgb)).all() and rgb.min()>=0 and rgb.max()<=255,
                'RGB must contain uint8-scale integer values, not normalized floats')
        k=array(plain(intrinsic),(2,3,3),'intrinsic')
        c=array(plain(camera_to_world),(2,4,4),'camera_to_world')
        paths=[]
        for v in range(2):
            name=f'frames/{self.next_id:06d}_{v}.png'
            save_image(self.root/name, rgb[v].astype(np.uint8)[...,::-1]);paths.append(name)
        row={'frame_id':self.next_id,'t_s':float(t_s),'rgb':paths,
             'cameras':[{'K':k[v].tolist(),'camera_to_world':c[v].tolist()} for v in range(2)]}
        self.frames.write(json.dumps(row,allow_nan=False)+'\n');self.frames.flush()
        self.last_t=float(t_s);self.next_id+=1
        return row['frame_id']

    def inference(self, *, frame_id, t_s, available_t_s=None, executed_action, **tensors):
        row=plain({'frame_id':frame_id,'t_s':t_s,'available_t_s':t_s if available_t_s is None else available_t_s,
                   'executed_action':executed_action,**tensors})
        self.events.write(json.dumps(row,allow_nan=False)+'\n');self.events.flush()

    def close(self):
        self.frames.close();self.events.close()

    def __enter__(self):return self
    def __exit__(self,*args):self.close()

def read_jsonl(p):
    with p.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]

def validate(directory, allow_missing=False, allow_test_data=False):
    root=Path(directory).resolve()
    meta=json.loads((root/'metadata.json').read_text(encoding='utf-8-sig'))
    require(meta.get('schema_version')==1,'schema_version must be 1')
    require(meta.get('task')=='Task1','This entry point expects Task1')
    require(meta.get('position_unit')=='m','Positions must use meters')
    require(meta.get('camera_convention')=='opencv_c2w','Convert camera convention explicitly to opencv_c2w')
    require(meta.get('data_origin') in ('model_inference','test_fixture'),'data_origin must be model_inference or test_fixture')
    require(meta['data_origin']!='test_fixture' or allow_test_data,'Test data requires --allow-test-data')
    require(sha_string(meta.get('checkpoint_sha256')),'checkpoint_sha256 required')
    require(isinstance(meta.get('run_id'),str) and meta['run_id'],'run_id required')
    require(len(meta.get('view_names',[]))==2,'Exactly two view_names required')
    frames=read_jsonl(root/'frames.jsonl');events=read_jsonl(root/'events.jsonl')
    require(len(frames)>=2,'At least two RGB frames required')
    ids={};last=-math.inf;image_paths=set()
    for f in frames:
        integer(f['frame_id'],'frame_id');t=float(f['t_s'])
        require(math.isfinite(t) and t>=0 and t>last,'Frame times must be finite, nonnegative, strictly increasing')
        require(f['frame_id'] not in ids,'Duplicate frame_id');ids[f['frame_id']]=f;last=t
        require(len(f['rgb'])==len(f['cameras'])==2,'Two RGB views and two calibrations required')
        for v in range(2):
            p=safe_path(root,f['rgb'][v]);read_image(p);image_paths.add(p)
            k=array(f['cameras'][v]['K'],(3,3),'K');c=array(f['cameras'][v]['camera_to_world'],(4,4),'c2w')
            require(k[0,0]>0 and k[1,1]>0 and np.allclose(k[2],[0,0,1]),'Invalid intrinsic matrix')
            require(np.allclose(c[3],[0,0,0,1]),'Invalid homogeneous c2w matrix')
            require(np.allclose(c[:3,:3].T@c[:3,:3],np.eye(3),atol=1e-4) and np.isclose(np.linalg.det(c[:3,:3]),1,atol=1e-4),'c2w rotation must be orthonormal, det +1')
    require(events or allow_missing,'No recorded inference events')
    counts={k:0 for k in ['belief','rollout','budget','probe']};last=-math.inf
    for i,e in enumerate(events):
        require(e['frame_id'] in ids,f'Event {i}: missing observation frame')
        t=float(e['t_s']);avail=float(e.get('available_t_s',t));e['available_t_s']=avail
        require(math.isfinite(t) and math.isfinite(avail) and t>=ids[e['frame_id']]['t_s']-1e-9 and avail>=t and avail>=last,
                f'Event {i}: invalid time ordering / observation from future')
        last=avail
        require(avail<=frames[-1]['t_s']+1e-9, f'Event {i} becomes available after last RGB; record a terminal frame')
        action=array(e['executed_action'],name='executed_action');require(action.ndim==1 and action.size>0,'Executed action vector required')
        for kind in counts:
            if e.get(kind) is not None:counts[kind]+=1
        if e.get('belief') is not None:
            b=e['belief'];n=len(b['node_names']);require(2<=n<=12,'Use 2-12 graph nodes')
            require(len(set(b['node_names']))==n,'Node names must be unique')
            require(b.get('value_kind') in ['score','probability'],'Declare contact value_kind')
            require(len(b['edges'])>0,'Contact edges missing')
            for edge in b['edges']:
                require(type(edge['source']) is int and type(edge['target']) is int and 0<=edge['source']<n and 0<=edge['target']<n,'Bad edge index')
                require(math.isfinite(edge['value']) and 0<=edge['value']<=1,'Contact value must be in [0,1]')
            h=array(b['hidden'],name='hidden');require(h.ndim==1 and 0<h.size<=4096,'hidden must be a vector <=4096')
            if b.get('node_positions_m') is not None:array(b['node_positions_m'],(n,3),'node_positions_m')
        if e.get('rollout') is not None:
            r=e['rollout'];p=array(r['object_paths_m'],name='object_paths_m')
            require(p.ndim==3 and p.shape[0]>0 and p.shape[1]>0 and p.shape[2]==3,'Paths must be [K,H,3], future steps only')
            k,h,_=p.shape;array(r['object_start_m'],(3,),'object_start_m')
            require(len(r['scores'])==len(r['feasible'])==k,'Scores/feasible length differs from K')
            require(all(type(x) is bool for x in r['feasible']),'feasible must contain booleans')
            for score,valid in zip(r['scores'],r['feasible']):
                require((score is None and not valid) or (isinstance(score,(int,float)) and math.isfinite(score)),'Scores must be finite, or null only for rejected candidates')
            best=r['selected_index'];require(type(best) is int and -1<=best<k,'selected_index out of range')
            require(best==-1 or r['feasible'][best],'Selected candidate is rejected')
            require(r.get('score_direction') in ['max','min'],'score_direction must be max or min')
            require(math.isfinite(r['prediction_dt_s']) and r['prediction_dt_s']>0,'prediction_dt_s must be positive')
            if r.get('tool_paths_m') is not None:
                array(r['tool_paths_m'],p.shape,'tool_paths_m');array(r['tool_start_m'],(3,),'tool_start_m')
            if r.get('weighted_object_path_m') is not None:
                array(r['weighted_object_path_m'],(h,3),'weighted path');require(type(r.get('weighted_feasible')) is bool,'Declare weighted_feasible')
        if e.get('budget') is not None:
            b=e['budget'];integer(b['H'],'H',1);integer(b['K'],'K',1)
            require(isinstance(b['precision'],str) and b['precision'],'Precision missing')
            require(b.get('source') in ['learned_allocator','fixed_config','other_recorded'],'Declare budget source')
            if e.get('rollout') is not None:
                require(array(e['rollout']['object_paths_m']).shape[:2]==(b['K'],b['H']),'Budget K/H differs from logged rollout')
            for name in ['latency_ms','peak_memory_mib']:
                if b.get(name) is not None:
                    require(math.isfinite(b[name]) and b[name]>=0,f'Invalid {name}')
                    require(bool(meta.get(name+'_scope')),f'Declare metadata {name}_scope')
            if b.get('utilities') is not None:
                u=array(b['utilities'],name='utilities');require(u.ndim==1 and u.size>0,'utilities must be a nonempty vector')
                require(len(b['configs'])==len(b['feasible'])==len(u),'Utility catalogue lengths differ')
                require(all(type(x) is bool for x in b['feasible']),'Budget feasible must be boolean')
                s=b['selected_config'];integer(s,'selected_config');require(s<len(u) and b['feasible'][s],'Invalid selected configuration')
                require(b['configs'][s]=={x:b[x] for x in ['precision','H','K']},'Selected catalogue entry differs from actual budget')
        if e.get('probe') is not None:
            p=e['probe'];require(sha_string(p.get('input_sha256')) and sha_string(p.get('weights_sha256')),'Probe input/weight hashes required')
            require(p['weights_sha256'].lower()==meta['checkpoint_sha256'].lower(),'Probe uses different checkpoint; log as a separate run')
            require(set(['FP32','FP16','W8A8']).issubset(p['hidden']),'Probe requires FP32, FP16, W8A8 hidden outputs')
            ref=array(p['hidden']['FP32'],name='probe FP32');require(ref.ndim==2 and min(ref.shape)>0,'Probe output shape [A,C] required')
            for name in ['FP16','W8A8']:
                array(p['hidden'][name],ref.shape,name);require(bool(p.get('backends',{}).get(name)),f'{name} backend description missing')
    missing=[k for k,n in counts.items() if n==0]
    require(not missing or allow_missing,'Missing recorded tensors: '+', '.join(missing)+'. See README; --allow-missing renders N/A panels.')
    report={'schema_version':1,'frames':len(frames),'events':len(events),'component_events':counts,'missing':missing,
            'start_sim_s':frames[0]['t_s'],'end_sim_s':frames[-1]['t_s'],
            'verification_scope':'File structure, array shapes and causal alignment. Metadata claims are not independent proof of model execution.'}
    return root,meta,frames,events,image_paths,report

def label(im,s,x,y,scale=.55,col=WHITE,thick=1,max_width=None):
    s=str(s)
    if max_width:
        while scale>.25 and cv2.getTextSize(s,cv2.FONT_HERSHEY_SIMPLEX,scale,thick)[0][0]>max_width:scale-=.025
    cv2.putText(im,s,(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,scale,col,thick,cv2.LINE_AA)

def panel(im,x,y,w,h):cv2.rectangle(im,(x,y),(x+w,y+h),PANEL,-1)

def project(points, camera):
    p=np.asarray(points,dtype=float);c=np.asarray(camera['camera_to_world']);k=np.asarray(camera['K'])
    cam=(p-c[:3,3])@c[:3,:3];z=cam[:,2];uv=cam@k.T
    uv=uv[:,:2]/np.where(z[:,None]>1e-12,z[:,None],np.nan)
    return uv,z>1e-12

def project_path(im,points,camera,rect,source_shape,color,width=1):
    uv,valid=project(points,camera);x,y,w,h=rect;ih,iw=source_shape[:2]
    uv=uv*np.array([w/iw,h/ih])+[x,y]
    for a in range(1,len(uv)):
        if valid[a-1:a+1].all() and np.isfinite(uv[a-1:a+1]).all():
            p,q=[tuple(np.clip(v,-1000000,1000000).astype(int)) for v in uv[a-1:a+1]]
            ok,p,q=cv2.clipLine((x,y,w,h),p,q)
            if ok:cv2.line(im,p,q,color,width,cv2.LINE_AA)

def fit_photo(im,photo,box):
    x,y,w,h=box;ih,iw=photo.shape[:2];s=min(w/iw,h/ih);nw,nh=round(iw*s),round(ih*s)
    x+=(w-nw)//2;y+=(h-nh)//2;im[y:y+nh,x:x+nw]=cv2.resize(photo,(nw,nh))
    return (x,y,nw,nh)

def heat(im,a,box,signed=False,limit=1.):
    a=np.asarray(a,dtype=float);x,y,w,h=box
    if signed:
        u=np.clip(a/limit,-1,1)[...,None];mid=np.array([230,239,239]);rgb=mid*(1-np.abs(u))+np.where(u<0,[168,125,63],[83,132,239])*np.abs(u)
        rgb=np.uint8(np.clip(rgb,0,255))
    else:
        u=np.clip(np.log1p(np.maximum(a,0)/1e-5)/np.log1p(.06/1e-5),0,1)
        rgb=cv2.applyColorMap(np.uint8(u*255),cv2.COLORMAP_MAGMA)
    im[y:y+h,x:x+w]=cv2.resize(rgb,(w,h),interpolation=cv2.INTER_NEAREST)

def age_label(im,e,t,x,y):
    if e:label(im,f"record t={e['t_s']:.3f}s | age={t-e['t_s']:.3f}s",x,y,.48,DIM)
    else:label(im,'No recorded sample available yet',x,y,.55,GOLD)

def render_graph(im,e,t,photos,rects,cams,hidden_limit):
    panel(im,28,746,892,284);panel(im,990,746,902,284)
    label(im,'CONTACT BELIEF / SHAFT AND INTERFACES',48,779,.65,TEAL,2)
    label(im,'RECURRENT HISTORY / RECORDED HIDDEN STATE',1010,779,.65,TEAL,2)
    age_label(im,e,t,48,809)
    if not e:return
    b=e['belief'];names=b['node_names'];n=len(names)
    # Node 0 is the manipulated part; other node names/edges come from the log.
    xy=[(470,897)]+[(int(470+330*np.cos(a)),int(900+68*np.sin(a))) for a in np.linspace(np.pi,3*np.pi,len(names)-1,endpoint=False)]
    for ed in b['edges']:
        u,v,value=ed['source'],ed['target'],ed['value'];col=tuple(int(q) for q in np.array(GRAY)*(1-value)+np.array(TEAL)*value)
        cv2.line(im,xy[u],xy[v],col,1+round(5*value),cv2.LINE_AA)
        mid=(np.array(xy[u])+xy[v])/2;label(im,f'{value:.3f}',mid[0],mid[1]-10,.47)
        if b.get('node_positions_m') is not None:
            for j in range(2):project_path(im,np.asarray(b['node_positions_m'])[[u,v]],cams[j],rects[j],photos[j].shape,col,1+round(3*value))
    for name,(x,y) in zip(names,xy):
        cv2.circle(im,(x,y),9,TEAL,-1);label(im,name,x-50,y+27,.46,max_width=140)
    label(im,'Edge values: '+b['value_kind']+' | model output',48,1012,.46,DIM)
    a=np.array(b['hidden']);cols=min(16,len(a));rows=math.ceil(len(a)/cols);pad=np.zeros(rows*cols);pad[:len(a)]=a
    heat(im,pad.reshape(rows,cols),(1010,812,855,150),True,hidden_limit)
    label(im,f'{len(a)} hidden coordinates | fixed clip scale +/- {hidden_limit:.3g}',1010,993,.5,DIM)
    label(im,'Latent activations are not attention maps',1010,1016,.46,DIM)

def render_rollout(im,e,t,photos,rects,cams):
    panel(im,28,746,1864,284);label(im,'CANDIDATE FUTURES / PROJECTED IN CURRENT CAMERA',48,779,.67,TEAL,2)
    age_label(im,e,t,48,811)
    if not e:return
    r=e['rollout'];paths=np.array(r['object_paths_m']);k,h,_=paths.shape;best=r['selected_index']
    for j in range(2):
        for a in sorted(range(k),key=lambda a:a==best):
            col=GOLD if a==best else TEAL if r['feasible'][a] else GRAY
            project_path(im,np.vstack((r['object_start_m'],paths[a])),cams[j],rects[j],photos[j].shape,col,3 if a==best else 1)
            if r.get('tool_paths_m') is not None:project_path(im,np.vstack((r['tool_start_m'],r['tool_paths_m'][a])),cams[j],rects[j],photos[j].shape,col,2 if a==best else 1)
        if r.get('weighted_object_path_m') is not None and r['weighted_feasible']:
            project_path(im,np.vstack((r['object_start_m'],r['weighted_object_path_m'])),cams[j],rects[j],photos[j].shape,WHITE,2)
    label(im,f"K={k} | H={h} | forecast +{h*r['prediction_dt_s']:.3f}s | selected sample={best} | feasible={sum(r['feasible'])}/{k}",48,844,.57)
    label(im,'Gold: selected sample | Teal: feasible | Gray: rejected | White: feasible weighted path, if logged',48,873,.49,DIM)
    scores=np.array([np.nan if v is None else v for v in r['scores']]);finite=np.isfinite(scores);lo=np.nanmin(scores) if finite.any() else 0.;span=np.nanmax(scores)-lo if finite.any() else 1.
    for a,score in enumerate(scores):
        x=50+int(a*1790/k);w=max(1,int(1790/k*.7));u=(score-lo)/max(span,1e-12) if np.isfinite(score) else 0
        cv2.rectangle(im,(x,981-max(2,int(u*65))),(x+w,982),GOLD if a==best else TEAL if r['feasible'][a] else GRAY,-1)
        if k<=40:label(im,a,x,1001,.34)
    label(im,'Recorded score (relative bar scale); objective direction='+r['score_direction'],48,1020,.46,DIM)

def render_budget(im,b_event,p_event,t):
    # This is a tensor-flow diagram, not an invented architecture/attention map.
    panel(im,1232,100,660,400)
    label(im,'MATCHED PROBE / HIDDEN CHANNEL GROUPS',1252,140,.59,TEAL,2)
    if p_event:
        p=p_event['probe'];mode=b_event['budget']['precision'] if b_event else 'W8A8'
        if mode not in p['hidden']:mode='W8A8'
        ref=np.array(p['hidden']['FP32']);diff=np.abs(np.array(p['hidden'][mode])-ref)
        grouped=np.array([a.mean() for a in np.array_split(diff.mean(0),min(16,diff.shape[1]))])
        u=np.clip(np.log1p(grouped/1e-5)/np.log1p(.06/1e-5),0,1)
        colors=cv2.applyColorMap(np.uint8(u*255)[:,None],cv2.COLORMAP_MAGMA)[:,0]
        label(im,'Same belief',1255,238,.46);label(im,'Same actions',1255,280,.46)
        positions=[(1460+34*(j%4),220+38*(j//4)) for j in range(len(grouped))]
        for j,(x,y) in enumerate(positions):
            cv2.line(im,(1380,250),(x,y),(85,100,105),1,cv2.LINE_AA)
            cv2.line(im,(x,y),(1660,275),(85,100,105),1,cv2.LINE_AA)
        for j,xy in enumerate(positions):cv2.circle(im,xy,9,tuple(int(c) for c in colors[j]),-1,cv2.LINE_AA)
        label(im,'Hidden MAE',1680,262,.49,DIM);label(im,f'{diff.mean():.2e}',1680,296,.68,WHITE,2)
        label(im,f'{mode} vs FP32 | {diff.shape[0]} matched actions',1255,397,.54,TEAL)
        label(im,'Nodes show channel-group error, not attention',1255,436,.46,DIM,max_width=615)
        label(im,'Same recorded checkpoint; shared error scale below',1255,467,.44,DIM,max_width=615)
    else:label(im,'N/A: awaiting a recorded matched probe',1255,280,.56,DIM,max_width=610)
    panel(im,28,540,580,490);panel(im,630,540,580,490);panel(im,1232,540,660,490)
    for j,name in enumerate(['FP16','W8A8']):
        x=28+602*j;label(im,name+' vs matched FP32',x+20,577,.77,TEAL if j==0 else GOLD,2)
        age_label(im,p_event,t,x+20,610)
        if p_event:
            p=p_event['probe'];ref=np.array(p['hidden']['FP32']);diff=np.abs(np.array(p['hidden'][name])-ref)
            # Average only adjacent channel groups; never fabricate action rows.
            group=max(1,math.ceil(diff.shape[1]/32));z=np.stack([diff[:,c:c+group].mean(1) for c in range(0,diff.shape[1],group)],axis=1)
            heat(im,z,(x+22,640,536,235));label(im,f'Hidden MAE {diff.mean():.3e}',x+22,916,.7,WHITE,2)
            label(im,f'{diff.shape[0]} actions x {diff.shape[1]} channels; group={group}',x+22,947,.48,DIM)
            label(im,'Backend: '+p['backends'][name],x+22,980,.48,DIM,max_width=535)
        else:label(im,'N/A: matched precision outputs not recorded',x+20,730,.52,GOLD,max_width=540)
        label(im,'Shared log error scale: 0 .. 0.06 (clipped)',x+20,1013,.46,DIM)
    label(im,'RECORDED COMPUTE SELECTION',1252,578,.68,TEAL,2);age_label(im,b_event,t,1252,612)
    if not b_event:return
    b=b_event['budget'];label(im,b['precision'],1252,661,1.05,GOLD,2)
    label(im,f"K {b['K']}    H {b['H']}",1510,660,.85)
    label(im,b['source'],1252,698,.6,DIM)
    for j,key in enumerate(['latency_ms','peak_memory_mib']):
        value=b.get(key);label(im,key+': '+('N/A' if value is None else f'{value:.3f}'),1252,730+j*30,.51)
    if b.get('utilities') is not None:
        u=np.asarray(b['utilities']);sel=b['selected_config'];order=np.argsort(u)[::-1][:5].tolist()
        if sel not in order:order[-1]=sel
        label(im,'Logged utilities (top entries + selected)',1252,804,.49,TEAL)
        for j,i in enumerate(order):
            c=b['configs'][i];s=f"{'>' if i==sel else ' '} #{i} {c['precision']} H{c['H']} K{c['K']}  u={u[i]:.3g}"
            if not b['feasible'][i]:s+=' rejected'
            label(im,s,1252,834+j*29,.47,GOLD if i==sel else WHITE,max_width=620)
    else:label(im,'Utility vector: not recorded',1252,834,.52,DIM)
    label(im,'Timing scope is saved in metadata / receipt',1252,1009,.45,DIM)

def frame_base(root,meta,f,kind,t,display_scale):
    im=np.full((1080,1920,3),BG,np.uint8);photos=[read_image(safe_path(root,p)) for p in f['rgb']]
    boxes=[(12,87,942,640),(966,87,942,640)] if kind!=2 else [(28,100,580,400),(630,100,580,400)]
    rects=[fit_photo(im,p,b) for p,b in zip(photos,boxes)]
    titles=['Contact belief and visual history','Candidate predictions','Budget allocation and precision probes']
    label(im,'QAWM-Contact / Task 1 / '+titles[kind],28,45,.87,TEAL,2,max_width=1360)
    label(im,f'sim t={t:.3f} s',1450,44,.75)
    if display_scale!=1:label(im,f'display={t*display_scale:.3f}s (x{display_scale:g})',1450,73,.5,GOLD)
    for j,(x,y,w,h) in enumerate(boxes):label(im,meta['view_names'][j],x+12,y+26,.61,WHITE,2)
    prefix='TEST FIXTURE / NOT EXPERIMENTAL DATA | ' if meta['data_origin']=='test_fixture' else 'Recorded model tensors | '
    label(im,prefix+'RGB t='+f"{f['t_s']:.3f}s | "+'run '+meta['run_id'],28,1062,.52,DIM,max_width=1850)
    if kind==2:
        panel(im,1232,100,660,400);label(im,'MATCHED NEURAL OUTPUTS',1255,145,.7,TEAL,2)
        for y,title in [(215,'Same checkpoint'),(270,'Same belief and action bank'),(325,'FP32 / FP16 / W8A8 hidden outputs')]:label(im,title,1255,y,.6)
        label(im,'No new model forward passes during rendering',1255,453,.5,DIM,max_width=610)
    return im,photos,rects

def render(args):
    root,meta,frames,events,images,report=validate(args.input,args.allow_missing,args.allow_test_data)
    require(args.fps>0 and math.isfinite(args.fps) and args.playback_speed>0 and math.isfinite(args.playback_speed),'fps/playback-speed must be finite and positive')
    require(math.isfinite(args.display_time_scale) and args.display_time_scale>0,'display-time-scale must be finite and positive')
    out=Path(args.output).resolve();require(not out.is_relative_to(root),'Output must be outside input run')
    out.mkdir(parents=True,exist_ok=False)
    # Capture input hashes before writing; renderer never mutates recordings.
    sources={str(p.relative_to(root)):hash_file(p) for p in [root/'metadata.json',root/'frames.jsonl',root/'events.jsonl',*sorted(images)]}
    t0=float(frames[0]['t_s']);t1=float(frames[-1]['t_s']);step=args.playback_speed/args.fps
    times=np.arange(t0,t1,step).tolist()+[t1]
    if args.max_frames:
        require(args.max_frames>=2,'max-frames >=2');times=times[:args.max_frames]
    ft=np.array([f['t_s'] for f in frames]);et=np.array([e['available_t_s'] for e in events]);hidden_limit=max([float(np.abs(e['belief']['hidden']).max()) for e in events if e.get('belief')]+[1e-8])
    writers=[];logs=[];latest={};ei=0;preview_indices={0,len(times)//2,len(times)-1}
    cv2.setNumThreads(1)
    try:
        for name in NAMES:
            log=(out/(name+'.ffmpeg.log')).open('wb');logs.append(log)
            writers.append(subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-r',str(args.fps),'-i','-','-an','-c:v','libx264','-preset','veryfast','-crf',str(args.crf),'-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(out/name)],stdin=subprocess.PIPE,stderr=log))
        for n,t in enumerate(times):
            f=frames[max(0,int(np.searchsorted(ft,t,side='right'))-1)]
            while ei<len(events) and et[ei]<=t+1e-9:
                for kind in ['belief','rollout','budget','probe']:
                    if events[ei].get(kind) is not None:latest[kind]=events[ei]
                ei+=1
            for kind in range(3):
                im,photos,rects=frame_base(root,meta,f,kind,t,args.display_time_scale)
                if kind==0:render_graph(im,latest.get('belief'),t,photos,rects,f['cameras'],hidden_limit)
                elif kind==1:render_rollout(im,latest.get('rollout'),t,photos,rects,f['cameras'])
                else:render_budget(im,latest.get('budget'),latest.get('probe'),t)
                writers[kind].stdin.write(im.tobytes())
                if n in preview_indices:save_image(out/f'preview_{kind+1}_{n:06d}.png',im)
            if n%100==0:print(f'{n+1}/{len(times)} frames',flush=True)
        for w in writers:w.stdin.close()
        for w in writers:require(w.wait()==0,'FFmpeg failed; inspect .ffmpeg.log')
    except BaseException:
        for w in writers:
            if w.poll() is None:w.terminate()
        for w in writers:
            try:w.wait(timeout=10)
            except subprocess.TimeoutExpired:w.kill();w.wait()
        raise
    finally:
        for log in logs:log.close()
    outputs=[]
    for name in NAMES:
        cap=cv2.VideoCapture(str(out/name));n=0
        while True:
            ok,im=cap.read()
            if not ok:break
            require(im.shape[:2]==(1080,1920),'Unexpected decoded size');n+=1
        cap.release();require(n==len(times),f'{name}: decoded {n}, expected {len(times)}')
        outputs.append({'path':name,'sha256':hash_file(out/name),'decoded_frames':n})
    require(all(hash_file(root/p)==h for p,h in sources.items()),'Input changed during rendering')
    report.update(run_id=meta['run_id'],checkpoint_sha256=meta['checkpoint_sha256'],data_origin=meta['data_origin'],output_frames=len(times),fps=args.fps,
        playback_speed=args.playback_speed,display_time_scale=args.display_time_scale,output_final_sim_s=times[-1],hidden_clip_scale=hidden_limit,
        source_sha256=sources,outputs=outputs,renderer_sha256=hash_file(__file__),
        sampling='Previous RGB and previous available inference only; no lookahead/interpolation. Final timestamp included. Last frame is held for 1/fps.',
        latency_ms_scope=meta.get('latency_ms_scope'),peak_memory_mib_scope=meta.get('peak_memory_mib_scope'))
    dump(out/'render_receipt.json',report);print(json.dumps({'output':str(out),'videos':NAMES,'frames':len(times)},ensure_ascii=False))

def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);sub=p.add_subparsers(dest='command',required=True)
    for name in ['validate','render']:
        s=sub.add_parser(name);s.add_argument('--input',required=True);s.add_argument('--allow-missing',action='store_true');s.add_argument('--allow-test-data',action='store_true')
        if name=='render':
            s.add_argument('--output',required=True);s.add_argument('--fps',type=float,default=30);s.add_argument('--playback-speed',type=float,default=1)
            s.add_argument('--display-time-scale',type=float,default=1);s.add_argument('--max-frames',type=int);s.add_argument('--crf',type=int,default=18)
    args=p.parse_args()
    if args.command=='validate':print(json.dumps(validate(args.input,args.allow_missing,args.allow_test_data)[-1],ensure_ascii=False,indent=2))
    else:render(args)

if __name__=='__main__':main()
