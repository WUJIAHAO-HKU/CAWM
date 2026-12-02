"""Render actual inference receipts as overlays on original dual RGB video."""
from pathlib import Path
import argparse,json,time,hashlib,traceback
import cv2,numpy as np,torch

NAVY=(42,30,19);TEAL=(197,203,53);GOLD=(64,203,250);CORAL=(105,126,247)
WHITE=(245,245,245);GRAY=(150,154,158)
def arr(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
def label(im,text,xy,size=.62,color=WHITE,bold=1):
    cv2.putText(im,str(text),xy,cv2.FONT_HERSHEY_SIMPLEX,size,(8,8,8),bold+2,cv2.LINE_AA)
    cv2.putText(im,str(text),xy,cv2.FONT_HERSHEY_SIMPLEX,size,color,bold,cv2.LINE_AA)
def plate(im,rect,alpha=.78):
    x,y,w,h=rect;roi=im[y:y+h,x:x+w];t=np.full_like(roi,NAVY)
    cv2.addWeighted(roi,1-alpha,t,alpha,0,dst=roi)
def project(points,k,c2w,size):
    points=np.asarray(points).reshape(-1,3);cam=(points-c2w[:3,3])@c2w[:3,:3]
    # Public camera-to-world follows the same optical +Z convention as the
    # frozen RGB geometry; never guess or mirror the camera for presentation.
    pix=cam@k.T;z=cam[:,2];uv=pix[:,:2]/np.where(abs(z[:,None])>1e-12,z[:,None],np.nan)
    return uv*(960/size),z>0
def path(im,points,k,c2w,size,offset,color,thick=2):
    uv,valid=project(points,k,c2w,size);uv=uv+np.array(offset)
    for i in range(1,len(uv)):
        if valid[i-1:i+1].all() and np.isfinite(uv[i-1:i+1]).all():
            a=tuple(np.clip(uv[i-1],-10000,10000).astype(int));b=tuple(np.clip(uv[i],-10000,10000).astype(int))
            ok,a,b=cv2.clipLine((offset[0],offset[1],960,960),a,b)
            if ok:cv2.line(im,a,b,color,thick,cv2.LINE_AA)
    return uv,valid
def points_from_belief(belief):
    state=belief['physical'];out={}
    for key,v in state.items():
        if v is not None:out[key]=arr(v)[0]
    return out
def positions(state):
    obj=state.get('object_position_m')
    # This is the actual declared public finger-tip telemetry in the belief.
    fingers=state.get('finger_tip_m',state.get('finger_position_m',state.get('finger_tips_m')))
    return obj,fingers
def sigmoid(x):return 1/(1+np.exp(-np.clip(x,-40,40)))
def graph_panel(im,belief):
    plate(im,(34,735,760,280));p=np.asarray(arr(belief['physical'].get('contact_probability',np.zeros((1,3)))))[0].reshape(-1)
    nodes=[(407,845),(140,845),(675,845),(407,965)]
    names=['Part','Left finger','Right finger','Support']
    for i,(a,b) in enumerate([(0,1),(0,2),(0,3)]):
        value=float(p[i]);color=tuple(map(int,np.array(GRAY)*(1-value)+np.array(CORAL)*value))
        cv2.line(im,nodes[a],nodes[b],color,2+int(7*value),cv2.LINE_AA)
        x=(nodes[a][0]+nodes[b][0])//2;y=(nodes[a][1]+nodes[b][1])//2
        label(im,'p=%.2f'%value,(x+28,y+10) if i==2 else (x-30,y-12),.52)
    for n,name in zip(nodes,names):
        cv2.circle(im,n,17,TEAL,-1,cv2.LINE_AA);cv2.circle(im,n,17,WHITE,2,cv2.LINE_AA)
        label(im,name,(n[0]-45,n[1]+37),.48)
    label(im,'VISUALLY GROUNDED CONTACT BELIEF',(55,767),.60,TEAL,2)
    label(im,'Edges: estimated contact probabilities',(55,793),.48)
def hidden_panel(im,belief,phase):
    plate(im,(1010,735,875,280));label(im,'GRU HISTORY | 128 latent activations',(1030,769),.65,TEAL,2)
    h=belief.get('hidden')
    if h is None:return
    h=arr(h).reshape(-1)[:128];scale=max(float(abs(h).max()),1e-8)
    signed=np.clip(h.reshape(8,16)/scale,-1,1)[...,None]
    middle=np.array([230,239,239]);negative=np.array([168,125,63]);positive=np.array([83,132,239])
    heat=np.uint8(middle*(1-abs(signed))+np.where(signed<0,negative,positive)*abs(signed))
    heat=cv2.resize(heat,(800,152),interpolation=cv2.INTER_NEAREST);im[791:943,1032:1832]=heat
    label(im,'h_t coordinates; per-frame symmetric scale +/- %.3g'%scale,(1030,973),.47)
    label(im,phase+' | latent state is not an attention map',(1030,998),.47)
def rgb_canvas(obs,control,kind):
    rgb=arr(obs['rgb'])[0];k=arr(obs['intrinsic'])[0];pose=arr(obs['camera_to_world'])[0]
    canvas=np.full((1080,1920,3),NAVY,np.uint8)
    for v,name in enumerate(('FIXED RGB | global workspace','WRIST RGB | local contact')):
        raw=rgb[v].transpose(1,2,0)
        if raw.max()<=1:raw=raw*255
        raw=np.uint8(np.clip(raw,0,255));canvas[80:1040,v*960:(v+1)*960]=cv2.resize(raw[...,::-1],(960,960))
        plate(canvas,(v*960+20,98,700,42));label(canvas,name,(v*960+36,126),.67,WHITE,2)
    title='QAWM-Contact / '+kind;font=.95
    while cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,font,2)[0][0]>1190:font-=.025
    label(canvas,title,(30,43),font,TEAL,2)
    label(canvas,'simulation t=%.1f s | control %03d'%(control/10,control),(1280,43),.62)
    label(canvas,'Actual RGB + recorded model tensors  |  50 um cube  |  Predictions are not future rendered RGB',(28,1066),.59)
    return canvas,k,pose,rgb.shape[-1]
def rgb_graph(im,obs,belief,k,c2w,size):
    state=points_from_belief(belief);obj=state.get('object_position_m')
    if obj is None:return
    fingers=arr(obs['finger_tip_m'])[0].reshape(2,3)
    support=np.array(obj).copy();support[2]=float(arr(obs['support_plane_z_m']).reshape(-1)[0])
    p=arr(belief['physical']['contact_probability'])[0].reshape(3)
    for v in range(2):
        for j,destination in enumerate([fingers[0],fingers[1],support]):
            color=tuple(map(int,np.array(GRAY)*(1-p[j])+np.array(CORAL)*p[j]))
            uv,valid=path(im,[obj,destination],k[v],c2w[v],size,(v*960,80),color,2+int(p[j]*6))
            for point,ok in zip(uv,valid):
                if ok and np.isfinite(point).all():cv2.circle(im,tuple(np.clip(point,-10000,10000).astype(int)),5,color,-1,cv2.LINE_AA)
def contact_inset(im,obj,k,c2w,size):
    if obj is None:return
    for v in range(2):
        uv,valid=project([obj],k[v],c2w[v],size)
        if not valid[0] or not np.isfinite(uv).all():continue
        x,y=np.rint(uv[0]).astype(int)
        depth=float((np.asarray(obj)-c2w[v,:3,3])@c2w[v,:3,2])
        half=int(np.clip(1.1*50e-6*k[v,0,0]/max(depth,1e-9)*960/size,75,230))
        x=int(np.clip(x,half+5,955-half));y=int(np.clip(y,half+5,955-half))
        crop=im[80+y-half:80+y+half,v*960+x-half:v*960+x+half].copy()
        if crop.shape[:2]!=(half*2,half*2):continue
        x0=v*960+660;y0=164
        im[y0:y0+270,x0:x0+270]=cv2.resize(crop,(270,270),interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(im,(x0,y0),(x0+270,y0+270),TEAL,2)
        label(im,'CONTACT DETAIL | actual RGB',(x0+4,y0+295),.42,TEAL)
def tool_path(rollout,n):
    if not rollout.get('states') or 'finger_tip_m' not in rollout['states'][0]:return None
    return np.stack([arr(s['finger_tip_m'])[n] for s in rollout['states']],0)
def ghost_cube(im,position,quaternion,k,c2w,size,offset,color):
    q=np.asarray(quaternion).reshape(4);q=q/max(float(np.linalg.norm(q)),1e-12)
    w,x,y,z=q
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    corners=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]])*25e-6
    corners=corners@rotation.T+np.asarray(position)
    for i in range(8):
        for bit in [1,2,4]:
            j=i^bit
            if j>i:path(im,corners[[i,j]],k,c2w,size,offset,color,2)
def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',type=Path,required=True);p.add_argument('--development-preview',action='store_true');p.add_argument('--max-controls',type=int);a=p.parse_args();root=a.episode
    status=json.loads((root/'status.json').read_text())
    if status.get('success') is not True and not a.development_preview:raise RuntimeError('Success showcase requires actual independently scored success')
    out=root/('visualization-preview-v129' if a.development_preview else 'visualization-v129');out.mkdir(exist_ok=True);start=time.time()
    writers={};frames={};used=[]
    for name in ('dualRGB_GRU_contact_graph','candidate_trajectories_world_model'):
        dst=out/(name+'.mp4');w=cv2.VideoWriter(str(dst),cv2.VideoWriter_fourcc(*'mp4v'),30,(1920,1080))
        if not w.isOpened():raise RuntimeError('MP4 encoder unavailable')
        writers[name]=w;frames[name]=0
    previous=None
    try:
        for f in sorted(root.glob('public-observation-*.pt')):
            control=int(f.stem.rsplit('-',1)[1]);obs=torch.load(f,map_location='cpu',weights_only=True)
            if a.max_controls is not None and control>a.max_controls:break
            receipt=root/'model-visualization'/('model-%03d.pt'%control)
            if receipt.exists():previous=torch.load(receipt,map_location='cpu',weights_only=True);used.append(receipt.name)
            if previous is None or 'belief' not in previous:continue
            belief=previous['belief'];phase='updated from real RGB' if receipt.exists() else 'no model call: last recorded belief held'
            prefix='DEVELOPMENT PREVIEW / ' if a.development_preview else ''
            im,k,c2w,size=rgb_canvas(obs,control,prefix+'visual history -> contact graph')
            state=points_from_belief(belief);obj,_=positions(state)
            if obj is not None:
                for v in range(2):
                    uv,valid=project([obj],k[v],c2w[v],size);pt=uv[0]+[v*960,80]
                    if valid[0] and np.isfinite(pt).all():
                        x,y=map(int,pt);cv2.circle(im,(x,y),15,TEAL,2,cv2.LINE_AA)
            rgb_graph(im,obs,belief,k,c2w,size);contact_inset(im,obj,k,c2w,size)
            graph_panel(im,belief);hidden_panel(im,belief,phase)
            for _ in range(3):writers['dualRGB_GRU_contact_graph'].write(im);frames['dualRGB_GRU_contact_graph']+=1
            rollouts=previous.get('rollouts',[]);record=previous.get('planner_record') or {};planner=record.get('planner',record)
            catalogues=[r for r in rollouts if r['actions'].shape[0]>1]
            chosen=planner.get('returned_sequence');selected=None
            if chosen is not None:
                desired=np.asarray(chosen)
                for r in reversed(rollouts):
                    if tuple(r['actions'].shape)==(1,)+desired.shape and np.allclose(arr(r['actions'])[0],desired,atol=1e-7,rtol=0):selected=r;break
            catalogue=catalogues[-1] if catalogues else None
            if catalogue is None:continue
            horizon=catalogue['object_position_m'].shape[1]
            for h in range(1,horizon+1):
                image,k,c2w,size=rgb_canvas(obs,control,prefix+'candidate futures -> imagined evaluation')
                positions_=arr(catalogue['object_position_m']);flags=arr(catalogue['step_validity']).astype(bool)
                steps=planner.get('iterations',[]);entry=steps[-1] if steps else {}
                scores=np.asarray(entry.get('scores',[]),float);weights=np.asarray(entry.get('weights',[]),float)
                best=int(np.nanargmax(np.where(np.isfinite(scores),scores,-np.inf))) if len(scores)==len(positions_) else -1
                for n,pts in enumerate(positions_):
                    color=GOLD if n==best else TEAL if flags[n].all() else GRAY
                    trajectory=np.vstack(([obj],pts[:h])) if obj is not None else pts[:h]
                    for v in range(2):path(image,trajectory,k[v],c2w[v],size,(v*960,80),color,4 if n==best else 2)
                    tips=tool_path(catalogue,n)
                    if tips is not None:
                        initial=arr(belief['physical']['finger_tip_m'])[0].mean(0)
                        centers=np.vstack(([initial],tips[:h].mean(1)))
                        for v in range(2):path(image,centers,k[v],c2w[v],size,(v*960,80),color,3 if n==best else 1)
                if selected is not None:
                    pts=arr(selected['object_position_m'])[0,:h];trajectory=np.vstack(([obj],pts)) if obj is not None else pts
                    for v in range(2):path(image,trajectory,k[v],c2w[v],size,(v*960,80),WHITE,5)
                    tips=tool_path(selected,0)
                    if tips is not None:
                        initial=arr(belief['physical']['finger_tip_m'])[0].mean(0)
                        centers=np.vstack(([initial],tips[:h].mean(1)))
                        for v in range(2):path(image,centers,k[v],c2w[v],size,(v*960,80),WHITE,4)
                    for v in range(2):ghost_cube(image,arr(selected['object_position_m'])[0,h-1],arr(selected['object_quaternion_wxyz'])[0,h-1],k[v],c2w[v],size,(v*960,80),WHITE)
                contact_inset(image,obj,k,c2w,size)
                for v in range(2):
                    plate(image,(v*960+28,750,880,270));label(image,'IMAGINED +%.1f s | projected in current camera'%(h/10),(v*960+48,787),.61,TEAL,2)
                    if not receipt.exists():label(image,'NO NEW ROLLOUT: last task plan shown',(v*960+48,727),.53,GOLD,2)
                    label(image,'Gold: highest-score sample   White: returned MPPI sequence',(v*960+48,821),.48)
                    label(image,'Tool-center + cube forecasts | Teal: feasible | Gray: rejected',(v*960+48,850),.46)
                    if len(scores):
                        finite=scores[np.isfinite(scores)];lo=float(finite.min()) if len(finite) else 0;hi=float(finite.max()) if len(finite) else 1
                        for j in range(min(16,len(scores))):
                            x=v*960+55+j*51;value=0 if not np.isfinite(scores[j]) else (scores[j]-lo)/(hi-lo+1e-12)
                            cv2.rectangle(image,(x,968-int(value*73)),(x+28,968),GOLD if j==best else TEAL,-1)
                            label(image,str(j),(x,989),.36)
                        label(image,'candidate return (relative scale)',(v*960+48,1009),.42)
                for _ in range(3):writers['candidate_trajectories_world_model'].write(image);frames['candidate_trajectories_world_model']+=1
    finally:
        for w in writers.values():w.release()
    receipt=dict(schema='qawm-actual-RGB-model-overlay-v129',renderer_version=129,renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),sensor_view_order=['fixed_detail','wrist'],episode=str(root),episode_seed=status.get('episode_seed'),source_plan_sha256=status.get('plan_sha256'),actual_success=status.get('success') is True,development_preview=a.development_preview,
        control_rate_hz=10,encoded_fps=30,imagination_time='Each actual RGB instant paused while 5 future steps are revealed',
        belief_time='Real 10Hz control timeline; 3 encoded frames per control observation',
        GRU='128 actual coordinates; not semantic interpretation or attention',
        contact_graph='Actual model probabilities; graph panel is an abstraction over original RGB',
        trajectory_coordinates='World-model physical predictions projected using recorded intrinsic and camera_to_world',
        policy_scores='Actual logged candidate scores; returned mean/recovery sequence shown separately from best sample',
        generated_future_RGB=False,hidden_truth_overlay=False,frames=frames,source_receipts=used,wall_s=time.time()-start)
    for name,count in frames.items():
        cap=cv2.VideoCapture(str(out/(name+'.mp4')));ok,_=cap.read();n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release()
        if not ok or n!=count or count<3:raise RuntimeError('Encoded video verification failed:'+name)
    (out/('PREVIEW_READY.json' if a.development_preview else 'VIDEO_READY.json')).write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))
if __name__=='__main__':
    try:main()
    except Exception as e:
        print(traceback.format_exc());raise
