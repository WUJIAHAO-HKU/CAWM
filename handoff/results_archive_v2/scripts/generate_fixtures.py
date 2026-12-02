"""Deterministic SYNTHETIC recording fixtures, NOT learned robot experiments.

Trajectories are prescribed; forces are diagnostic surrogates with a recorded
unmodeled balancing force. Training is a tiny quadratic numerical fixture,
not QAWM training. None of these episodes underpin the authored paper rates.
"""
from pathlib import Path
import json,hashlib,math
import numpy as np,h5py
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'synthetic/full_records'
ORIGIN=dict(data_origin='synthetic',execution_source='synthetic_generator',paper_metric_source=False)
DT=.1; PHYS_DT=1/600; T=101; Q=6001
MASS=7870*(50e-6)**3

def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def jsonl(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps({**ORIGIN,**r},ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def hfile(p):
    p.parent.mkdir(parents=True,exist_ok=True);f=h5py.File(p,'w')
    for k,v in ORIGIN.items():f.attrs[k]=v
    return f
def put(f,k,a,dtype=None):
    a=np.asarray(a,dtype=dtype);return f.create_dataset(k,data=a,compression='gzip',compression_opts=4,shuffle=True)
def smooth(t,knots,values):
    t=np.asarray(t);knots=np.asarray(knots);values=np.asarray(values)
    idx=np.clip(np.searchsorted(knots,t,side='right')-1,0,len(knots)-2)
    s=np.clip((t-knots[idx])/(knots[idx+1]-knots[idx]),0,1);w=s**3*(10-15*s+6*s*s)
    return values[idx]+(values[idx+1]-values[idx])*w
def trajectory(t,variant):
    t=np.asarray(t);kn=[0,.8,1.6,2.6,4.2,5.4,6,7.2,8.6,10]
    tx=smooth(t,kn,[-75,-75,-75,-75,75,75,78,82,110,110])
    ty=smooth(t,kn,[0,0,0,0,0,0,0,6,6,6])
    tz=smooth(t,kn,[85,25,25,85,85,25,25,20,95,95])
    ap=smooth(t,kn,[90,90,50,50,50,50,60,80,100,100])
    cx=smooth(t,kn,[-75,-75,-75,-75,75,75,80,79,79,79])
    cy=smooth(t,kn,[0,0,0,0,0,0,0,0,0,0])
    cz=smooth(t,kn,[25,25,25,85,85,25,28,25,25,25])
    if variant=='retained_adhesion':
        cx=smooth(t,kn,[-75,-75,-75,-75,75,75,80,90,135,135])
        cy=ty;cz=smooth(t,kn,[25,25,25,85,85,25,28,35,95,95])
    if variant=='off_target':cx=smooth(t,kn,[-75,-75,-75,-75,75,75,80,93,93,93])
    envelope=np.sin(np.pi*np.clip(t/9,0,1))**2*(t<9)
    tx+=.22*np.sin(t*7.2)*envelope;ty+=.18*np.sin(t*5.8)*envelope
    yaw=.10*np.sin(t*1.3)*envelope
    cube=np.stack([cx,cy,cz],-1)*1e-6;tool=np.stack([tx,ty,tz],-1)*1e-6
    return cube,tool,ap*1e-6,yaw
def state(t,variant):
    pos,tool,ap,yaw=trajectory(t,variant);eps=1e-5
    pp,_,_,yp=trajectory(np.asarray(t)+eps,variant);pm,_,_,ym=trajectory(np.asarray(t)-eps,variant)
    v=(pp-pm)/(2*eps);q=np.zeros((*pos.shape[:-1],4));q[...,2]=np.sin(yaw/2);q[...,3]=np.cos(yaw/2)
    w=np.zeros_like(pos);w[...,2]=(yp-ym)/(2*eps)
    return np.concatenate([pos,q,v,w],-1),tool,ap
def attrs_config(variant):
    return dict(**ORIGIN,variant=variant,control_hz=10,physics_sampling_hz=600,duration_s=10,cube_edge_m=50e-6,
      target_m=[75e-6,0,25e-6],support_width_m=350e-6,mass_kg=MASS,
      adhesion_formula='synthetic effective pull: -25 nN * (2 nm / (max(gap,0)+2 nm))^2, right force direction +x',
      force_model='hand-designed gaps and surrogate reaction; unmodeled force balances prescribed acceleration',
      images='schematic pinhole projection, not Isaac RGB',training_link=None,
      action_scale_per_control=[20e-6,20e-6,20e-6,.2,20e-6])
def camera(eye,target):
    z=np.asarray(target)-eye;z=z/np.linalg.norm(z)
    x=np.cross(z,[0,0,1.]);x=x/np.linalg.norm(x);y=np.cross(z,x)
    m=np.eye(4);m[:3,:3]=np.stack([x,y,z],1);m[:3,3]=eye;return m
def project(points,cam,k):
    q=(np.asarray(points)-cam[:3,3])@cam[:3,:3]
    uv=q[:,:2]/q[:,2:3];return uv*np.array([k[0,0],k[1,1]])+[256,256]
def rgb(cube,tool,ap,cam,k,t,view):
    im=Image.new('RGB',(512,512),(24,35,44));d=ImageDraw.Draw(im)
    plat=np.array([[-175,-175,0],[175,-175,0],[175,175,0],[-175,175,0]])*1e-6
    uv=project(plat,cam,k);d.polygon([tuple(p) for p in uv],fill=(83,101,108),outline=(150,166,172))
    offsets=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])*25e-6
    uv=project(cube+offsets,cam,k)
    for i in range(8):
        for j in range(i+1,8):
            if np.sum(offsets[i]!=offsets[j])==1:d.line([tuple(uv[i]),tuple(uv[j])],fill=(244,198,94),width=3)
    for side in [-1,1]:
        p=tool+np.array([side*(ap/2+5e-6),0,0]);u=project(np.array([p,p+[0,0,65e-6]]),cam,k)
        d.line([tuple(u[0]),tuple(u[1])],fill=(130,199,220),width=10)
    d.rectangle([0,0,512,47],fill=(30,30,30));d.text((8,6),'SYNTHETIC FORMAT FIXTURE - NOT EXPERIMENT',fill=(255,170,125))
    d.text((8,25),f'{view}  t={t:.1f}s  schematic RGB',fill='white')
    return np.asarray(im)

def episode(variant,seed):
    E=OUT/'episodes'/variant;E.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(seed)
    config=attrs_config(variant);write(E/'config.json',config)
    pt=np.arange(Q)*PHYS_DT;ct=np.arange(T)*DT
    truth,tool,ap=state(pt,variant);cs,cts,cap=state(ct,variant)
    acc=np.gradient(truth[:,7:10],PHYS_DT,axis=0,edge_order=2)
    gap=np.stack([smooth(pt,[0,1.6,5.4,6,10],[20e-6,0,0,20e-6,25e-6]),
                  smooth(pt,[0,1.6,6,7.2,10],[20e-6,0,0,1e-6,25e-6]),np.maximum(truth[:,2]-25e-6,0)],1)
    if variant=='retained_adhesion':gap[:,1]=smooth(pt,[0,1.6,10],[20e-6,0,0])
    adhesion=np.zeros((Q,3,3));adhesion[:,0,0]=-25e-9*(2e-9/(np.maximum(gap[:,0],0)+2e-9))**2
    adhesion[:,1,0]=25e-9*(2e-9/(np.maximum(gap[:,1],0)+2e-9))**2
    adhesion[:,2,2]=-2e-9*np.exp(-gap[:,2]/.05e-6)
    support=np.exp(-gap[:,2]/.05e-6)
    friction=np.zeros_like(adhesion);friction[:,2,:2]=-.3*MASS*9.81*support[:,None]*np.tanh(truth[:,7:9]/1e-6)
    normal=np.zeros_like(adhesion);normal[:,2,2]=(MASS*9.81+2e-9)*support
    total=normal+adhesion+friction
    gravity=np.tile([0,0,-MASS*9.81],(Q,1))
    residual=MASS*acc-total.sum(1)-gravity
    contact_offsets=np.tile(np.array([[-25e-6,0,0],[25e-6,0,0],[0,0,-25e-6]]),(Q,1,1))
    torque=np.cross(contact_offsets,total)
    events=np.zeros((T,3,3),dtype='float32');events[:,:,0]=np.exp(-gap[::60]/.4e-6)
    events[:,:,1]=events[:,:,0]*np.tanh(np.linalg.norm(cs[:,7:10],axis=1)[:,None]/60e-6)*.3
    events[:,:,2]=np.clip(-np.gradient(events[:,:,0],DT,axis=0)*.1,0,1)
    gru=np.tanh(np.sin(ct[:,None]*.6+np.arange(128)[None,:]*.04)*.4+cs[:,0,None]*3000).astype('float32')
    nodes=np.tile(gru[:,:64,None],(1,1,4)).transpose(0,2,1).copy()
    edges=np.tile(gru[:,:32,None],(1,1,3)).transpose(0,2,1).copy();edges+=events[:,:,0,None]*.1
    est=cs.copy();est[:,:3]+=0.15e-6*np.sin(ct[:,None]*3+np.arange(3));est[:,7:10]+=0.45e-6*np.cos(ct[:,None]*3+np.arange(3))
    _,nt,na=state(ct+DT,variant)
    yaw=2*np.arctan2(cs[:,5],cs[:,6]);ns,_,_=state(ct+DT,variant);nyaw=2*np.arctan2(ns[:,5],ns[:,6])
    delta=np.column_stack([nt-cts,nyaw-yaw,na-cap]);scale=np.array(config['action_scale_per_control'])
    action=(delta/scale).astype('float32');assert np.max(np.abs(action))<1
    intr=np.tile(np.array([[440,0,256],[0,440,256],[0,0,1]],dtype='float64'),(T,2,1,1))
    cams=np.zeros((T,2,4,4));fixed=camera(np.array([440,-550,530])*1e-6,np.zeros(3))
    for i in range(T):
        cams[i,0]=fixed;cams[i,1]=camera(cts[i]+np.array([150,-180,160])*1e-6,cts[i])
    with hfile(E/'streams.h5') as f:
        all_data={'observation/time_s':ct,'observation/intrinsics':intr,'observation/T_world_camera':cams,'observation/valid':np.ones((T,2),bool),
          'robot/joint_position':np.sin(ct[:,None]*.4+np.arange(7))*.05,'robot/joint_velocity':np.cos(ct[:,None]*.4+np.arange(7))*.02,
          'robot/aperture_m':cap,'action/requested':action,'action/commanded':action,'action/executed_tool_delta':delta,
          'belief/state':est,'belief/gru':gru,'belief/nodes':nodes,'belief/edges':edges,'belief/events':events,'belief/valid':np.ones(T,bool),
          'physics/time_s':pt,'physics/cube_state':truth,'physics/gap_m':gap,'physics/contact_force_N':total,
          'physics/adhesion_force_N':adhesion,'physics/friction_force_N':friction,'physics/torque_Nm':torque}
        pose=np.tile(np.eye(4),(T,1,1));pose[:,:3,3]=cts
        pose[:,0,0]=pose[:,1,1]=np.cos(yaw);pose[:,1,0]=np.sin(yaw);pose[:,0,1]=-np.sin(yaw);all_data['robot/T_world_tool']=pose
        spec=json.loads((ROOT/'specifications/recording_contract.json').read_text())
        for key,val in all_data.items():put(f,key,val,spec['streams'][key]['dtype'])
        put(f,'physics/prescribed_acceleration_m_s2',acc);put(f,'physics/unmodeled_balancing_force_N',residual)
        put(f,'physics/gravity_force_N',gravity);put(f,'physics/tool_position_m',tool);put(f,'physics/aperture_m',ap)
        ds=f.create_dataset('observation/rgb',(T,2,512,512,3),dtype='uint8',chunks=(1,1,512,512,3),compression='gzip',compression_opts=4)
        for i in range(T):
            for v in range(2):ds[i,v]=rgb(cs[i,:3],cts[i],cap[i],cams[i,v],intr[i,v],ct[i],['fixed','wrist'][v])
    controls=[]
    for i,t in enumerate(ct):
        # Scores select one of three scripted configurations; these are not learned logits.
        logits=np.array([1.4*np.cos(t),1.3*np.sin(t*.8),1.5*np.cos(t*.6+2)])
        prob=np.exp(logits-logits.max());prob/=prob.sum();sel=int(prob.argmax())
        prec,H,K,I=[('W8A8',5,8,1),('FP16',5,16,1),('FP32',10,16,2)][sel]
        htimes=t+np.arange(H)*DT;_,tt,aa=state(htimes,variant);hs,ttnext,aanext=state(htimes+DT,variant)
        hprev,_,_=state(htimes,variant);dyaw=2*np.arctan2(hs[:,5],hs[:,6])-2*np.arctan2(hprev[:,5],hprev[:,6])
        base=np.column_stack([ttnext-tt,dyaw,aanext-aa])/scale
        noise=rng.normal(0,.075,(I,K//2,H,5));noise=np.cumsum(noise,axis=2)/np.sqrt(np.arange(H)[None,None,:,None]+1)
        noise=np.concatenate([noise,-noise],axis=1);noise[:,0]=0;noise[:,K//2]=0
        acts=(base[None,None]+noise).astype('float32');acts=np.clip(acts,-1,1)
        rewards=np.stack([-np.mean((acts-base)**2,axis=-1),-.02*np.mean(acts**2,axis=-1)],-1).astype('float32')
        scores=rewards.sum((2,3));feasible=np.ones((I,K),bool);feasible[:,-1]=False
        weights=np.where(feasible,np.exp((scores-scores.max(1,keepdims=True))/.03),0);weights/=weights.sum(1,keepdims=True)
        best=np.argmax(np.where(feasible,scores,-np.inf),axis=1).astype('int64')
        returned=np.einsum('k,khd->hd',weights[-1],acts[-1]).astype('float32')
        # Prescribed execution is explicitly independent from the illustrative optimizer sequence.
        pred=np.tile(est[i],(I,K,H+1,1));pred[:,:,1:,:3]+=np.cumsum(acts[:,:,:,:3]*scale[:3],axis=2)
        pred[:,:,1:,7:10]=acts[:,:,:,:3]*scale[:3]/DT
        pe=np.tile(events[i],(I,K,H,1,1)).astype('float32')
        ph=np.tile(gru[i],(I,K,H,1));ph+=np.tanh(acts.mean(-1))[...,None]*.03
        pf=f'planning/control_{i:04}.h5'
        with hfile(E/pf) as f:
            for k,a in {'actions':acts,'predicted_state':pred,'predicted_events':pe,'reward_terms':rewards,'score':scores,
                'feasible':feasible,'weights':weights,'returned_sequence':returned,'best_sample_index':best,'imagined_gru':ph.astype('float32')}.items():put(f,k,a)
            f.attrs['prediction_kind']='analytic synthetic rollout, not checkpoint inference'
        durations=np.array([.006,.012+.00009*K*H,.003+.00004*K*H,.0004,.001])
        controls.append(dict(control_index=i,observation_index=i,simulation_time_s=float(t),H=H,K=K,I=I,
            plan_origin='current',plan_file=pf,requested_precision=prec,actual_backend_precision=prec,
            precision_is_mock=True,allocator_logits=logits.tolist(),allocator_probabilities=prob.tolist(),
            allocator_choice=sel,allocator_kind='synthetic analytic schedule',allocator_checkpoint_sha256=None,
            execution_source_detail='prescribed reference actions; MPPI outputs logged but do not drive trajectory',
            execution_wall_time_s=float(durations.sum()),timing_origin='synthetic_assumption',peak_gpu_memory_bytes=int((320+K*H)*1024**2),
            component_wall_time_s=dict(zip(['observation','physics','neural','allocator','other'],durations.tolist())),
            monitor=dict(placement_confirmed=bool(t>=8.6 and variant!='retained_adhesion'),withdrawal_confirmed=bool(t>=9),stability_window_start_s=9. if t>=9 else None)))
    jsonl(E/'controls.jsonl',controls)
    err=np.linalg.norm(truth[:,:3]-np.array(config['target_m']),axis=1);stable=pt>=9
    mx=float(err[stable].max());success=bool(mx<=1e-5 and np.max(np.linalg.norm(truth[stable,7:10],axis=1))<1e-6)
    write(E/'outcome.json',dict(**ORIGIN,success_10um=success,success_5um=bool(success and mx<=5e-6),
        reason='synthetic_stable_release' if success else variant,completed_control_steps=T,
        stable_window_start_s=9.,stable_window_end_s=10.,max_target_error_m=mx,final_target_error_m=float(err[-1]),
        evaluator='synthetic endpoint fixture only; full public RGB trigger is not implemented',fixture_outcome=True))
    marker=sha(Path(__file__))
    write(E/'manifest.json',dict(schema_version='1.0',**ORIGIN,episode_id='SYNTHETIC_'+variant,seed=seed,
        checkpoint_sha256=marker,checkpoint_hash_kind='generator_hash_placeholder_not_weights',code_sha256=marker,
        config_sha256=sha(E/'config.json'),dataset_manifest_sha256=marker,dataset_hash_kind='generator_hash_placeholder_no_training_data',
        dimensions=dict(T=T,Q=Q,J=7),joint_names=[f'synthetic_joint_{j}' for j in range(7)],
        robot_geometry='synthetic joint telemetry, no robot FK consistency claimed',reward_term_names=['reference_deviation','action_cost'],
        action_scaling=dict(per_control=config['action_scale_per_control'],order=['dx','dy','dz','dyaw','daperture']),criteria=dict(timeout_controls=300,stable_observation_s=1,target_tolerance_m=1e-5),
        files=[dict(path=p.relative_to(E).as_posix(),sha256=sha(p)) for p in sorted(E.rglob('*')) if p.is_file() and p.name!='manifest.json']))
    print('generated',variant,flush=True)

def training():
    # All update arithmetic is real on a toy vector; labels exercise real loaders only.
    for j,recipe in enumerate(['M0','A1_no_history','A2_pooled','A3_residual_off','ordinary_QAT','contact_QAT']):
        d=OUT/'training'/recipe;d.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(4100+j)
        p=rng.normal(0,1,32);target=np.linspace(-.2,.2,32);momentum=np.zeros(32);logs=[];snap=[]
        for u in range(1,601):
            before=p.copy();gradient=p-target;lr=.012/(1+u/600);momentum=.9*momentum+.1*gradient;p=p-lr*momentum
            loss=float(.5*np.sum((before-target)**2));loss_after=float(.5*np.sum((p-target)**2));snap.append(p.copy())
            logs.append(dict(update=u,attempt=u,committed=True,loss_total=loss,loss_after=loss_after,gradient_norm=float(np.linalg.norm(gradient)),
                learning_rate=lr,optimizer='toy momentum SGD',gradient=gradient.tolist(),parameters_before=before.tolist(),parameters_after=p.tolist(),
                momentum_after=momentum.tolist(),batch_id=f'SYNTHETIC_batch_{u%10:02}',
                wall_time_s=.02+.003*math.sin(u)**2,wall_time_origin='synthetic_assumption',
                loss_terms=dict(quadratic=loss),recipe_display_name=recipe))
        jsonl(d/'updates.jsonl',logs)
        with hfile(d/'toy_parameter_history.h5') as f:
            put(f,'parameters',np.array(snap));put(f,'target',target);put(f,'final_momentum',momentum)
            f.attrs['architecture']='32-dimensional quadratic fixture, NOT QAWM-Contact'
        write(d/'manifest.json',dict(**ORIGIN,recipe_label=recipe,updates=600,model='toy_quadratic_32D',
            can_resume_qawm=False,initial_rng_seed=4100+j,dataset='analytic quadratic, no robot samples',
            warning='Recipe names are parser fixtures, not training evidence or QAT optimization',
            files=[dict(path=p.name,sha256=sha(p)) for p in sorted(d.iterdir()) if p.is_file() and p.name!='manifest.json']))

def precision_probes():
    d=OUT/'precision';d.mkdir(parents=True,exist_ok=True);rng=np.random.default_rng(5221)
    x=rng.normal(0,.4,(6,16,128)).astype('float32');w=rng.normal(0,.08,(128,128)).astype('float32')
    ref=np.tanh(x@w).astype('float32');fp=np.tanh((x.astype('float16')@w.astype('float16')).astype('float32'))
    sx=float(np.max(np.abs(x))/127);sw=float(np.max(np.abs(w))/127)
    qx=np.clip(np.rint(x/sx),-127,127).astype('int8');qw=np.clip(np.rint(w/sw),-127,127).astype('int8')
    out=np.tanh((qx.astype('int32')@qw.astype('int32'))*(sx*sw)).astype('float32')
    with hfile(d/'paired_outputs.h5') as f:
        for k,a in dict(input=x,weights=w,fp32=ref,fp16=fp,w8a8=out,int8_input=qx,int8_weights=qw).items():put(f,k,a)
        f.attrs['input_scale']=sx;f.attrs['weight_scale']=sw;f.attrs['zero_point']=0
        f.attrs['backend']='CPU numerical toy projection; not QAWM exported kernels or QAT weights'
    write(d/'metrics.json',dict(**ORIGIN,fp16_mae=float(np.abs(fp-ref).mean()),w8a8_mae=float(np.abs(out-ref).mean()),
        note='Computed from synthetic tensors; unrelated to illustrative paper reversal rates',source_sha256=sha(d/'paired_outputs.h5')))

def main():
    for i,v in enumerate(['stable_release','retained_adhesion','off_target']):episode(v,3100+i)
    training();precision_probes()
    write(OUT/'INDEX.json',dict(**ORIGIN,episodes=3,controls_per_episode=T,physics_samples_per_episode=Q,
        training_recipes=6,updates_per_recipe=600,role='format and visualization tests only',
        coverage=['dual schematic RGB','trajectory and velocity','contact surrogate forces','GRU and graph features','variable candidate rollouts','precision probes','training update arithmetic','allocation schedule','terminal scoring'],
        excludes=['real QAWM weights','real robot training','real Isaac render','calibrated material forces','full success monitor','paper success-rate episodes'],
        aggregate_relationship='Original 56 values and paired counts remain authoritative for reproducing illustrative paper figures; fixtures are not expanded trial data.'))
    print('Complete synthetic fixture generation',flush=True)
if __name__=='__main__':main()
