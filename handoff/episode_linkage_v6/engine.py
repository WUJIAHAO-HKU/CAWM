"""Explicit synthetic, quasistatic execution fixture. Units inside kernel: um/s.

This is not the QAWM/Isaac implementation. Episode outcomes are synthesized
against authored aggregate targets; scoring and transitions are replayable.
"""
import copy,io,json,zlib,hashlib
import numpy as np

ORIGIN='synthetic_aggregate_conditioned_fixture'
DT=.1
# cube xyz, hand xyz, aperture, grasp, adhesion, patch, support, shear displacement
FIELDS=['cube_x_um','cube_y_um','cube_z_um','hand_x_um','hand_y_um','hand_z_um','aperture_um','grasped','adhesion_active','patch_fraction','supported','shear_um']
PHASES=['approach','close','lift','transport','lower','open','release','withdraw','observe','insert']
def initial(case,condition,pair_member=None):
    s=np.array([-150+case['offset_um'][0],case['offset_um'][1],25.,-150.,0.,80.,90.,0.,0.,1.,1.,0.],float)
    if pair_member:
        s[:3]=[-6,0,25];s[3:6]=[-6,-20,25];s[6]=90;s[8]=pair_member=='shear';s[9]=float(s[8])
    return s
def transition(s,a,persistent,friction=.5,strength=1.,push_free=False):
    s=s.copy();before=s[3:6].copy();s[3:6]+=np.clip(a[:3],-1,1)*20.;s[6]=float(np.clip(s[6]+a[4]*10.,48,90))
    delta=s[3:6]-before
    if not s[7] and s[6]<=50 and np.linalg.norm(s[3:6]-s[:3])<9:s[7]=1
    if s[7] and s[6]>51:
        s[7]=0;s[8]=float(persistent);s[9]=float(persistent)
    if s[7]:s[:3]=s[3:6]
    elif s[8]:
        s[:3]=s[3:6]+[0,max(0,s[6]/2-25),0]
        if s[3+2]<25 and delta[2]<0:
            s[11]+=abs(delta[0]);threshold=4*strength/(friction+.4)
            s[9]=max(0,1-s[11]/threshold)
            if s[9]<=0:s[8]=0
    elif push_free and before[2]<=26 and delta[2]<0:
        s[0]+=3*abs(delta[0])
    if not s[7] and not s[8]:s[2]=max(25,s[2]-20)
    s[2]=max(25,s[2]);s[10]=float(abs(s[2]-25)<.001)
    return s
def action_to(s,goal,aperture):
    return np.r_[np.clip((goal-s[3:6])/20.,-1,1),0.,np.clip((aperture-s[6])/10.,-1,1)]
def budget(model,phase,index):
    kind=model['budget_kind']
    if kind=='low':return 'W8A8',3,8
    if kind=='medium':return 'FP16',5,16
    if kind=='high':return 'FP16',10,16
    if kind in ('adaptive','rule'):
        sensitive=phase in ('close','open','release')
        return ('FP16',10,16) if sensitive else ('W8A8',5,8)
    return model['profile'],5,16
def plan(s,goal,aperture,model,phase,index,persistent,friction,strength,reverse=False):
    profile,H,K=budget(model,phase,index);base=action_to(s,goal,aperture)
    offsets=np.zeros((K,5));offsets[:,0]=np.linspace(-.02,.02,K);offsets[0]=0;offsets[1]=[.001,0,0,0,0]
    candidates=np.clip(base+offsets,-1,1)
    teacher=-np.linalg.norm(candidates-base,axis=1);teacher[0]=.1;teacher[1]=.05
    student=teacher.copy()
    if reverse:student[1]=.11
    selected=int(np.argmax(student));pred=np.zeros((K,H,len(s)),np.float32)
    for j,a in enumerate(candidates):
        q=s.copy()
        for h in range(H):q=transition(q,a,persistent,friction,strength,phase=='release');pred[j,h]=q
    # Returns and execution come from this same candidate index.
    return candidates[selected],dict(phase=phase,profile=profile,H=H,K=K,I=1,selected=selected,teacher_scores=teacher.tolist(),scores=student.tolist(),actions=candidates.astype('float32').tolist(),initial_state=s.tolist(),predicted_state=pred.tolist(),ranking_eligible=index<5,near_tie_mask=False,score_origin='controlled synthetic ranking perturbation',candidate_index=index)
def score(trace,condition):
    s=trace['state'];t=trace['time_s'];ph=trace['phase'];last=s[-1]
    if condition=='task1_insertion':
        dz=trace['root_dz_um'];kp=trace['keypoint_mean_distance_um'];valid=(dz>0)&(dz<59.661)&(kp<49.718)
        return dict(success=bool(valid.any()),reason='detector' if valid.any() else 'timeout',first_success_step=int(np.argmax(valid)) if valid.any() else None,controls=len(s),max_controls=100)
    err=np.linalg.norm(s[:,:3]-[0,0,25],axis=1);withdraw=(np.linalg.norm(s[:,3:6]-s[:,:3],axis=1)>40)&(s[:,6]>70)
    trigger=(err<=10)&(s[:,10]>.5)&withdraw&(s[:,7]<.5)&(s[:,8]<.5)
    starts=np.flatnonzero(trigger)
    success=False;start=None;end=None
    for j in starts:
        ix=np.flatnonzero((t>=t[j])&(t<=t[j]+1.+1e-8))
        if len(ix)>=11 and t[ix[-1]]-t[j]>=1.-1e-8:
            success=bool(trigger[ix].all() and np.max(np.linalg.norm(s[ix,:3]-s[j,:3],axis=1))<=1.)
            start=int(j);end=int(ix[-1]);break
    return dict(success=success,reason='stable_release' if success else 'timeout',controls=len(s),max_controls=300,stable_start_step=start,stable_end_step=end,stable_duration_s=1.,target_tolerance_um=10.,final_error_um=float(err[-1]),peak_lift_um=float(s[:,2].max()-25),final_adhesion_active=bool(last[8]),withdrawn=bool(withdraw[-1]))
def execute(case,condition,model,expected_success,reverse_slots=(),pair_member=None,pair_action=None):
    persistent=condition=='task2_persistent' or pair_member=='shear';friction=case['friction'];strength=case['attraction_scale']
    s=initial(case,condition,pair_member);start=s.copy();phase='release' if pair_member else ('insert' if condition=='task1_insertion' else 'approach')
    goals={};plans=[];states=[];actions=[];phases=[];plan_ids=[];times=[];forces=[];dz=[];kp=[]
    target=np.array([-6.,-20. if persistent else 0.,25.]);target[:2]+=np.array(case['placement_bias_um'])
    if not expected_success and not pair_member:target[0]+=40
    plan_counter=0;current=None;active=None;holding_until=None;release_origin=None;goal_done=False
    for step in range(100 if condition=='task1_insertion' else 300):
        if phase=='insert':goal=np.array([0.,0.,30. if expected_success else 90.]);ap=48
        elif phase=='approach':goal=start[:3];ap=90
        elif phase=='close':goal=start[:3];ap=48
        elif phase=='lift':goal=np.array([start[0],start[1],100]);ap=48
        elif phase=='transport':goal=np.array([target[0],target[1],100]);ap=48
        elif phase=='lower':goal=target;ap=48
        elif phase=='open':goal=target;ap=90
        elif phase=='release':
            do_shear=(pair_action=='shear') if pair_member else persistent
            if release_origin is None:release_origin=s[3:6].copy()
            goal=release_origin+([8.,0.,-8.] if do_shear else [0.,0.,80.]);ap=90
        elif phase=='withdraw':goal=np.array([s[3],s[4],110]);ap=90
        else:goal=s[3:6].copy();ap=90
        if phase!='observe' and (current!=phase or step%5==0):
            reverse=(plan_counter in reverse_slots)
            _,p=plan(s,goal,ap,model,phase,plan_counter,persistent,friction,strength,reverse);p.update(step=step,simulation_time_s=step*DT,goal=goal.tolist(),aperture_goal=ap)
            plans.append(p);active=len(plans)-1;current=phase;plan_counter+=1
        # Execute one selected candidate at a planning instant; low-level
        # feedback tracks its goal between planning instants.
        a=action_to(s,goal,ap)
        if active is not None and plans[active]['step']==step:a=np.array(plans[active]['actions'][plans[active]['selected']])
        if phase=='observe':a=np.zeros(5)
        s=transition(s,a,persistent,friction,strength,pair_member=='withdrawal' and phase=='release' and pair_action=='shear')
        states.append(s.copy());actions.append(a);phases.append(PHASES.index(phase));plan_ids.append(-1 if active is None else active);times.append((step+1)*DT)
        gap_nm=2+100*(1-s[9]) if s[8] else 1000.;pull=25*strength*(2/(gap_nm+2))**2 if s[8] else 0.
        forces.append([gap_nm,pull,9.56 if s[10] else 0.])
        dz.append(float(s[5] if condition=='task1_insertion' else 0));kp.append(float(abs(s[5])+np.linalg.norm(s[3:5]) if condition=='task1_insertion' else 0))
        reached=np.linalg.norm(s[3:6]-goal)<.1 and abs(s[6]-ap)<.1
        if reached:
            phase={'approach':'close','close':'lift','lift':'transport','transport':'lower','lower':'open','open':'release','release':'withdraw','withdraw':'observe'}.get(phase,phase)
        if phase=='observe':
            ss=np.array(states);err=np.linalg.norm(s[:3]-[0,0,25]);ok=err<=10 and s[10] and not s[7] and not s[8] and np.linalg.norm(s[3:6]-s[:3])>40
            if ok and holding_until is None:holding_until=step+10
            if holding_until is not None and step>=holding_until:break
        if condition=='task1_insertion' and 0<dz[-1]<59.661 and kp[-1]<49.718:break
    trace=dict(state=np.array(states,np.float64),action=np.array(actions,np.float64),phase=np.array(phases,np.int16),plan_index=np.array(plan_ids,np.int16),time_s=np.array(times),force_diagnostic=np.array(forces),root_dz_um=np.array(dz),keypoint_mean_distance_um=np.array(kp))
    outcome=score(trace,condition)
    return start,trace,plans,outcome
def pack_trace(trace):
    b=io.BytesIO();np.savez_compressed(b,**trace);return b.getvalue()
def unpack_trace(blob):
    with np.load(io.BytesIO(blob)) as z:return {k:z[k] for k in z.files}
def pack_plans(plans):
    # Lossless float32 forecasts in one archive, JSON metadata without tensors.
    meta=[];arrays={}
    for i,p in enumerate(plans):
        q=dict(p);arrays['prediction_'+str(i)]=np.asarray(q.pop('predicted_state'),np.float32);meta.append(q)
    arrays['metadata_utf8']=np.frombuffer(json.dumps(meta,separators=(',',':')).encode(),np.uint8)
    b=io.BytesIO();np.savez_compressed(b,**arrays);return b.getvalue()
def unpack_plans(blob):
    with np.load(io.BytesIO(blob)) as z:
        plans=json.loads(z['metadata_utf8'].tobytes())
        for i,p in enumerate(plans):p['predicted_state']=z['prediction_'+str(i)]
    return plans
def stable_hash(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
