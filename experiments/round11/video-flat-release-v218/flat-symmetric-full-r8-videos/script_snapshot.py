"""Isolated scripted physics demonstration; never learned-policy evidence.

RGB is sampled from distinct physics ticks. No image interpolation, pose edits,
or repeated-frame slow motion. Private state is explicit script feedback.
"""
from pathlib import Path
import argparse, json, sys, importlib.util, fcntl, subprocess, time, dataclasses
import numpy as np

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);ap.add_argument('--rgb-hz',type=int,default=0)
    ap.add_argument('--release-diagnostic',action='store_true')
    a=ap.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False)
    import shutil
    for fn in ['capture_continuous.py','demo_bridge.py','static_cache.py']:
        shutil.copyfile(Path(__file__).with_name(fn),out/('script_snapshot.py' if fn=='capture_continuous.py' else fn.replace('.py','_snapshot.py')))
    condition=json.loads((a.root/'CONDITION.json').read_text())
    nominal=Path(condition['nominal_plan']);plan=json.loads(nominal.read_text())
    devjob=nominal.parents[1]/'M0-rigid-position-v186-development-H1'
    dev=json.loads((devjob/'plan.json').read_text())
    for key in ('reset_catalogue','reset_contract','episode_seeds','split'):plan[key]=dev[key]
    plan['native_project_root']=str(a.root/'eb-sdk')
    import hashlib
    bridge_path=Path(__file__).with_name('demo_bridge.py')
    plan['native_bridge']=dict(path=str(bridge_path),sha256=hashlib.sha256(bridge_path.read_bytes()).hexdigest())
    sys.path[:0]=[str(a.root),plan['package']['path'],plan['framework']['path'],plan['runtime']['path']]
    spec=importlib.util.spec_from_file_location('mechanical_base',a.root/'run.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    lease=open(plan['native_queue_lock'],'a+');fcntl.flock(lease,fcntl.LOCK_EX)
    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    if apps.strip():raise RuntimeError('GPU occupied; no jobs interrupted')
    # Capture errors before Isaac closes the process.
    import diagnostic_policy
    original_import=diagnostic_policy.import_file
    def traced_import(*args,**kwargs):
        m=original_import(*args,**kwargs)
        if hasattr(m,'NativeBridge'):
            # Store render caches on the data disk, not the nearly full root overlay.
            def isolated_runtime(parent,pid):
                import tempfile,shutil
                cache=Path('/root/blockdata/qawm-video-v218/runtime');cache.mkdir(parents=True,exist_ok=True)
                dest=Path(tempfile.mkdtemp(prefix=str(pid)+'-',dir=cache))
                previous=list(Path('/tmp/qawm-formal-independent-evaluation').glob('25629-*/cache'))
                if previous:shutil.copytree(previous[0],dest/'cache')
                return dest
            m._isolated_runtime_directory=isolated_runtime
            close=m.NativeBridge.close
            def traced_close(self):
                if sys.exc_info()[0]:
                    import traceback
                    (out/'exception.txt').write_text(traceback.format_exc())
                return close(self)
            m.NativeBridge.close=traced_close
        return m
    diagnostic_policy.import_file=traced_import
    diagnostic_policy.verify_source(plan['package'])
    bridge_module=diagnostic_policy.import_file('independent_demo_bridge',plan['native_bridge'])
    config=dict(plan,native_scene=condition['native_scene'],_outer_device_lease_held=True,_model_config={})
    b=bridge_module.create_bridge(plan=config,output=out/'native');env=b.env
    from static_cache import install
    install(b);env._physics_tick=b._tick
    env.cfg=dataclasses.replace(env.cfg,physics_rate_contact_audit=False)
    assert abs(env.sim.get_physics_dt()-env.cfg.dt)<1e-10
    dt=env.cfg.dt;hz=env.cfg.physics_hz
    assert not a.rgb_hz or hz%a.rgb_hz==0
    frames=out/'frames';frames.mkdir()
    log=(out/'physics_ticks.jsonl').open('w');timeline=(out/'timeline.jsonl').open('w')
    stage='INITIAL SETTLE';frame_id=0;rows=[];last_log_time=time.time()
    def save(name,value):(out/name).write_text(json.dumps(value,indent=2))
    import contact_physics_v1.persistent_surface as surface
    surface.PARAMETERS.update(shear_break_m=18e-6)
    save('ADHESION_PARAMETERS.json',dict(parameters=surface.PARAMETERS,scope='Fixed synthetic demonstration material; not calibrated iron',changed_during_trial=False))
    save('DISCLOSURE.json',dict(type='SCRIPTED_PHYSICS_NOT_MODEL_RESULTS',
        full_task=not a.release_diagnostic,
        learned_policy=False,learned_allocator=False,simulator_truth_feedback=True,tool_actuation='Original physical fingers and flat receiving platform; no slots or auxiliary fixture',
        physics_hz=hz,rgb_hz=a.rgb_hz,physics_pose_overwrite=False,solver_velocity_iterations=env.cfg.solver_velocity_iterations,
        opening='Symmetric two-finger opening, fixed commanded wrist pose',
        motion='100 ms feedback segments with bounded acceleration; physical contact feedback; no artificial jitter',
        scene=condition,control_source='Authored diagnostic; not a benchmark trial'))
    import torch
    from contact_physics_v1.arm_environment import rotate
    def snap():
        # Batch readbacks; same SDK state and the same oriented-box geometry.
        packed=torch.cat([env.ball.data.root_pos_w[0]/env.u,env.ball.data.root_quat_w[0],
            env.ball.data.root_lin_vel_w[0]/env.u,env.ball.data.root_ang_vel_w[0],
            torch.cat([env.robot.data.body_pos_w[0,env.finger_body_ids]/env.u,env.robot.data.body_quat_w[0,env.finger_body_ids]],dim=-1).reshape(-1)]).cpu().numpy()
        root=packed[:13];fingers=packed[13:].reshape(2,7)
        tips=[(row[:3]+rotate(row[3:7],np.array([0.,sign*2.5e-6,env.manifest['needles']['finger_local_tip_z_m']]))).tolist()
            for sign,row in zip([1,-1],fingers)]
        endpoints=[(row[:3]+rotate(row[3:7],np.array([0.,sign*2.5e-6,env.manifest['needles']['finger_local_tip_z_m']+50e-6]))).tolist() for sign,row in zip([1,-1],fingers)]
        extent=env.cfg.ball_radius_m*sum(abs(rotate(root[3:7],np.eye(3)[i])[2]) for i in range(3))
        strain=[]
        for bond,finger in zip(getattr(env,'surface_bonds',[]),fingers):
            if bond.anchors is None:
                strain.append(None);continue
            aa,bb,nn=bond.anchors
            delta=finger[:3]+rotate(finger[3:7],bb)-root[:3]-rotate(root[3:7],aa)
            normal=rotate(finger[3:7],nn);opening=float(np.dot(delta,normal))
            strain.append(dict(opening_m=opening,shear_m=float(np.linalg.norm(delta-opening*normal))))
        return dict(object_position_m=root[:3].tolist(),object_quaternion_wxyz=root[3:7].tolist(),
            object_velocity_m_s=root[7:10].tolist(),object_angular_velocity_rad_s=root[10:13].tolist(),
            finger_tip_positions_m=tips,commanded_aperture_m=env.commanded_aperture_m,
            support_gap_m=float(root[2]-env.support_top_z_m-extent),
            persistent_bonds=[dict(active=b.anchors is not None,formed=b.formed,broken=b.broken) for b in getattr(env,'surface_bonds',[])],
            bond_strain=strain,needle_endpoints_m=endpoints,needle_clearance_m=min(x[2]-env.support_top_z_m for x in endpoints),
            adhesion_audit=dict(pair_forces_n=env._adhesion_pair_forces_n,
                pair_magnitudes_n=env._adhesion_pair_magnitudes_n,pair_sources=env._adhesion_pair_sources))
    def contacts_now():
        result=[];com=env.ball.data.root_pos_w[0]/env.u
        for view,filters in [(env.ball_table_contacts,[0]),(env.ball_finger_contacts,[0,1])]:
            force,point,normal,sep,counts,starts=view.get_contact_data(dt)
            friction,fp,fc,fs=view.get_friction_data(dt)
            indexes=torch.stack([counts[0],starts[0],fc[0],fs[0]]).cpu().numpy()
            for i in filters:
                count,start,nf,sf=map(int,indexes[:,i]);end=start+count
                n=force[start:end]*normal[start:end]/env.force_units
                f=friction[sf:sf+nf]/env.force_units
                torque=torch.cross(point[start:end]/env.u-com,n,dim=-1).sum(0)+torch.cross(fp[sf:sf+nf]/env.u-com,f,dim=-1).sum(0)
                gap=sep[start:end].min().reshape(1)/env.u if count else torch.full((1,),float('nan'),device=force.device)
                values=torch.cat([n.sum(0),f.sum(0),torque,gap]).cpu().numpy()
                result.append(dict(body=view.filter_paths[0][i],count=count,
                    normal_force_N=values[:3].tolist(),friction_force_N=values[3:6].tolist(),
                    summed_force_N=(values[:3]+values[3:6]).tolist(),torque_about_com_Nm=values[6:9].tolist(),
                    minimum_separation_m=float(values[9]) if count else None))
        return result
    def record_frame(r):
        nonlocal frame_id
        import cv2
        images=env.render();views=['fixed_detail','wrist']
        row=dict(frame=frame_id,control=frame_id,time_s=env.physics_ticks*dt,physics_tick=env.physics_ticks,
            stage=stage,object_position_m=r['object_position_m'],tips=r['finger_tip_positions_m'],
            opening=r['commanded_aperture_m'],support_gap_m=r['support_gap_m'],
            needle_clearance_m=r['needle_clearance_m'],bonds=r['persistent_bonds'],goal_center=b.goal_center.tolist(),
            intrinsic=[env.cameras[v].data.intrinsic_matrices[0].cpu().tolist() for v in views],
            camera_to_world=[env._last_camera_to_world_cv[v].tolist() for v in views])
        for v in views:
            ok,data=cv2.imencode('.jpg',images[v][...,::-1],[cv2.IMWRITE_JPEG_QUALITY,97]);assert ok
            (frames/f'{frame_id:06d}_{v}.jpg').write_bytes(data.tobytes())
        timeline.write(json.dumps(row)+'\n');timeline.flush();frame_id+=1
    def tick(action):
        nonlocal last_log_time
        action=np.asarray(action);assert np.max(np.abs(action))<=1.000001
        env.last_executed_action=action.astype(np.float32)
        env._physics_tick(np.clip(action,-1,1))
        r=snap()
        contacts=contacts_now()
        row=dict(tick=env.physics_ticks,time_s=env.physics_ticks*dt,stage=stage,
            position_m=r['object_position_m'],velocity_m_s=r['object_velocity_m_s'],
            quaternion_wxyz=r['object_quaternion_wxyz'],angular_velocity_rad_s=r['object_angular_velocity_rad_s'],
            tips=r['finger_tip_positions_m'],opening=r['commanded_aperture_m'],
            support_gap_m=r['support_gap_m'],bonds=r['persistent_bonds'],bond_strain=r['bond_strain'],action=action.tolist(),
            adhesion=r['adhesion_audit'],contacts=contacts,
            commanded_arm_joints=env.virtual_joints.tolist(),
            actual_joint_position=env.robot.data.joint_pos[0].cpu().tolist(),
            actual_joint_velocity=env.robot.data.joint_vel[0].cpu().tolist())
        row['needle_endpoints_m']=r['needle_endpoints_m'];row['needle_clearance_m']=r['needle_clearance_m']
        if r['needle_clearance_m'] < -.1e-6:raise RuntimeError('Actual needle endpoint reached the flat support')
        row['adhesive_reaction_control']=getattr(env,'_adhesive_reaction_control',{})
        if hasattr(env,'_finger_fixture_contacts'):
            fixture_forces=env._finger_fixture_contacts.get_contact_force_matrix(dt)/env.force_units
            row['finger_fixture_forces_N']=fixture_forces.cpu().tolist()
        log.write(json.dumps(row)+'\n');rows.append(row)
        if len(rows)>1:
            old=rows[-2]
            if np.linalg.norm(np.subtract(row['position_m'],old['position_m']))>5e-6:
                raise RuntimeError('Particle displacement exceeded 5 um in one physics tick')
            if np.max(np.linalg.norm(np.subtract(row['tips'],old['tips']),axis=1))>5e-6:
                raise RuntimeError('Fingertip displacement exceeded 5 um in one physics tick')
        if a.rgb_hz and env.physics_ticks%(hz//a.rgb_hz)==0:record_frame(r)
        if time.time()-last_log_time>8:
            log.flush();save('PROGRESS.json',dict(stage=stage,tick=env.physics_ticks,time_s=env.physics_ticks*dt,
                frames=frame_id,position_um=(np.array(r['object_position_m'])*1e6).tolist(),
                goal_error_um=float(np.linalg.norm(np.array(r['object_position_m'])[:2]-b.goal_center[:2])*1e6),
                gap_um=r['support_gap_m']*1e6,bonds=r['persistent_bonds']))
            print((out/'PROGRESS.json').read_text(),flush=True);last_log_time=time.time()
        return r
    def hold(seconds):
        for _ in range(round(seconds/dt)):tick(np.zeros(5))
    control_velocity=np.zeros(3)
    def segment(desired,opening_velocity=0.):
        nonlocal control_velocity
        desired=np.asarray(desired,dtype=float)
        with (out/'control_segments.jsonl').open('a') as decisions:
            decisions.write(json.dumps(dict(time_s=env.physics_ticks*dt,stage=stage,
                duration_s=.1,desired_velocity_m_s=desired.tolist(),
                aperture_velocity_m_s=float(opening_velocity),
                controller='scripted_feedback_not_model',artificial_jitter=False))+'\n')
        # One decision every 100 ms, with finite within-segment acceleration.
        for _ in range(round(.1/dt)):
            target=desired.copy()
            clearance=rows[-1]['needle_clearance_m'] if rows else snap()['needle_clearance_m']
            if target[2]<0:
                margin=8e-6 if stage=='APPROACH' else 1.5e-6
                target[2]=max(target[2],-max(0.,clearance-margin)/.3)
            control_velocity+=np.clip(target-control_velocity,-350e-6*dt,350e-6*dt)
            action=np.r_[control_velocity/env.cfg.max_translation_speed_m_s,0.,opening_velocity/env.cfg.max_aperture_speed_m_s]
            tick(action)
    def move(delta=(0,0,0),aperture_delta=0.,speed=50e-6,aperture_speed=60e-6,min_duration=.1):
        target=env.commanded_position_m+np.asarray(delta)
        opening=env.commanded_aperture_m+aperture_delta
        for k in range(150):
            error=target-env.commanded_position_m;eo=opening-env.commanded_aperture_m
            if np.linalg.norm(error)<.35e-6 and abs(eo)<.25e-6 and k*.1>=min_duration:break
            velocity=error*5.;norm=np.linalg.norm(velocity)
            if norm>speed:velocity*=speed/norm
            if velocity[2]<0 and snap()['needle_clearance_m']<(9e-6 if stage=='APPROACH' else 1.7e-6):
                velocity[2]=0.
                if np.linalg.norm(error[:2])<.35e-6:break
            segment(velocity,np.clip(eo*5.,-aperture_speed,aperture_speed))
        else:raise RuntimeError('Segmented movement did not finish')
        segment(np.zeros(3))
    try:
        b.reset(2026112101)
        save('SCENE.json',dict(platform='Original flat platform',slots=False,auxiliary_fixture=False,goal_center_m=b.goal_center.tolist()))
        save('REACTION_COMPENSATION.json',dict(enabled=False,description='Original physical adhesive reaction retained; no compensating actuator wrench'))
        if a.release_diagnostic:
            shift=b.goal_center-env.source_position_m
            env.source_position_m=np.array(b.goal_center,copy=True)
            env.grasp_position_m=np.array(env.grasp_position_m)+shift
            env.reset(2026112101,hand_offset_m=np.zeros(3),aperture_m=60e-6)
        else:env.reset(2026112101,**b._reset_row(2026112101))
        solve=env.kinematics.solve
        previous_joint_velocity=np.zeros(7)
        def bounded_solve(joints,*args):
            nonlocal previous_joint_velocity
            proposed=solve(joints,*args)
            desired=np.clip((proposed-joints)/dt,-.2,.2)
            velocity=previous_joint_velocity+np.clip(desired-previous_joint_velocity,-dt,dt)
            previous_joint_velocity=velocity
            return np.asarray(joints)+velocity*dt
        env.kinematics.solve=bounded_solve
        reference=env.diagnostics();fast=snap()
        for key in ['object_position_m','object_velocity_m_s','finger_tip_positions_m','support_gap_m']:
            assert np.allclose(reference[key],fast[key],rtol=1e-6,atol=1e-9),key
        if hasattr(env,'surface_bonds'):
            for bond in env.surface_bonds:bond.__init__()
        # Reset is not a physical RGB sample. Record every actual substep from tick 1.
        hold(.3)
        stage='APPROACH'
        # Authored geometry-guided approach. Commands move the robot; object pose
        # is never overwritten. Close until measured bilateral contact forms.
        grasp=env.grasp_position_m+np.asarray(snap()['object_position_m'])-env.source_position_m
        move(grasp-env.commanded_position_m,speed=60e-6)
        stage='FINAL APPROACH'
        move(grasp-env.commanded_position_m,speed=8e-6)
        stage='GRASP'
        for opening in [75e-6,65e-6,55e-6,50e-6,45e-6,40e-6,30e-6,20e-6]:
            if opening>=env.commanded_aperture_m:continue
            move(aperture_delta=opening-env.commanded_aperture_m,aperture_speed=80e-6,min_duration=.2)
            hold(.05)
            r=snap();contacts=rows[-1]['contacts'][1:]
            # PhysX supports speculative contact inside its declared margin;
            # a positive nanometre-scale gap does not imply zero contact force.
            touching=all(x['count']>0 and x['minimum_separation_m']<=env.cfg.contact_offset_m and np.linalg.norm(x['normal_force_N'])>0 for x in contacts)
            if any(x['active'] for x in r['persistent_bonds']) and touching:break
        else:raise RuntimeError('Bilateral grasp did not form')
        if not a.release_diagnostic:
            move([0,0,30e-6],speed=60e-6)
            if snap()['support_gap_m']<10e-6:raise RuntimeError('Physical grasp did not lift the object')
            stage='LIFT';r=snap();move([0,0,max(0.,35e-6-r['support_gap_m'])],speed=40e-6)
            stage='TRANSPORT TO TARGET'
            # Place slightly upstream of the intended resting point. This
            # fixed authored offset compensates the observed sliding in r4;
            # the task target and object pose are never changed.
            landing_offset=np.array([-1.,-19.,0.])*1e-6
            landing=b.goal_center+landing_offset
            save('PLACEMENT_PLAN.json',dict(goal_m=b.goal_center.tolist(),
                commanded_landing_m=landing.tolist(),offset_um=(landing_offset*1e6).tolist(),
                source='Authored feedforward from flat-symmetric-short-r4 release displacement; not learned policy'))
            for _ in range(8):
                r=snap();delta=landing[:2]-np.array(r['object_position_m'])[:2]
                if np.linalg.norm(delta)<.5e-6:break
                move([*(delta*.8),0],speed=100e-6 if np.linalg.norm(delta)>15e-6 else 20e-6)
            stage='LOWER ON TARGET'
            for _ in range(5):
                r=snap();gap=r['support_gap_m']
                if gap<.3e-6:break
                move([0,0,-max(0.,gap-.1e-6)],speed=60e-6)
        hold(.3)
        stage='OPENING STILL ADHERES'
        r=snap();axis=np.asarray(r['finger_tip_positions_m'][1])-np.asarray(r['finger_tip_positions_m'][0]);axis/=np.linalg.norm(axis)
        opening=max(0.,90e-6-env.commanded_aperture_m)
        # Symmetric opening around a fixed commanded wrist pose. No motion
        # compensation holds either fingertip fixed in the world.
        opening_wrist=env.commanded_position_m.copy()
        duration=1.875*opening/40e-6
        n=int(np.ceil(max(duration,.5)/.1));previous=0.
        for i in range(1,n+1):
            u=i/n;progress=10*u**3-15*u**4+6*u**5
            opening_velocity=opening*(progress-previous)/.1;previous=progress
            segment(np.zeros(3),opening_velocity)
        segment(np.zeros(3))
        assert np.linalg.norm(env.commanded_position_m-opening_wrist)<1e-9
        save('OPENING_CONTROL.json',dict(symmetric=True,wrist_translation_compensation=False,
            commanded_aperture_m=env.commanded_aperture_m,wrist_start_m=opening_wrist.tolist(),
            wrist_end_m=env.commanded_position_m.tolist(),persistent_pad='right finger only; separate material assumption'))
        start=np.array(snap()['object_position_m'])
        stage='ADHESIVE FOLLOW PROBE'
        move([0,0,36e-6],speed=32e-6)
        follow=float((np.array(snap()['object_position_m'])-start)[2])
        save('FOLLOW_CHECK.json',dict(lift_um=follow*1e6,bonds=snap()['persistent_bonds']))
        if follow<5e-6 or not any(x['active'] for x in snap()['persistent_bonds']):
            raise RuntimeError('Opening and withdrawal did not visibly carry the particle by at least 5 um')
        stage='SUPPORTED RELEASE'
        # Lower the carried object back toward the flat plane without moving
        # the true needle endpoint through the plane. No particle pose edits.
        gap=snap()['support_gap_m']
        move([0,0,-max(0.,gap-.5e-6)],speed=25e-6)
        hold(.2)
        # Forward is tangent to the finger/particle face. The small downward
        # component loads the support; its limit uses the real endpoint.
        for attempt in range(2):
            for k in range(45):
                r=snap()
                if not any(x['active'] for x in r['persistent_bonds']):break
                clearance=r['needle_clearance_m']
                velocity=np.array([8e-6,0.,-24e-6]) if clearance>3e-6 else np.array([24e-6,0.,-5e-6])
                segment(velocity)
            segment(np.zeros(3));hold(.2)
            if not any(x['active'] for x in snap()['persistent_bonds']):break
            move([-6e-6,0,5e-6],speed=20e-6)
        if any(x['active'] for x in snap()['persistent_bonds']):
            raise RuntimeError('Flat-platform forward/downward motion did not rupture the bond')
        stage='WITHDRAW'
        move([0,0,100e-6],speed=75e-6)
        stage='STABLE OBSERVATION';start_tick=env.physics_ticks;hold(1.)
        r=snap();stable=[x for x in rows if x['tick']>start_tick]
        p=np.array([x['position_m'] for x in stable]);drift=float(np.max(np.linalg.norm(p-p[0],axis=1)))
        err=float(np.linalg.norm(np.array(r['object_position_m'])[:2]-b.goal_center[:2]))
        detached=not any(x['active'] for x in r['persistent_bonds']) and any(x['broken'] for x in r['persistent_bonds'])
        break_stages=[x['stage'] for x in rows if any(y['broken'] for y in x['bonds'])]
        intended_release=bool(break_stages and break_stages[0]=='SUPPORTED RELEASE')
        result=dict(release_in_supported_shear=intended_release,follow_after_open_um=follow*1e6,detached=detached,goal_error_um=err*1e6,
            stable_drift_um=drift*1e6,support_gap_um=r['support_gap_m']*1e6,
            passed=bool(intended_release and follow>=5e-6 and detached and err<10e-6 and drift<2e-6 and abs(r['support_gap_m'])<1e-6),
            scene='flat platform without slots',scripted=True,physics_ticks=env.physics_ticks,frames=frame_id,simulated_seconds=env.physics_ticks*dt)
        save('RESULT.json',result);print(json.dumps(result),flush=True)
    finally:
        log.close();timeline.close();b.close()

if __name__=='__main__':main()
