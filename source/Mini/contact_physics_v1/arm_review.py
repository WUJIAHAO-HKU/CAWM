"""Recorded native Mini scene inspection. No training or model adapter."""
import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import threading
import signal
import importlib.util
import socket

class ReviewPaused(RuntimeError):
    """User-requested bounded-run checkpoint, distinct from a simulator failure."""

def concurrent_resources(other_run):
    sample=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()[0]
    free,util=[float(x.strip()) for x in sample.split(',')]
    mem={line.split(':')[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    available=mem['MemAvailable'];cgroups=[]
    for base,limit_name,used_name in [('/sys/fs/cgroup','memory.max','memory.current'),('/sys/fs/cgroup/memory','memory.limit_in_bytes','memory.usage_in_bytes')]:
        try:
            limit=(Path(base)/limit_name).read_text().strip()
            if limit!='max':
                used=int((Path(base)/used_name).read_text());stats=dict(line.split() for line in (Path(base)/'memory.stat').read_text().splitlines())
                inactive=int(stats.get('total_inactive_file',stats.get('inactive_file',0)))
                active=int(stats.get('total_active_file',stats.get('active_file',0)))
                dirty=int(stats.get('total_dirty',stats.get('file_dirty',stats.get('dirty',0))))
                # Linux can reclaim clean file cache. Reserve half the active
                # file pages for the existing workload; never count anon/shmem.
                reclaimable=max(0,inactive+active//2-dirty)
                available=min(available,int(limit)-used+reclaimable)
                cgroups.append(dict(limit_bytes=int(limit),usage_bytes=used,inactive_file_bytes=inactive,active_file_bytes=active,conservative_reclaimable_file_bytes=reclaimable))
        except (FileNotFoundError,ValueError):pass
    phase=json.loads((Path(other_run)/'status.json').read_text()).get('phase')
    return dict(gpu_free_mib=free,gpu_utilization_percent=util,ram_available_gib=available/2**30,cgroup_memory=cgroups,other_phase=phase)

def main():
    from lifecycle import install_signal_handlers
    install_signal_handlers()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project',default='/opt/data/private/qawm_assembly')
    p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['inspect','pick-place','grip-release','adhesion-showcase','contact-probe','collect-exploration'],default='inspect')
    p.add_argument('--episodes',type=int,default=8)
    p.add_argument('--episode-steps',type=int,default=24)
    p.add_argument('--collection-seed',type=int,default=202610291)
    p.add_argument('--collection-curriculum',choices=['wide-v1','near-contact-v1'],default='wide-v1')
    p.add_argument('--collection-reference-settings-sha256')
    p.add_argument('--collection-operating-envelope',choices=['local-contact-v1'])
    p.add_argument('--collection-robot-cad',type=Path)
    p.add_argument('--data-split',choices=['train','prediction_holdout','dev','test','pilot'],default='train')
    p.add_argument('--scene-qualification',type=Path)
    p.add_argument('--needle-sdf-resolution',type=int,choices=[1024,2048],default=1024)
    p.add_argument('--finger-cfm-scale',type=float)
    p.add_argument('--finger-inertial-model',choices=['legacy','mesh-composite'],default='legacy')
    p.add_argument('--arm-servo-mode',choices=['ideal-reference','dynamic-drive'],default='ideal-reference')
    p.add_argument('--physics-hz',type=int,default=1000)
    p.add_argument('--object-shape',choices=['cube','sphere'],default='cube')
    p.add_argument('--support-cube-size-um',type=float,default=350.)
    p.add_argument('--ball-radius-um',type=float,default=25.)
    p.add_argument('--table-collision',choices=['native-convex','analytic-box','triangle-mesh'],default='analytic-box')
    p.add_argument('--initial-gap-um',type=float,default=.1)
    p.add_argument('--velocity-iterations',type=int,default=1)
    p.add_argument('--close-hold-steps',type=int,default=10,help='Prespecified diagnostic closure dwell; no truth-feedback control')
    p.add_argument('--release-hold-steps',type=int,default=10,help='Prespecified opening dwell before retreat')
    p.add_argument('--support-check-steps',type=int,default=0,help='Isolated diagnostic precheck; abort unstable support before grasp')
    p.add_argument('--physics-rate-contact-audit',action='store_true',help='Isolated per-physics-tick minimum separation summaries')
    p.add_argument('--adapter-check',action='store_true',help='Validate real RGB/robot adapter and static marker reprojection')
    p.add_argument('--finger-contact-diagnostics',action='store_true',help='Isolated truth audit saved outside model observations')
    p.add_argument('--adhesion-mode',choices=['off','synthetic-finite-range'],default='off')
    p.add_argument('--adhesion-range-um',type=float,default=.5,help='Synthetic cohesive range used by the scene diagnostic')
    p.add_argument('--finger-adhesion-peak-nn',type=float,default=4.,help='Synthetic peak adhesion per finger in nN')
    p.add_argument('--table-adhesion-peak-nn',type=float,default=2.,help='Synthetic peak support adhesion in nN')
    p.add_argument('--closed-aperture-um',type=float,default=52.508729)
    p.add_argument('--release-aperture-um',type=float,help='Opening used during release/retreat; defaults to object width plus 100um')
    p.add_argument('--contact-offset-um',type=float,default=.1)
    p.add_argument('--release-speed-um-s',type=float,default=200.,help='Prespecified aperture opening command speed')
    p.add_argument('--stop-at-epoch',type=float,help='Finish at next captured control-step boundary after this wall-clock deadline')
    p.add_argument('--queue-seconds',type=int,default=600)
    p.add_argument('--concurrent-review',action='store_true',help='Explicit user-authorized scene-only concurrency; never latency measurement')
    p.add_argument('--other-run',type=Path)
    args=p.parse_args();root=Path(args.project).resolve();out=Path(args.output).resolve()
    if args.close_hold_steps<0 or args.release_hold_steps<0:p.error('Diagnostic dwell steps must be nonnegative')
    if args.collection_operating_envelope and args.mode!='collect-exploration':p.error('Operating envelope is an explicit diagnostic-collection option, never a Task2 benchmark default')
    out.mkdir(parents=True,exist_ok=False)
    status=dict(phase='preflight',pid=os.getpid(),mode=args.mode,training=False,started=time.time())
    def save():
        tmp=out/'status.json.tmp';tmp.write_text(json.dumps(status,indent=2));tmp.replace(out/'status.json')
    save()
    monitor_stop=threading.Event();cancel_requested=threading.Event()
    concurrent_phases={'PPO_training','evaluation','waiting_for_Smol_or_GPU','fitting',
        'CUDA_smoke','building_expanded_causal_banks','expanded_diagnostics','development_SR',
        'waiting_for_GPU_idle','complete'}
    def check_cancel():
        if (out/'STOP_REQUESTED.json').exists():raise ReviewPaused('Explicit owner stop request at safe control boundary')
        if args.stop_at_epoch is not None and time.time()>=args.stop_at_epoch:
            raise ReviewPaused('User-requested wall-clock pause reached at safe checkpoint')
        if cancel_requested.is_set():raise RuntimeError('Concurrent resource/phase guard requested preview stop; see concurrent-stop-reason.json')
    if args.concurrent_review:
        if args.other_run is None:raise ValueError('Concurrent review requires monitored other run')
        resources=concurrent_resources(args.other_run)
        if resources['gpu_free_mib']<16000 or resources['ram_available_gib']<16 or resources['gpu_utilization_percent']>70 or resources['other_phase'] not in concurrent_phases:
            status.update(phase='resource_admission_rejected',resource_preflight=resources,ended=time.time());save()
            raise RuntimeError('Concurrent admission not satisfied: '+str(resources))
        status.update(concurrency_authorization='User 2026-10-28: continue with existing training when GPU/RAM suffice',resource_preflight=resources,latency_measurement=False,
            exclusive_profile_guaranteed=False,concurrent_timing_results_valid=False);save()
        def monitor():
            while not monitor_stop.wait(2):
                try:
                    sample=concurrent_resources(args.other_run)
                    with (out/'concurrent-resource-log.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),**sample))+'\n')
                    if sample['gpu_free_mib']<4000 or sample['ram_available_gib']<8 or sample['other_phase'] not in concurrent_phases:
                        cancel_requested.set();(out/'concurrent-stop-reason.json').write_text(json.dumps(sample,indent=2));os.kill(os.getpid(),signal.SIGTERM);return
                except Exception as exc:
                    cancel_requested.set();(out/'concurrent-stop-reason.json').write_text(json.dumps({'monitor_error':repr(exc)}));os.kill(os.getpid(),signal.SIGTERM);return
        threading.Thread(target=monitor,daemon=True).start()
    lease_hash=hashlib.sha256(str(root/'runs/mini-modality-online-GPU-lease').encode()).hexdigest()[:16]
    lease=Path('/tmp/qawm-mini-modal-runtime')/lease_hash/'queue.lock';lease.parent.mkdir(parents=True,exist_ok=True)
    if args.concurrent_review:lease=lease.with_name('native-scene-concurrent-review.lock')
    with lease.open('a') as lock:
        deadline=time.monotonic()+args.queue_seconds
        while True:
            if args.stop_at_epoch is not None and time.time()>=args.stop_at_epoch:
                status.update(phase='paused',pause_reason='User deadline reached while queued; simulation not started',ended=time.time());save();return
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                status.update(phase='waiting_gpu_lease');save()
                if time.monotonic()>deadline:
                    status.update(phase='failed',error='GPU lease deadline',ended=time.time());save();raise TimeoutError('GPU lease deadline')
                time.sleep(5)
        occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        while occupied and not args.concurrent_review:
            status.update(phase='waiting_gpu_idle',occupied=occupied);save()
            if time.monotonic()>deadline:
                status.update(phase='failed',error='GPU idle admission deadline',ended=time.time());save()
                raise TimeoutError('GPU occupied until bounded admission deadline: '+occupied)
            time.sleep(2)
            occupied=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).strip()
        status.update(phase='starting',gpu_idle_preflight=not bool(occupied),lease=str(lease),concurrent_review=args.concurrent_review);save()
        snapshots=out/'scene-source';snapshots.mkdir();hashes={}
        for f in Path(__file__).parent.glob('*.py'):
            shutil.copy2(f,snapshots/f.name);hashes[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        if args.adapter_check or args.mode=='collect-exploration':
            destination=snapshots/'native_model';destination.mkdir()
            for f in (Path(__file__).parent/'native_model').glob('*.py'):
                shutil.copy2(f,destination/f.name)
                hashes['native_model/'+f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        assets={}
        for name in ['Mini/assets/runtime/franka_mini.usd','Mini/assets/runtime/table/table.usd','Mini/assets/manifest.json','Mini/config.yaml','Mini/kinematics.py']:
            assets[name]=hashlib.sha256((root/name).read_bytes()).hexdigest()
        (out/'source-hashes.json').write_text(json.dumps(dict(code=hashes,assets=assets),indent=2))
        hardware=dict(hostname=socket.gethostname(),captured_epoch=time.time(),
            GPU=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,memory.total',
                '--format=csv,noheader'],text=True).strip(),
            clock_scope='Wall time is diagnostic only; no latency qualification')
        (out/'hardware.json').write_text(json.dumps(hardware,indent=2))
        app=env=None;recorders=[];rows=[]
        try:
            from isaaclab.app import AppLauncher
            runtime=Path('/tmp/qawm-contact-arm-runtime')/str(os.getpid());runtime.mkdir(parents=True)
            original=root/'envs/isaac-glibc235/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/user.config.json'
            shutil.copyfile(original,runtime/'user.config.json')
            kit='--allow-root --/log/file='+str(out/'isaac.kit.log')+' --portable-root '+str(runtime)
            kit+=' --/app/userConfigPath='+str(runtime/'user.config.json')+' --/app/settings/persistent=false'
            kit+=' --/UJITSO/datastore/localCachePath='+str(runtime/'DerivedDataCache')+' --/UJITSO/datastore/allowHubDataStore=false'
            app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0','kit_args':kit});install_signal_handlers();check_cancel()
            sys.path.insert(0,str(root/'Mini'))
            # Load the captured package, not mutable canonical files that may
            # change during the several-minute renderer startup.
            package_spec=importlib.util.spec_from_file_location('contact_physics_v1',snapshots/'__init__.py',
                submodule_search_locations=[str(snapshots)])
            package=importlib.util.module_from_spec(package_spec)
            sys.modules['contact_physics_v1']=package;package_spec.loader.exec_module(package)
            from contact_physics_v1.arm_config import ArmSceneConfig
            from contact_physics_v1.arm_environment import ArmBallEnv
            from contact_physics_v1.recorder import TestVideoRecorder
            import numpy as np
            from PIL import Image
            changed=[name for name,digest in hashes.items() if hashlib.sha256((snapshots/name).read_bytes()).hexdigest()!=digest]
            if changed:raise RuntimeError('Captured source changed: '+str(changed))
            cfg=ArmSceneConfig(project_root=str(root),arm_servo_mode=args.arm_servo_mode,finger_inertial_model=args.finger_inertial_model,physics_rate_contact_audit=args.physics_rate_contact_audit,adhesion_mode=args.adhesion_mode,adhesion_range_m=args.adhesion_range_um*1e-6,finger_adhesion_peak_n=args.finger_adhesion_peak_nn*1e-9,table_adhesion_peak_n=args.table_adhesion_peak_nn*1e-9,closed_aperture_m=args.closed_aperture_um*1e-6,contact_offset_m=args.contact_offset_um*1e-6,physics_hz=args.physics_hz,object_shape=args.object_shape,support_cube_size_m=args.support_cube_size_um*1e-6,ball_radius_m=args.ball_radius_um*1e-6,table_collision_mode=args.table_collision,initial_ball_gap_m=args.initial_gap_um*1e-6,solver_velocity_iterations=args.velocity_iterations,needle_sdf_resolution=args.needle_sdf_resolution,finger_cfm_scale=args.finger_cfm_scale).validate()
            profile_start=getattr(sys,'_qawm_scene_profile_after_startup',None)
            if callable(profile_start):profile_start()
            env=ArmBallEnv(cfg);check_cancel();manifest=cfg.manifest()
            if args.mode=='contact-probe':
                # A disclosed physically ungrasped diagnostic reset shortens
                # the approach only; all subsequent object motion is physics.
                env.reset(seed=31,hand_offset_m=np.zeros(3),aperture_m=100e-6)
            if callable(getattr(env,'manifest',None)):manifest.update(env.manifest())
            from contact_physics_v1.effective_physics import save_effective_physics
            manifest['effective_physics']=save_effective_physics(env,out/'effective-physics.json')
            manifest['native_asset_metadata']=env.manifest if isinstance(getattr(env,'manifest',None),dict) else {}
            (out/'scene-manifest.json').write_text(json.dumps(manifest,indent=2))
            if args.mode=='collect-exploration':
                from contact_physics_v1.collect_native import collect
                qualification=(json.loads(args.scene_qualification.read_text())
                    if args.scene_qualification else None)
                status.update(phase='collecting',collection_policy='random_exploration');save()
                result=collect(env,cfg,out,episodes=args.episodes,steps=args.episode_steps,
                    seed=args.collection_seed,split=args.data_split,qualification=qualification,
                    curriculum=args.collection_curriculum,reference_settings_sha256=args.collection_reference_settings_sha256,
                    operating_envelope=args.collection_operating_envelope,robot_cad=args.collection_robot_cad,
                    qualification_source=args.scene_qualification,
                    check_cancel=check_cancel)
                (out/'collection-report.json').write_text(json.dumps(result,indent=2))
                status.update(phase='complete',result=result,ended=time.time());save()
                return
            videos=root/'Mini/new_data/contact_physics_v1/videos'
            for suffix,labels in [('overview',('MINI ARM + TABLE','FIXED GRASP DETAIL')),('wrist',('WRIST','FIXED GRASP DETAIL'))]:
                recorder=TestVideoRecorder(videos,out.name+'-'+suffix,hashes,manifest,view_labels=labels)
                recorder.start(args.mode+'-review',cfg.control_hz,10.);recorders.append(recorder)
            rows=[]
            def capture(phase):
                images=env.render();d=env.diagnostics();d['phase']=phase;rows.append(d)
                if args.finger_contact_diagnostics and env.physics_ticks>0:
                    with (out/'finger-contacts.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(step=env.step_count,phase=phase,**env.finger_contact_diagnostic()))+'\n')
                for recorder,views in zip(recorders,[('overview','fixed_detail'),('wrist','fixed_detail')]):
                    recorder.phase=args.mode+' / '+phase
                    recorder.capture(np.stack([images[n] for n in views]),episode_id=0,step=env.step_count,physics_tick=env.physics_ticks,sim_time_s=env.physics_ticks/cfg.physics_hz)
                if phase not in captured:
                    captured.add(phase)
                    for name,image in images.items():Image.fromarray(image).save(out/(phase+'-'+name+'.png'))
                status.update(phase='running',diagnostic_phase=phase,steps=env.step_count);save()
                with (out/'diagnostics-live.jsonl').open('a') as stream:stream.write(json.dumps(d)+'\n')
                check_cancel()
            captured=set();capture('initial')
            if args.adapter_check:
                from contact_physics_v1.native_model.adapter import NativeArmObservationAdapter
                from contact_physics_v1.visual_measurements import camera_marker_audit
                adapter=NativeArmObservationAdapter()
                observation=adapter.observe(env)
                audit=camera_marker_audit(env,observation,env.render())
                audit['public_fields']=sorted(observation.__dict__)
                audit['observation_shapes']={key:list(value.shape) for key,value in observation.__dict__.items()}
                (out/'camera-adapter-audit.json').write_text(json.dumps(audit,indent=2))
                if not audit['passed']:
                    raise RuntimeError('Static marker/camera reprojection failed; inspect camera-adapter-audit.json')
            protocol=dict(scope='Prespecified scripted scene diagnostic; no learned policy, no training demonstrations',mode=args.mode,ball_radius_m=cfg.ball_radius_m,
                release_aperture_speed_m_s=args.release_speed_um_s*1e-6,finger_contact_diagnostics=args.finger_contact_diagnostics,
                safe_pause_epoch=args.stop_at_epoch)
            (out/'review-protocol.json').write_text(json.dumps(protocol,indent=2))
            if args.support_check_steps:
                origin=np.asarray(rows[0]['object_position_m'])
                checks=[]
                for _ in range(args.support_check_steps):
                    env.step(np.zeros(5));capture('support-precheck')
                    d=rows[-1]
                    checks.append(dict(horizontal_shift_m=float(np.linalg.norm(np.asarray(d['object_position_m'])[:2]-origin[:2])),
                        speed_m_s=float(np.linalg.norm(d['object_velocity_m_s'])),gap_m=d['table_gap_m']))
                support=dict(scope='Diagnostic readiness gate, not learned input or physical qualification',
                    steps=args.support_check_steps,max_horizontal_shift_m=max(x['horizontal_shift_m'] for x in checks),
                    max_speed_m_s=max(x['speed_m_s'] for x in checks),
                    min_gap_m=min(x['gap_m'] for x in checks),
                    thresholds=dict(horizontal_shift_m=1e-6,speed_m_s=1e-6,penetration_m=.1e-6))
                support['passed']=support['max_horizontal_shift_m']<=1e-6 and support['max_speed_m_s']<=1e-6 and support['min_gap_m']>=-.1e-6
                (out/'support-precheck.json').write_text(json.dumps(support,indent=2))
                if not support['passed']:raise RuntimeError('Support diagnostic gate failed; no grasp motion executed')
            if args.mode=='inspect':
                for _ in range(12):env.step(np.zeros(5));capture('idle')
            else:
                offset=np.array([0.,0.,env.grasp_reference_offset_z_m])
                source=np.asarray(env.source_position_m)+offset;target=np.asarray(env.target_position_m)+offset;lift=300e-6
                initial_opened=2*cfg.ball_radius_m+100e-6
                opened=(args.release_aperture_um*1e-6 if args.release_aperture_um is not None else initial_opened);closed=cfg.closed_aperture_m
                stages=[('settle',source+[0,0,lift],initial_opened,5),('approach',source,initial_opened,5),
                    ('close',source,closed,args.close_hold_steps),('lift',source+[0,0,lift],closed,5),
                    ('transport',target+[0,0,lift],closed,5),('lower',target,closed,5),
                    ('release',target,opened,args.release_hold_steps),('retreat',target+[0,0,lift],opened,10)]
                schedule_start=source+[0,0,lift]
                if args.mode=='contact-probe':
                    initial_opened=100e-6;opened=80e-6
                    stages=[('contact-settle',source,initial_opened,2),
                        ('close',source,closed,3),('probe-lift',source+[0,0,20e-6],closed,2),
                        ('probe-release',source+[0,0,20e-6],opened,3),
                        ('probe-retreat',source+[0,0,40e-6],opened,2)]
                    schedule_start=source
                    protocol.update(reset='declared near-source ungrasped reset, 100um opening',
                        scope='Prespecified short contact/adhesion diagnostic only; never training demonstrations or learned SR')
                if args.mode=='grip-release':
                    stages=[(n,(source if n in ('lower','release') else source+[0,0,lift]) if n not in ('approach','close') else source,ap,hold) for n,pos,ap,hold in stages if n!='transport']
                elif args.mode=='adhesion-showcase':
                    # Same fixed action for dry and adhesive comparison: open
                    # only slightly in the air, then lift the gripper farther.
                    # The adhesive run should keep the cube with the tips;
                    # the dry run should drop it back to the support.
                    stages=[('settle',source+[0,0,lift],initial_opened,5),
                        ('approach',source,initial_opened,5),
                        ('close',source,closed,args.close_hold_steps),
                        ('lift-closed',source+[0,0,lift],closed,15),
                        ('open-in-air',source+[0,0,lift],opened,args.release_hold_steps),
                        ('retreat-open',source+[0,0,lift+150e-6],opened,20)]
                protocol['stages']=[dict(phase=n,position_m=pos.tolist(),aperture_m=ap,settle_steps=hold) for n,pos,ap,hold in stages]
                (out/'review-protocol.json').write_text(json.dumps(protocol,indent=2))
                from contact_physics_v1.review_schedule import build_schedule
                schedule=build_schedule(stages,schedule_start,initial_opened,cfg,args.release_speed_um_s*1e-6)
                encoded=json.dumps(schedule,sort_keys=True,separators=(',',':'))
                protocol.update(schedule_version='frozen-control-v1',action_schedule_sha256=hashlib.sha256(encoded.encode()).hexdigest(),action_count=len(schedule))
                (out/'action-schedule.json').write_text(encoded)
                (out/'review-protocol.json').write_text(json.dumps(protocol,indent=2))
                for command in schedule:
                    env.step(np.asarray(command['action']));capture(command['phase'])
            report=dict(scope=protocol['scope'],scene_review_complete=True,physical_qualification_passed=False,training_started=False,initial=rows[0],final=rows[-1],control_steps=env.step_count)
            (out/'diagnostics.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            (out/'first-tick-diagnostics.json').write_text(json.dumps(env.first_tick_diagnostics,indent=2))
            (out/'report.json').write_text(json.dumps(report,indent=2))
            status.update(phase='complete',report='report.json')
        except ReviewPaused as exc:
            status.update(phase='paused',pause_reason=str(exc),last_captured_step=rows[-1]['step'] if rows else None)
        except BaseException:
            status.update(phase='failed',error=traceback.format_exc());raise
        finally:
            monitor_stop.set()
            if rows and not (out/'diagnostics.jsonl').exists():
                (out/'diagnostics-partial.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
            if env is not None and not (out/'first-tick-diagnostics.json').exists():
                (out/'first-tick-diagnostics.json').write_text(json.dumps(env.first_tick_diagnostics,indent=2))
            records=[];cleanup_errors=[]
            for recorder in recorders:
                if status.get('phase')=='paused' and recorder.current is not None:
                    recorder.current.update(run_status='paused',test_sequence_complete=False,
                        pause_reason=status.get('pause_reason'))
                try:recorder.close(status.get('error'))
                except Exception as exc:cleanup_errors.append('recorder: '+repr(exc))
                records.extend(recorder.records)
            (out/'videos.json').write_text(json.dumps(records,indent=2))
            profile_callback=getattr(sys,'_qawm_scene_profile_before_cleanup',None)
            if callable(profile_callback):
                save();profile_callback()
            if env is not None:
                try:env.close()
                except Exception as exc:cleanup_errors.append('environment: '+repr(exc))
            if cleanup_errors:status.update(phase='failed',cleanup_errors=cleanup_errors)
            status.update(artifacts_finalized=True,ended=time.time(),cleanup='app_close_pending');save()
            if app is not None:app.app.close()
            status.update(cleanup='returned');save()

if __name__=='__main__':main()
