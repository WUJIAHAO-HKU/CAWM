"""Server-only real Isaac validation/collection entrypoint. Holds shared GPU lease."""
import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def main():
    from lifecycle import install_signal_handlers,finalize
    install_signal_handlers()
    p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--output',required=True)
    p.add_argument('--mode',choices=['smoke','qualify','contact_probe','lift_probe','collect','evaluate','selector-train'],default='smoke')
    p.add_argument('--video-root');p.add_argument('--queue-seconds',type=int,default=3600);p.add_argument('--physics-hz',type=int,default=1000);p.add_argument('--seed',type=int,default=26010000)
    p.add_argument('--gate-root');p.add_argument('--checkpoint');p.add_argument('--model-mode',default='hybrid');p.add_argument('--package-name');p.add_argument('--budget',choices=['low','high'],default='low');p.add_argument('--fixed-costs');p.add_argument('--source-manifest');p.add_argument('--episodes',type=int,default=1);p.add_argument('--steps',type=int,default=10)
    args=p.parse_args()
    if args.mode in ['evaluate','selector-train']:
        from qawm_assembly.contact_physics_v1.runtime_hooks import preflight
        preflight(args)
    if args.mode=='collect':
        from qawm_assembly.contact_physics_v1.gates import require
        if not args.gate_root:raise RuntimeError('--gate-root required')
        from qawm_assembly.contact_physics_v1.runtime import source_manifest
        manifest=json.loads((Path(args.gate_root)/'source-manifest.json').read_text())
        if source_manifest(args.project)['sha256']!=manifest['sha256']:raise RuntimeError('Active source differs from collection gate snapshot')
        require(args.gate_root,'collect',manifest['sha256'])
    root=Path(args.project).resolve();out=Path(args.output).resolve()
    if (out/'report.json').exists():raise FileExistsError('Completed run output must remain immutable')
    out.mkdir(parents=True,exist_ok=True)
    lease_hash=hashlib.sha256(str(root/'runs/mini-modality-online-GPU-lease').encode()).hexdigest()[:16]
    lease=Path('/tmp/qawm-mini-modal-runtime')/lease_hash/'queue.lock';lease.parent.mkdir(parents=True,exist_ok=True)
    status=dict(phase='preflight',pid=os.getpid(),mode=args.mode,lease=str(lease),started=time.time())
    def save_status():
        temporary=out/'status.json.tmp';temporary.write_text(json.dumps(status,indent=2));temporary.replace(out/'status.json')
    save_status()
    with lease.open('a') as lock:
        deadline=time.monotonic()+args.queue_seconds
        while True:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                break
            except BlockingIOError:
                status.update(phase='waiting_gpu_lease',updated=time.time());save_status()
                if time.monotonic()>=deadline:raise TimeoutError('Shared GPU lease wait exceeded bounded queue deadline')
                time.sleep(5)

        processes=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True).stdout.strip()
        if processes:raise RuntimeError('GPU occupied; no simulator launched: '+processes)
        status.update(phase='starting',gpu_idle_preflight=True);save_status()
        import shutil
        source_copy=out/'scene-source';source_copy.mkdir(exist_ok=False)
        source_hashes={}
        for file in sorted(Path(__file__).resolve().parent.glob('*.py')):
            source_hashes[file.name]=hashlib.sha256(file.read_bytes()).hexdigest()
            shutil.copyfile(file,source_copy/file.name)
        (out/'scene-source-hashes.json').write_text(json.dumps(source_hashes,indent=2))
        app=env=recorder=None
        try:
            from isaaclab.app import AppLauncher
            import shutil
            runtime=Path('/tmp/qawm-contact-runtime')/str(os.getpid());runtime.mkdir(parents=True)
            candidates=[root/'envs/isaac-glibc235/lib/python3.11/site-packages/isaacsim/kit/data/Kit/Isaac-Sim/5.1/user.config.json']
            if os.environ.get('ISAAC_USER_CONFIG'):
                candidates.append(Path(os.environ['ISAAC_USER_CONFIG']))
            original=next((candidate for candidate in candidates if candidate.is_file()),None)
            kit_args='--allow-root --/log/file='+str(out/'isaac.kit.log')
            kit_args+=' --portable-root '+str(runtime)
            if original is not None:
                shutil.copyfile(original,runtime/'user.config.json')
                kit_args+=' --/app/userConfigPath='+str(runtime/'user.config.json')
            kit_args+=' --/app/settings/persistent=false --/UJITSO/datastore/localCachePath='+str(runtime/'DerivedDataCache')
            kit_args+=' --/UJITSO/datastore/allowHubDataStore=false'
            app=AppLauncher({'headless':True,'enable_cameras':True,'device':'cuda:0',
                'kit_args':kit_args})
            install_signal_handlers()
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
            from contact_physics_v1.config import SceneConfig
            from contact_physics_v1.environment import MicroPickPlaceEnv
            from contact_physics_v1.qualification import qualify,smoke,collect,contact_probe,lift_probe
            cfg=dataclasses.replace(SceneConfig(),physics_hz=args.physics_hz)
            from contact_physics_v1.recorder import TestVideoRecorder
            video_root=Path(args.video_root) if args.video_root else root/'Mini/new_data/contact_physics_v1/videos'
            recorder=TestVideoRecorder(video_root,out.name,source_hashes,cfg.manifest())
            env=MicroPickPlaceEnv(cfg)
            env.recorder=recorder
            recorder.start(args.mode+'-initial',cfg.control_hz,10.)
            env._render()
            (out/'scene-manifest.json').write_text(json.dumps(cfg.manifest(),indent=2))
            status.update(phase='running');save_status()
            if args.mode=='smoke':result=smoke(env,out)
            elif args.mode=='qualify':result=qualify(env,out)
            elif args.mode=='contact_probe':result=contact_probe(env,out)
            elif args.mode=='lift_probe':result=lift_probe(env,out)
            elif args.mode=='collect':result=collect(env,out,args.seed,args.episodes,args.steps,args.gate_root)
            else:
                from qawm_assembly.contact_physics_v1.runtime_hooks import run
                result=run(env,args,out)
            recorder.close();result['videos']=recorder.records
            (out/'report.json').write_text(json.dumps(result,indent=2));status.update(phase='complete',result=result)
        except Exception:
            status.update(phase='failed',error=traceback.format_exc());raise
        finally:
            finalize(out,status,save_status,recorder,env,app)

if __name__=='__main__':
    try:main()
    except SystemExit as exc:
        if exc.code not in (None,0):raise
    except BaseException:
        if '--output' in sys.argv:
            failed=Path(sys.argv[sys.argv.index('--output')+1])/'status.json'
            if failed.exists():
                record=json.loads(failed.read_text());record.update(phase='failed',error=traceback.format_exc(),ended=time.time());failed.write_text(json.dumps(record,indent=2))
        raise
