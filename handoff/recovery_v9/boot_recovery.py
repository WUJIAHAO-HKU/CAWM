from pathlib import Path

import json,sys,importlib.util,fcntl,subprocess,time,os



def create(a,out):

    condition=json.loads((a.root/'CONDITION.json').read_text())

    nominal=Path(condition['nominal_plan']);plan=json.loads(nominal.read_text())

    devjob=nominal.parents[1]/'M0-rigid-position-v186-development-H1'

    dev=json.loads((devjob/'plan.json').read_text())

    for key in ('reset_catalogue','reset_contract','episode_seeds','split'):plan[key]=dev[key]

    plan['native_project_root']=str(a.root/'eb-sdk')

    import hashlib

    bridge_path=Path('/root/blockdata/qawm-video-v225/demo_bridge.py')

    plan['native_bridge']=dict(path=str(bridge_path),sha256=hashlib.sha256(bridge_path.read_bytes()).hexdigest())

    sys.path[:0]=[str(a.root),plan['package']['path'],plan['framework']['path'],plan['runtime']['path']]

    spec=importlib.util.spec_from_file_location('mechanical_base',a.root/'run.py')

    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)

    lease=open(plan['native_queue_lock'],'a+');fcntl.flock(lease,fcntl.LOCK_EX)

    apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)

    other=[int(x) for x in apps.split() if int(x)!=os.getpid()]

    if other:raise RuntimeError(f'GPU occupied by {other}; self={os.getpid()}; no jobs interrupted')

    # Capture errors before Isaac closes the process.

    import diagnostic_policy

    original_import=diagnostic_policy.import_file

    def traced_import(*args,**kwargs):

        m=original_import(*args,**kwargs)

        if hasattr(m,'NativeBridge'):

            # Store render caches on the data disk, not the nearly full root overlay.

            def isolated_runtime(parent,pid):

                import tempfile,shutil

                cache=Path('/root/blockdata/qawm-video-v224/runtime');cache.mkdir(parents=True,exist_ok=True)

                dest=cache/'sequential-sdk';dest.mkdir(exist_ok=True)

                previous=list(Path('/tmp/qawm-formal-independent-evaluation').glob('25629-*/cache'))

                if previous and not (dest/'cache').exists():shutil.copytree(previous[0],dest/'cache')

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

    return b

