"""One real configuration trial in the synthetic VdW Isaac environment."""
from pathlib import Path
from dataclasses import replace
import argparse,json,time,traceback,sys,shutil
import numpy as np
from runtime import D,LD,create_scene,create_policy,save,host,potential,state,sha
def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    for name in ('runtime.py','collect_utility.py','UTILITY_MANIFEST.json'):
        shutil.copy2(D/name,out/name)
    if shutil.disk_usage(out).free<100*2**20:raise RuntimeError('Insufficient raw-evidence storage')
    manifest=json.loads((D/'UTILITY_MANIFEST.json').read_text());cfg=next(x for x in manifest['catalogue'] if x['id']==a.config)
    result=dict(label_source='matched_simulator_execution_return',split='development',seed=a.seed,prefix=a.prefix,group=f'{a.seed}:{a.prefix}',
      configuration=cfg,qat_sha256=manifest['qat_sha256'],window_controls=manifest['window_controls'],completed=False,
      formal_results_eligible=False,scope='native VdW development configuration trial',source_sha256=sha(__file__))
    env=create_scene(out)
    try:
        import torch
        int_mm_capture={};native_int_mm=torch._int_mm
        def traced_int_mm(x,y,*args,**kwargs):
            z=native_int_mm(x,y,*args,**kwargs)
            if not int_mm_capture:
                int_mm_capture.update(x=host(x),y=host(y),z=host(z),device=str(x.device),x_dtype=str(x.dtype),y_dtype=str(y.dtype),z_dtype=str(z.dtype))
            return z
        torch._int_mm=traced_int_mm
        p,exe,receipt=create_policy(a.seed,out)
        from learned_allocator import features
        from collect_trial import ResidentMonitor
        p.planner.budget=replace(p.planner.budget,**{k:cfg[k] for k in ('profile','horizon','candidates','iterations')}).validate()
        original=p.planner.plan;features_log=[];recent={}
        def plan(belief,*,budget=None,generator=None):
            features_log.append(features(belief,remaining_seconds=manifest['trial_deadline_seconds'],memory_bytes=manifest['memory_budget_bytes'],recent=recent).cpu().tolist())
            started=time.perf_counter()
            with exe.profile(cfg['profile']):action,record=original(belief,budget=budget,generator=generator)
            iterations=record.get('iterations',[])
            count=sum(len(x.get('feasible',[])) for x in iterations)
            recent.update(plan_seconds=time.perf_counter()-started,valid_fraction=sum(x.get('feasible_count',0) for x in iterations)/count if count else 0.)
            return action,record
        p.planner.plan=plan
        obs=env.reset(a.seed)
        # Each matched group uses the same learned-policy prefix, never a script.
        for j in range(a.prefix):
            warm=manifest['prefix_configuration']
            p.planner.budget=replace(p.planner.budget,**{k:warm[k] for k in ('profile','horizon','candidates','iterations')}).validate()
            requested=cfg;cfg=warm
            inputs=host(obs);action,info=p.act(obs);obs=env.step(action)
            save(out/f'prefix-{j:03d}.pt.gz',dict(inputs=inputs,action=action,planner=info,native=env.row,next_inputs=obs))
            cfg=requested
        p.planner.budget=replace(p.planner.budget,**{k:cfg[k] for k in ('profile','horizon','candidates','iterations')}).validate()
        features_log.clear()
        result['initial_state']=state(env);before=potential(env);result['initial_potential']=before
        monitor=ResidentMonitor();monitor.start();timings=[];planning=[];returns=[];actions=[]
        for i in range(manifest['window_controls']):
            int_mm_capture.clear()
            raw={'inputs':host(obs),'rng':torch.get_rng_state(),'planner_rng':p.generator.get_state()}
            torch.cuda.synchronize();t=time.perf_counter()
            try:action,info=p.act(obs)
            except Exception as e:
                save(out/f'failed-{i:03d}.pt.gz',dict(**raw,posterior=host(p.belief),error=repr(e),record=host(getattr(e,'record',None))));raise
            torch.cuda.synchronize();timings.append(time.perf_counter()-t);planning.append(info['timing']['planning_ms']/1000)
            actual=info['planner']['budget']
            if any(actual[k]!=cfg[k] for k in ('profile','horizon','candidates','iterations')):raise RuntimeError('Executed budget differs from configured trial')
            obs=env.step(action);value=potential(env);returns.append(.99**i*(value-before));before=value;actions.append(host(action).tolist())
            save(out/f'control-{i:03d}.pt.gz',dict(**raw,posterior=host(p.belief),action=action,planner=info,native=env.row,post_state=state(env),next_inputs=obs,kernel_calls=dict(exe.calls),first_native_int8_mm=int_mm_capture))
            print('EXECUTED',i,cfg,timings[-1],returns[-1],flush=True)
        monitor.close()
        result.update(completed=True,features=features_log[0],utility=sum(returns),final_potential=before,call_seconds=timings,
          planning_seconds=planning,peak_resident_bytes=monitor.peak,actions=actions,qat_export=receipt,final_state=state(env),kernel_calls=dict(exe.calls))
    except Exception as e:
        result.update(error=repr(e),traceback=traceback.format_exc());print(result['traceback'],flush=True)
    finally:
        if 'monitor' in locals() and monitor.thread.is_alive():monitor.close()
        (out/'result.json').write_text(json.dumps(result,indent=2));env.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seed',type=int,required=True);ap.add_argument('--prefix',type=int,default=0);ap.add_argument('--config',required=True);ap.add_argument('--output',required=True);main(ap.parse_args())
