"""Execute trained QAT178 and a utility-fitted allocator in the Task2 synthetic environment.

No scripted action, privileged-state policy input, success target, or rule selector.
The frozen trained-model lineage is retained. This is a development integration run,
not evidence for any previously authored aggregate or a new benchmark estimate.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse,dataclasses,gzip,hashlib,json,os,sys,time,traceback,shutil,math
import numpy as np
D=Path(__file__).resolve().parent
SCENE=Path('/root/blockdata/qawm-task2-vdw-eval-v226')
LD=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance/learned-budget-v215')
BASE=LD.parents[1]/'task2-baseline-sticky-v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
    if dataclasses.is_dataclass(x):return {f.name:plain(getattr(x,f.name)) for f in dataclasses.fields(x)}
    if hasattr(x,'detach') and hasattr(x,'cpu'):return x.detach().cpu().numpy()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [plain(v) for v in x]
    return x
def js(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x).__name__)
def json_safe(x):
    if isinstance(x,np.ndarray):return json_safe(x.tolist())
    if isinstance(x,np.generic):return json_safe(x.item())
    if isinstance(x,float) and not math.isfinite(x):return {'nonfinite':str(x)}
    if isinstance(x,dict):return {k:json_safe(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [json_safe(v) for v in x]
    return x
def write(p,x):
    # Masked infeasible scores can be -inf. Preserve their meaning explicitly in
    # JSON; raw tensor files retain the original IEEE values without conversion.
    temporary=p.with_suffix('.tmp')
    temporary.write_text(json.dumps(json_safe(plain(x)),default=js,indent=2,allow_nan=False));temporary.replace(p)
def save(p,x):
    import torch
    with gzip.open(p,'wb',compresslevel=1) as f:torch.save(plain(x),f)
def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    for name in ('native_chain.py','runtime.py','PILOT_MANIFEST.json'):
        shutil.copy2(D/name,out/name)
    if shutil.disk_usage(out).free<220*2**20:raise RuntimeError('Need 220 MiB for bounded raw evidence')
    sys.path[:0]=[str(SCENE),str(LD)]
    from runtime import create_scene
    env=create_scene(out);b=env.b
    result=dict(data_origin='trained_QAT178_native_synthetic_environment_execution',formal=False,
                previous_aggregate_binding=False,task='Task2',seed=a.seed,
                material_calibrated=False,outcome='running',controls_executed=0)
    write(out/'status.json',result)
    try:
        import torch
        torch.set_num_threads(1)
        from runtime import create_policy
        p,exe,receipt=create_policy(a.seed,out)
        from learned_allocator import LearnedAllocator,install
        alloc=LearnedAllocator(D/'utility.pt',qat_sha256=receipt['checkpoint_sha256'],device='cuda:0')
        install(p,exe,alloc,deadline_seconds=1800,memory_bytes=23*2**30)
        from diagnostic_policy import import_file,verify_file
        bindings=dict(result,qat=receipt,allocator_sha256=alloc.sha256,
          endpoint_evaluator=b.plan['endpoint_evaluator'],endpoint_protocol=b.plan['endpoint_protocol'],
          allocator_training_origin=alloc.payload['label_source'],cost_catalogue_origin='measured native development trial planning times and GPU residency',
          source_hashes={str(q):sha(q) for q in [Path(__file__),LD/'qat_export.py',LD/'learned_allocator.py',D/'runtime.py',SCENE/'backend.so',SCENE/'contact.cpp',SCENE/'evaluate.py']},
          model_parameters=sum(v.numel() for v in p.model.parameters()),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
          physics_owner='v226 external rigid contact solver; native Isaac articulation/render/readback',
          force_law='inverse-square local gap, 1 nm regularizer, smooth 10–20 nm cutoff',
          position_unit='m',force_unit='N',raw_backend_length_unit='um',raw_backend_force_unit='nN')
        write(out/'bindings.json',bindings)
        observed_modules=[(name,module) for name,module in p.model.named_modules() if name and ('.' not in name or name in ('vision.features','vision.project','vision.keypoints'))]
        module_calls={name:0 for name,_ in observed_modules}
        module_hooks=[]
        for name,module in observed_modules:
            def counted(mod,args,output,name=name):module_calls[name]+=1
            module_hooks.append(module.register_forward_hook(counted))
        # Observe and imagine are instrumented without modifying returned values.
        original_observe=p.model.observe;original_imagine=p.model.imagine
        capture={};counter={'int8_mm_calls':0,'observe_calls':0,'imagine_calls':0,'physical_step_calls':0};first_mm={}
        def observe(*args,**kw):
            counter['observe_calls']+=1
            r=original_observe(*args,**kw);capture['posterior']=plain(r);return r
        def imagine(*args,**kw):
            counter['imagine_calls']+=1
            r=original_imagine(*args,**kw)
            capture.setdefault('imagined',[]).append(dict(args=plain(args[1:]),kwargs=plain(kw),output=plain(r)))
            return r
        p.model.observe=observe;p.model.imagine=imagine
        physical_step=p.model.physics.step
        def counted_physical_step(*args,**kw):
            counter['physical_step_calls']+=1
            return physical_step(*args,**kw)
        p.model.physics.step=counted_physical_step
        mm=torch._int_mm
        def intmm(x,y,*args,**kw):
            z=mm(x,y,*args,**kw);counter['int8_mm_calls']+=1
            if not first_mm:first_mm.update(x=plain(x),y=plain(y),z=plain(z),device=str(x.device),x_dtype=str(x.dtype),y_dtype=str(y.dtype),z_dtype=str(z.dtype))
            return z
        torch._int_mm=intmm
        original_select=alloc.select
        def select(x,**kw):
            chosen,scores=original_select(x,**kw)
            capture['allocation']=dict(features=plain(x),constraints=kw,selected=chosen,scores=scores)
            return chosen,scores
        alloc.select=select
        # Keep every 120-Hz backend output and native control-boundary readback.
        raw=[];advance=env.lib.advance
        def traced_advance(ctx,jaws,y):
            code=advance(ctx,jaws,y);raw.append(np.ctypeslib.as_array(y,shape=(30,)).copy());return code
        env.lib.advance=traced_advance
        from public_completion_monitor_v126 import PublicCompletionMonitor,CompletionSettings
        mon=PublicCompletionMonitor(verify_file(b.plan['declared_robot_CAD']),CompletionSettings(**json.loads(verify_file(b.plan['public_completion_contract']).read_text())['public_monitor_settings']))
        # Use the established episode runner, preserving public stopping and final scoring.
        ep=import_file('v16_endpoint',b.plan['endpoint_evaluator'])
        cfg=ep.CubeEndpointProtocol(**b.plan['endpoint_protocol'])
        from episode_runner_public_stop_v126 import run_episode
        class Actor:
            def reset(self,seed):p.reset(seed)
            def act(self,observation):
                if shutil.disk_usage(out).free<65*2**20:raise RuntimeError('Evidence disk reserve reached')
                idx=result['controls_executed'];capture.clear();first_mm.clear();start=time.time()
                inputs=plain(observation);rng=dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),planner=p.generator.get_state())
                try:
                    action,info=p.act(observation)
                    save(out/f'policy-{idx:03d}.pt.gz',dict(inputs=inputs,rng=rng,**capture,first_native_int8_mm=first_mm,action=action,info=info,counters=dict(counter),neural_module_calls=dict(module_calls)))
                    allocation=info['planner']['budget_allocation']
                    assert allocation['kind']=='learned_utility'
                    assert allocation['selected_budget']==info['planner']['budget']
                    result['controls_executed']+=1;result['last_policy_seconds']=time.time()-start
                    result['kernel_calls']=dict(counter);write(out/'status.json',result)
                    print('POLICY',idx,info.get('timing'),flush=True)
                    return action,info
                except Exception as exc:
                    save(out/f'policy-{idx:03d}-failed.pt.gz',dict(inputs=inputs,rng=rng,**capture,first_native_int8_mm=first_mm,error=repr(exc),error_record=plain(getattr(exc,'record',None)),counters=dict(counter),neural_module_calls=dict(module_calls)))
                    raise
        original_step=env.step
        native_index=0
        def step(action):
            nonlocal native_index
            r=original_step(action);native_index+=1
            save(out/f'native-{native_index:03d}.pt.gz',dict(executed_action=action,backend_120Hz=np.array(raw),cube=env.e.ball.data.root_state_w,robot=env.e.robot.data.root_state_w,joints=env.e.robot.data.joint_pos,joint_velocities=env.e.robot.data.joint_vel,diagnostic=env.row,endpoint_row=env.endpoint_row(),next_inputs=r))
            if native_index==1:write(out/'endpoint-context.json',env.endpoint_context())
            result['native_controls_executed']=native_index
            # Evaluation-only telemetry; never fed back to the actor/allocator.
            result['latest_endpoint_row']=plain(env.endpoint_row())
            write(out/'status.json',result)
            print('NATIVE',native_index,json.dumps(json_safe(result['latest_endpoint_row']),default=js),flush=True)
            raw.clear();return r
        env.step=step
        outcome=run_episode(env,Actor(),lambda rows,**kw:ep.evaluate_cube_episode(rows,protocol=cfg,**kw),seed=a.seed,decisions=a.controls,completion_monitor=mon)
        result.update(outcome=outcome.get('outcome'),endpoint=outcome,kernel_calls=dict(counter))
    except Exception as exc:
        result.update(outcome='execution_error',error=repr(exc),traceback=traceback.format_exc())
        print(result['traceback'],flush=True)
    finally:
        write(out/'result.json',result);write(out/'status.json',result)
        env.close()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--seed',type=int,default=2026112101);ap.add_argument('--controls',type=int,default=300)
    main(ap.parse_args())
