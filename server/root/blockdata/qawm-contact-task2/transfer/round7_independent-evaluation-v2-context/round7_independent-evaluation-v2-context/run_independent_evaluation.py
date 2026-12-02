"""Explicit, single-package evaluation launcher; default is CPU plan inspection.

--execute requires a completed teacher, qualified fixed sensor, named simulator
bridge and exclusive device. No SDK/torch is imported during plan inspection.
"""
import argparse,dataclasses,gzip,importlib.util,json,os,platform,sys,time
from pathlib import Path
from evaluation_contract import (atomic_json,aggregate_attempts,sha,validate_plan,verify_file)


def distribution(values):
    values=sorted(float(x) for x in values)
    if not values:return dict(n=0,mean=None,p50=None,p95=None,p99=None)
    def q(f):
        i=(len(values)-1)*f;lo=int(i);hi=min(lo+1,len(values)-1)
        return values[lo]+(values[hi]-values[lo])*(i-lo)
    return dict(n=len(values),mean=sum(values)/len(values),p50=q(.5),p95=q(.95),p99=q(.99))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--execute',action='store_true')
    parser.add_argument('--mode',choices=('closed_loop','latency_replay','resource_replay'),default='closed_loop')
    parser.add_argument('--gpu',type=int,default=0);args=parser.parse_args()
    plan=json.loads(args.plan.read_text());out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    report=dict(phase='plan_inspection',actual_evaluation_episodes=0,SDK_started=False,GPU_acquired=False,
                formal_SR=None,plan_sha256=sha(args.plan),mode=args.mode)
    atomic_json(out/'status.json',report)
    try:
        training=verify_file(plan['training_protocol']);contract=json.loads(training.read_text())
        validate_plan(plan,contract)
        # Inspection stops before imports or any GPU request when final bindings are pending.
        required=('checkpoint','model_source','runtime','sensor_contract','qualification','planner','endpoint_evaluator')
        pending=[k for k in required if not plan.get(k) or not plan[k].get('path') or not plan[k].get('sha256')]
        if pending:
            report.update(phase='needs_bindings',missing_bindings=pending);atomic_json(out/'status.json',report);return
        if not args.execute:
            report.update(phase='prepared_not_executed',registered_attempts=len(plan['episode_seeds']))
            atomic_json(out/'status.json',report);return
        # Test authorization freezes the completed package and validation decision before seed access.
        if plan['split']=='final_test':
            receipt=json.loads(verify_file(plan['selection_receipt']).read_text())
            if receipt.get('test_outcomes_used') is not False or receipt.get('checkpoint_sha256')!=plan['checkpoint']['sha256']:
                raise ValueError('Final selection must predate test outcomes and bind this checkpoint')
            if receipt.get('sensor_contract_sha256')!=plan['sensor_contract']['sha256']:
                raise ValueError('Final sensor differs from validation selection')
        import fcntl,subprocess
        lease_path=Path(plan['native_queue_lock']) if args.mode=='closed_loop' else Path(f'/opt/qawm-contact/leases/gpu{args.gpu}.lock')
        lease_path.parent.mkdir(parents=True,exist_ok=True);lease=lease_path.open('a+')
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        uuid=subprocess.check_output(['nvidia-smi','-i',str(args.gpu),'--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True)
        if any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):
            raise RuntimeError('Device occupied; no concurrent package/SDK/timing worker permitted')
        os.environ['CUDA_VISIBLE_DEVICES']=str(args.gpu)
        os.environ.setdefault('OMP_NUM_THREADS','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
        import torch
        from policy_package import FloatPolicyPackage,import_file
        verify_file(plan['sensor_contract'])
        sampler=None
        if args.mode=='resource_replay':
            from resource_sampler import ResourceSampler
            sampler=ResourceSampler(uuid,plan['replay_protocol']['resource_sample_interval_s']).start()
        package=FloatPolicyPackage(plan,device='cuda:0')
        hardware=dict(PID=os.getpid(),python=sys.version,platform=platform.platform(),torch=torch.__version__,
           torch_CUDA=torch.version.cuda,GPU=torch.cuda.get_device_name(0),physical_GPU=args.gpu,GPU_uuid=uuid,
           idle_preflight=apps,checkpoint_sha256=plan['checkpoint']['sha256'])
        atomic_json(out/'hardware-and-parameters.json',dict(hardware=hardware,parameters=package.parameter_inventory))
        report.update(phase='running',GPU_acquired=True,PID=os.getpid());atomic_json(out/'status.json',report)
        if args.mode=='closed_loop':
            from episode_runner import run_catalogue
            bridge_module=import_file('formal_native_bridge',plan['native_bridge'])
            bridge_plan=dict(plan,_outer_device_lease_held=True,_model_config=dataclasses.asdict(package.model.cfg))
            bridge=bridge_module.create_bridge(plan=bridge_plan,output=out/'bridge')
            if bridge.sensor_contract_sha256!=plan['sensor_contract']['sha256']:
                raise ValueError('Live camera does not match frozen sensor')
            if bridge.full_native_condition_sha256!=plan['full_native_condition_sha256']:
                raise ValueError('Live physical condition differs from training/comparison')
            endpoint=import_file('formal_endpoint_evaluation',plan['endpoint_evaluator'])
            protocol=endpoint.CubeEndpointProtocol(**plan['endpoint_protocol'])
            evaluator=lambda rows,**context:endpoint.evaluate_cube_episode(rows,protocol=protocol,**context)
            ledger=out/'attempts';ledger.mkdir(exist_ok=True);prior=[]
            for seed in plan['episode_seeds']:
                done=ledger/(str(seed)+'.json.gz');started=ledger/(str(seed)+'.started.json')
                if done.is_file():
                    with gzip.open(done,'rt') as f:prior.append(json.load(f))
                elif started.is_file():
                    prior.append(dict(episode_seed=seed,success=False,outcome='interrupted_registered_attempt',executed_controls=None))
            def start(seed):atomic_json(ledger/(str(seed)+'.started.json'),dict(seed=seed,started_epoch=time.time(),PID=os.getpid()))
            def save(row,summary):
                dest=ledger/(str(row['episode_seed'])+'.json.gz');temp=dest.with_name(dest.name+'.tmp')
                with gzip.open(temp,'wt') as f:json.dump(row,f)
                temp.replace(dest);atomic_json(out/'evaluation_summary.json',summary)
            try:records,summary=run_catalogue(bridge,package,evaluator,plan,resume_records=prior,write_attempt=save,start_attempt=start,maximum_new_attempts=1)
            finally:bridge.close()
            all_calls=[call['timing'] for row in records for call in row.get('call_records',[])]
            all_calls += [row['failed_policy_timing'] for row in records if row.get('failed_policy_timing')]
            atomic_json(out/'evaluation_summary.json',summary)
            scope='Secondary simulator integration timing; not standalone primary latency'
        else:
            # Replay contains permitted public observations only from reserved validation.
            replay=torch.load(verify_file(plan['latency_replay']),map_location='cpu',weights_only=True)
            if replay.get('camera_condition_sha256')!=plan['sensor_contract']['sha256']:
                raise ValueError('Replay camera calibration differs from frozen live sensor')
            ids=[str(e['episode_id']) for e in replay['episodes']]
            if not set(ids).issubset(set(map(str,contract['data']['validation_reserved']))):
                raise ValueError('Latency/resource replay must be validation, never final test')
            from Mini.contact_physics_v1.native_model.contracts import PublicObservation
            all_calls=[]
            # Standalone memory is measured in this separate resource process, never pooled with primary timing.
            torch.cuda.reset_peak_memory_stats(0)
            repeats=1 if args.mode=='resource_replay' else plan['replay_protocol']['repetitions']
            warmups=plan['replay_protocol']['warmup_calls']
            first=replay['episodes'][0]
            sample=PublicObservation(**{k:v[:1] for k,v in first['observations'].items()})
            for i in range(warmups):
                package.reset(i);package.act(sample)
            for rep in range(repeats):
                for episode in replay['episodes']:
                    package.reset(int(episode['episode_id']))
                    length=len(episode['observations']['rgb'])
                    for t in range(length):
                        o=PublicObservation(**{k:v[t:t+1] for k,v in episode['observations'].items()})
                        try:_,call=package.act(o);all_calls.append(call['timing'])
                        except Exception as error:
                            all_calls.append(getattr(error,'policy_timing',dict(call_succeeded=False,error=repr(error))))
                            break
            summary=dict(complete=True,mode=args.mode,SR=None,failed_calls=sum(r.get('call_succeeded') is False for r in all_calls))
            if args.mode=='resource_replay':
                import resource
                sampled=sampler.stop();sampler=None
                memory=dict(scope='Separate fresh resource worker, single loaded FP32 package',
                   host_peak_RSS_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   PyTorch_allocated=torch.cuda.memory_allocated(0),PyTorch_reserved=torch.cuda.memory_reserved(0),
                   PyTorch_peak_allocated=torch.cuda.max_memory_allocated(0),PyTorch_peak_reserved=torch.cuda.max_memory_reserved(0),
                   sampled_host_and_NVML=sampled,
                   parameters=package.parameter_inventory)
                atomic_json(out/'resource_metrics.json',memory)
            scope='Primary standalone batch1 synchronized full deployed call; no SDK/simulator'
        timed=[r for r in all_calls if r.get('policy_ms') is not None]
        metrics=dict(scope=scope,raw_calls=all_calls,all_calls=distribution([r['policy_ms'] for r in timed]),
             episode_first=distribution([r['policy_ms'] for r in timed if r['first_in_episode']]),
             steady=distribution([r['policy_ms'] for r in timed if not r['first_in_episode']]),
             deadline_ms=100,observed_deadline_misses=sum(r['deadline_missed'] for r in timed),batch=1,
             hardware=hardware,parameters=package.parameter_inventory,checkpoint_sha256=plan['checkpoint']['sha256'],
             budget=plan['budget'],separate_resource_worker=args.mode=='resource_replay')
        atomic_json(out/'evaluation_metrics.json',metrics)
        report.update(phase='complete' if summary.get('completed_catalogue',summary.get('complete',False)) else 'partial_catalogue',summary=summary,formal_SR=summary.get('SR'))
        atomic_json(out/'status.json',report)
    except Exception as error:
        if 'sampler' in locals() and sampler is not None:
            atomic_json(out/'interrupted_resource_samples.json',sampler.stop())
        report.update(phase='needs_bindings' if str(error).startswith('needs_bindings:') else 'failed',error=repr(error))
        atomic_json(out/'status.json',report)
        if args.execute:raise


if __name__=='__main__':main()
