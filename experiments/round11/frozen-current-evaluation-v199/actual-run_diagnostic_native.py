"""Public completion and fixed1s observation per SDK process;300control maximum."""
import argparse,dataclasses,gzip,json,os,platform,sys,time,traceback
from pathlib import Path
from native_output_io import install as install_output_io
install_output_io(Path(__file__).resolve().parent.parent)
from diagnostic_policy import diagnostic_execution_receipt,DiagnosticPolicy,import_file,sha,verify_file,verify_source

def atomic(path,doc):
    path=Path(path);tmp=path.with_suffix('.pending');tmp.write_text(json.dumps(doc,indent=2)+'\n');tmp.replace(path)
def distribution(values):
    values=sorted(map(float,values))
    if not values:return dict(n=0,mean=None,p50=None,p95=None,p99=None)
    def q(x):
        i=(len(values)-1)*x;j=int(i);return values[j]+(values[min(j+1,len(values)-1)]-values[j])*(i-j)
    return dict(n=len(values),mean=sum(values)/len(values),p50=q(.5),p95=q(.95),p99=q(.99))

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--execute',action='store_true');a=p.parse_args()
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    plan=json.loads(a.plan.read_text())
    plan['executor_agreement_receipt']=str(out/'executor-agreement-first-plan.json')
    status=dict(scope='fixed10_paired_'+plan['split'],phase='plan_check',PID=os.getpid(),
        SDK_started=False,executed_controls=0,formal_SR=None,formal_qualification=False,
        optimizer_updates=0,plan_sha256=sha(a.plan),episode_seed=a.seed)
    def save(phase,**kw):status.update(phase=phase,updated_epoch=time.time(),**kw);atomic(out/'status.json',status)
    lease=bridge=None;package=None;call_log=None
    try:
        actual_source=verify_source(plan['development_source'])
        if actual_source!=Path(__file__).resolve().parent:raise RuntimeError('Development runner source binding mismatch')
        readiness=diagnostic_execution_receipt(plan)
        if a.seed not in plan['episode_seeds']:raise RuntimeError('Unregistered development reset')
        if plan.get('scripted_action_fallback') is not False or plan.get('early_success_stop') is not True or not plan.get('public_completion_contract'):
            raise RuntimeError('Explicit user-authorized public completion contract required; no task script fallback')
        if not a.execute:save('prepared_actual_readiness_passed_not_executed');return
        import fcntl,subprocess
        inherited=os.environ.get('QAWM_DEVELOPMENT_LEASE_FD')
        if inherited is not None:
            fd=int(inherited);actual=os.fstat(fd);expected=os.stat(plan['native_queue_lock'])
            if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
                raise RuntimeError('Inherited lease descriptor is not the declared shared GPU lease')
            lease=os.fdopen(fd,'a+',closefd=False)
        else:lease=Path(plan['native_queue_lock']).open('a+')
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
        if apps.strip():raise RuntimeError('GPU is occupied; no other process interrupted')
        os.environ['CUDA_VISIBLE_DEVICES']='0'
        package=DiagnosticPolicy(plan,device='cuda:0')
        recorder=None
        if plan['split']=='development':
            from record_model_visualization_v128 import install as install_visual_receipts
            recorder=install_visual_receipts(package,out/'model-visualization')
        import torch
        atomic(out/'hardware-and-parameters.json',dict(
            hardware=dict(PID=os.getpid(),python=sys.version,platform=platform.platform(),torch=torch.__version__,
                cuda=torch.version.cuda,GPU=torch.cuda.get_device_name(0),idle_preflight=apps),
            parameters=package.parameter_inventory,checkpoint_lineage=package.checkpoint_lineage,
            checkpoint_sha256=plan['checkpoint']['sha256'],budget=plan['budget']))
        torch.cuda.reset_peak_memory_stats()
        call_log=(out/'public-policy-calls.jsonl').open('w')
        real_act=package.act
        def recorded_act(observation):
            index=len(package.records)
            save('full_learned_policy_running',started_policy_call=index,policy_call_started_epoch=time.time())
            values=observation if isinstance(observation,dict) else observation.__dict__
            if recorder is not None:recorder['begin'](bridge.control)
            try:
                action,record=real_act(observation)
                call_log.write(json.dumps(dict(index=len(package.records)-1,action=action.detach().cpu().tolist(),record=record))+'\n');call_log.flush()
                if recorder is not None:recorder['finish'](record)
                return action,record
            except Exception as error:
                if recorder is not None:recorder['finish'](error=repr(error))
                call_log.write(json.dumps(dict(index=len(package.records)-1,failed=True,error=repr(error),failure_traceback=traceback.format_exc(),
                    timing=getattr(error,'policy_timing',None),planning_record=getattr(error,'record',None)))+'\n');call_log.flush()
                raise
        package.act=recorded_act
        module=import_file('measured_development_native_bridge',plan['native_bridge'])
        save('initializing_native_scene',SDK_start_requested=True)
        bridge=module.create_bridge(plan=dict(plan,_outer_device_lease_held=True,
            _model_config=dataclasses.asdict(package.model.cfg)),output=out/'native')
        save('native_closed_loop',SDK_started=True)
        from static_native_properties_v1 import install as static_properties
        bridge._static_property_execution=static_properties(bridge)
        # Native600Hz dynamics are unchanged; private geometry is sampled at
        # control boundaries exactly as in the frozen training acquisition.
        # This mode never claims full-rate mesh/penetration certification.
        bridge.env._physics_tick=bridge._tick
        bridge.env.cfg=dataclasses.replace(bridge.env.cfg,physics_rate_contact_audit=False)
        def real_step(action):
            value=action.detach().cpu().numpy()
            if value.shape!=(5,) or not bridge.np.isfinite(value).all() or bridge.np.abs(value).max()>1:
                raise RuntimeError('Normalized learned MPPI action required')
            before=bridge.env.physics_ticks
            diagnostic=bridge.env.step(value)
            actual_substeps=bridge.env.physics_ticks-before
            if actual_substeps!=60:raise RuntimeError('Native600Hz condition changed')
            bridge.control+=1
            snapshot=bridge.geometry.snapshot('fixed10_evaluation_control_boundary_only')
            bridge.last_phase=snapshot
            row=dict(diagnostic)
            row['tool_minimum_surface_gap_m']=min(snapshot['actual_outer_CAD_gap_m'])
            row['finger_contact_counts']=[v['count'] for v in snapshot['native_contact_samples']]
            forces=row['adhesion_audit']['pair_magnitudes_n']
            row['finger_adhesion_forces_n']=[forces['left_finger'],forces['right_finger']]
            gap=min(snapshot['actual_outer_CAD_gap_m']);support=snapshot['support_plane_gap_m']
            qa=dict(sample_hz=10,physics_hz=600,actual_physics_substeps=actual_substeps,full_rate_QA_claimed=False,
                minimum_outer_CAD_gap_m=gap,minimum_support_gap_m=support,
                original_mesh_crossing=any(not v['clear'] for v in snapshot['original_mesh_surface_intersection']),
                passed=bool(gap>=-1e-7 and support>=-1e-7))
            row['independent_mesh_geometry_QA']=qa
            bridge.last_diagnostic=row;bridge.last_qa=qa
            atomic(bridge.episode_dir/('private-control-%03d.json'%bridge.control),row)
            return bridge.adapter.observe(bridge.env)
        def recorded_step(action):
            save('executing_actual_model_action',started_control=bridge.control+1)
            bridge_started=time.perf_counter()
            observation=real_step(action)
            with (out/'bridge-control-times.jsonl').open('a') as timing_file:
                timing_file.write(json.dumps(dict(control=bridge.control,sim_and_full_rate_QA_wall_s=time.perf_counter()-bridge_started,physics_hz=600,full_rate_QA=False,geometry_diagnostic_sample_hz=10))+'\n')
            save('native_closed_loop',executed_controls=bridge.control)
            return observation
        bridge.step=recorded_step
        endpoint=import_file('measured_development_endpoint',plan['endpoint_evaluator'])
        protocol=endpoint.CubeEndpointProtocol(**plan['endpoint_protocol'])
        from episode_runner_public_stop_v126 import run_episode
        from public_completion_monitor_v126 import PublicCompletionMonitor,CompletionSettings
        finish_spec=json.loads(verify_file(plan['public_completion_contract']).read_text())
        monitor=PublicCompletionMonitor(verify_file(plan['declared_robot_CAD']),CompletionSettings(**finish_spec['public_monitor_settings']))
        def evaluator(rows,termination=None,**context):
            primary=endpoint.evaluate_cube_episode(rows,protocol=protocol,termination=termination,**context)
            primary['secondary_xy5um']=endpoint.evaluate_cube_episode(rows,protocol=dataclasses.replace(protocol,xy_tolerance_m=5e-6),termination=termination,**context)
            return primary
        def record_public(observation,control):
            values=observation if isinstance(observation,dict) else observation.__dict__
            torch.save({k:v.detach().cpu().clone() for k,v in values.items()},out/('public-observation-%03d.pt'%control))
        def record_completion(evidence):
            with (out/'public-completion-monitor.jsonl').open('a') as stream:stream.write(json.dumps(evidence)+'\n')
        atomic(out/'public-completion-monitor-contract.json',monitor.disclosure())
        episode_started=time.perf_counter()
        record=run_episode(bridge,package,evaluator,seed=a.seed,decisions=300,completion_monitor=monitor,
            observation_callback=record_public,completion_callback=record_completion)
        atomic(out/'termination_record.json',record['termination'])
        atomic(out/'episode-timing.json',dict(wall_s=time.perf_counter()-episode_started,
            simulated_s=record['executed_controls']/10,executed_controls=record['executed_controls'],
            actual_model_calls=len(package.records),task_controls=record['termination']['task_controls'],
            observation_controls=record['termination']['observation_controls'],
            completion_monitor_ms=distribution([r['monitor_ms'] for r in monitor.records]),
            post_task_observation_is_not_a_model_call=True))
        with gzip.open(out/'attempt.json.gz','wt') as f:json.dump(record,f)
        calls=list(package.records);timed=[r for r in calls if r.get('policy_ms') is not None]
        atomic(out/'evaluation_metrics.json',dict(scope='Fixed10 paired'+plan['split']+'; synchronized full learned observation+MPPI, excludes bridge/physics/storage',
            raw_calls=calls,all_calls=distribution([r['policy_ms'] for r in timed]),
            first_calls=distribution([r['policy_ms'] for r in timed if r['first_in_episode']]),
            steady_calls=distribution([r['policy_ms'] for r in timed if not r['first_in_episode']]),
            batch=1,deadline_ms=100,deadline_misses=sum(r['deadline_missed'] for r in timed),
            budget=plan['budget'],parameters=package.parameter_inventory,
            checkpoint_sha256=plan['checkpoint']['sha256'],inference_backend=plan.get('inference_backend','cudagraph'),
            peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(),
            standalone_deployment_latency_claim=recorder is None,visualization_tensor_capture_enabled=recorder is not None,worker_PID=os.getpid(),physics_hz=600,geometry_diagnostic_hz=10))
        save('complete_diagnostic_attempt',executed_controls=record['executed_controls'],
            success=record['success'],outcome=record['outcome'],formal_SR=None,
            termination_protocol='public-completion-fixed1s-v126',
            task_controls=record['termination']['task_controls'],observation_controls=record['termination']['observation_controls'],
            trigger_control=record['termination']['trigger_control'])
        if recorder is not None and record['success'] and plan.get('runner_render_enabled',False):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
            renderer=subprocess.Popen([sys.executable,str(Path(__file__).parent/'render_model_visualization_v129.py'),'--episode',str(out)],env=env,stdout=(out/'video-render.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
            atomic(out/'VIDEO_RENDER_QUEUED.json',dict(pid=renderer.pid,actual_success=True,CPU_only=True))
    except Exception as e:
        save('diagnostic_failure',error=repr(e),traceback=traceback.format_exc(),
            executed_controls=status.get('executed_controls',0),formal_SR=None)
        raise
    finally:
        try:
            if bridge is not None:bridge.close()
        finally:
            if call_log is not None:call_log.close()
            if lease is not None:
                import fcntl
                fcntl.flock(lease,fcntl.LOCK_UN);lease.close()

if __name__=='__main__':main()
