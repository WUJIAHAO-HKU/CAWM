"""Compare unchanged full-model rollouts before/after synchronization deferral."""
from pathlib import Path
from dataclasses import fields, is_dataclass
import argparse, builtins, fcntl, hashlib, json, linecache, os, signal, sys, time, traceback


def atomic(path, value):
    path=Path(path);pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(path)


def tensors(value, prefix=''):
    import torch
    if torch.is_tensor(value):return {prefix:value.detach().cpu().clone()}
    if is_dataclass(value):
        return {k:v for f in fields(value) for k,v in tensors(getattr(value,f.name),prefix+'.'+f.name).items()}
    if isinstance(value,dict):
        return {p:t for k,v in value.items() for p,t in tensors(v,prefix+'.'+str(k)).items()}
    if isinstance(value,(tuple,list)):
        return {p:t for i,v in enumerate(value) for p,t in tensors(v,prefix+'.'+str(i)).items()}
    return {}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args();D=args.root;S=D.parent
    def bounded(signum, frame):raise TimeoutError('Owned engineering qualification time limit')
    signal.signal(signal.SIGALRM,bounded);signal.alarm(1800)
    output=D/('CPU_RESULT.json' if args.device=='cpu' else 'GPU_RESULT.json')
    state=dict(pid=os.getpid(),device=args.device,engineering_only=True,formal_SR=None,
               actual_optimizer_updates=0,standalone_publication_timing_claimed=False)
    def save(**value):
        state.update(value,epoch=time.time());atomic(output,state)
    lease=None
    try:
        if args.device=='cuda:0':
            cpu=json.loads((D/'CPU_RESULT.json').read_text())
            if not cpu.get('all_forward_tensors_bitwise_equal'):raise RuntimeError('CPU equivalence must pass first')
            plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
            lease=Path(plan['native_queue_lock']).open('a+')
            save(phase='waiting_shared_GPU_lease_no_trial_interrupted')
            signal.alarm(6*86400)
            fcntl.flock(lease,fcntl.LOCK_EX)
            signal.alarm(1800)
            import subprocess
            until=time.time()+120
            while subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
                if time.time()>=until:raise RuntimeError('GPU is occupied despite acquired lease')
                time.sleep(5)
        else:os.environ['CUDA_VISIBLE_DEVICES']=''
        import torch
        torch.set_num_threads(1)
        if args.device=='cpu':assert not torch.cuda.is_initialized()
        plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
        if args.device=='cpu':
            # CPU proof uses the exact tensor reference; CUDA graph replay
            # accepts CUDA tensors only. The GPU proof retains the real plan.
            plan=dict(plan,inference_backend='tensor')
            state['CPU_reference_backend']='tensor; full model and physical equations retained'
        sys.path.insert(0,plan['development_source']['path'])
        from diagnostic_policy import DiagnosticPolicy
        original_compile=builtins.compile
        def source_recording_compile(source,filename,*a,**kw):
            result=original_compile(source,filename,*a,**kw)
            if isinstance(source,str) and str(filename).startswith('<'):
                linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
            return result
        builtins.compile=source_recording_compile
        try:package=DiagnosticPolicy(plan,device=args.device)
        finally:builtins.compile=original_compile
        model=package.model
        parameter_ids=tuple(id(p) for p in model.parameters())
        parameters=sum(p.numel() for p in model.parameters())
        assert parameters==1098888
        source=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101'
        saved_actions=json.loads((S/'native-diagnostics-v55/ACTIONS.json').read_text())['actions']
        input_hashes={};rows=[];stats=None
        # Saved development observations are engineering fixtures, excluded
        # from training and independent success-rate estimates.
        sync=lambda:torch.cuda.synchronize() if args.device.startswith('cuda') else None
        belief=None
        selected=[0] if args.device=='cpu' else [0,45,75,120,165]
        state['comparison_frames']=selected
        for index in range(max(selected)+1):
            path=source/('public-observation-%03d.pt'%index)
            input_hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
            raw=torch.load(path,map_location='cpu',weights_only=True)
            observation=package.PublicObservation.from_dict({k:v.to(args.device) for k,v in raw.items()},model.cfg.image_size)
            package._observability.update(observation)
            # Reproduce the actual causal history, including the declared
            # stationary reset prior once at frame0. A mid-episode 3-frame
            # restart is not equivalent to the deployed GRU/tracker history.
            with torch.no_grad():
                belief=model.observe(observation,belief,initial_velocity_is_known_zero=index==0)
            save(phase='replaying_causal_visual_history',frames_processed=index+1,rows=rows)
            if index not in selected:continue
            if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):
                raise RuntimeError('Engineering fixture did not produce a valid causal visual belief: '+str(index))
            action=torch.tensor(saved_actions[index],device=args.device,dtype=torch.float32).reshape(1,1,5)
            if stats is not None:model.physics._deferred_callback_check_enabled_v57=False
            sync();started=time.perf_counter()
            with torch.no_grad():prediction=model.imagine(belief,action)
            sync();elapsed=time.perf_counter()-started
            reference=tensors(prediction)
            if not getattr(prediction,'states',[]):raise RuntimeError('Fixture did not execute a full physical transition')
            row=dict(frame=index,baseline_s=elapsed,baseline_tensor_count=len(reference));rows.append(row)
            if stats is None:
                sys.path.insert(0,str(D))
                from deferred_residual_finite_candidate_v57 import install
                stats=install(model.physics)
            model.physics._deferred_callback_check_enabled_v57=True
            sync();started=time.perf_counter()
            with torch.no_grad():prediction=model.imagine(belief,action)
            sync();elapsed=time.perf_counter()-started
            actual=tensors(prediction)
            equal=set(actual)==set(reference) and all(torch.equal(reference[k],actual[k]) for k in reference)
            row.update(candidate_s=elapsed,all_forward_tensors_bitwise_equal=equal)
            if not equal:
                row['different_tensors']=[k for k in reference if k not in actual or not torch.equal(reference[k],actual[k])]
                save(phase='numerical_equivalence_failed',rows=rows,stats=stats)
                raise RuntimeError('Deferred synchronization changed a predicted tensor')
            save(phase='comparing_full_physical_rollouts',rows=rows,stats=stats)
        assert parameter_ids==tuple(id(p) for p in model.parameters())
        assert stats['deferred_microstep_checks']>stats['deferred_host_checks']>0
        save(phase='forward_equivalence_complete',all_forward_tensors_bitwise_equal=True,
             rows=rows,stats=stats,logical_parameters=parameters,model_weights_changed=False,
             input_hashes=input_hashes,source_sha256=stats['source_sha256'],
             admitted_for_paper_evaluation=False,
             caution='Engineering timing includes first-use caches; full planner steady timing and independent SR remain required.')
        if args.device=='cpu':assert not torch.cuda.is_initialized()
    except BaseException as exc:
        save(phase='requires_repair',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        if lease is not None:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()


if __name__=='__main__':main()
