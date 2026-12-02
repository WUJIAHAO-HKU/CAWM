"""Full-state and K16/H5 inference comparison on the released A100 device."""
from pathlib import Path
from contextlib import contextmanager
import argparse,builtins,fcntl,hashlib,json,linecache,math,os,signal,subprocess,sys,time,traceback


@contextmanager
def record_dynamic_source():
    original=builtins.compile
    def compile_with_source(source,filename,*args,**kw):
        result=original(source,filename,*args,**kw)
        if isinstance(source,str) and str(filename).startswith('<'):
            linecache.cache[filename]=(len(source),None,source.splitlines(keepends=True),filename)
        return result
    builtins.compile=compile_with_source
    try:yield
    finally:builtins.compile=original


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    parser.add_argument('--probe',action='store_true')
    args=parser.parse_args();D=args.root;S=D.parent
    # The verification compares the complete tensor program and CUDA graphs.
    # Do not introduce an additional Inductor/C++ compilation backend into the
    # CPU reference on this training container, which has no C++ toolchain.
    os.environ['TORCH_COMPILE_DISABLE']='1'
    sys.path.insert(0,str(D))
    from qualify_deferred_residual_v57 import atomic,tensors
    tag='PROBE' if args.probe else ('CPU' if args.device=='cpu' else 'GPU')
    state=dict(pid=os.getpid(),device=args.device,engineering_only=True,formal_SR=None,
               actual_optimizer_updates=0,publication_latency_claimed=False,
               additional_Inductor_compilation_disabled=True,all_tensor_equations_retained=True)
    def save(**value):
        state.update(value,epoch=time.time());atomic(D/(tag+'_RESULT.json'),state)
    def timeout(signum,frame):raise TimeoutError('Owned inference qualification exceeded its bound')
    signal.signal(signal.SIGALRM,timeout);signal.alarm(3600)
    lease=None;borrowed=False
    try:
        if args.device=='cpu':os.environ['CUDA_VISIBLE_DEVICES']=''
        else:
            cpu=json.loads((D/'CPU_RESULT.json').read_text())
            if not cpu.get('all_forward_tensors_bitwise_equal'):raise RuntimeError('CPU reference comparison must pass')
            lease_path=Path('/opt/qawm-contact/leases/gpu0.lock')
            fd=os.environ.get('QAWM_INFERENCE_QUALIFICATION_LEASE_FD')
            if fd is None:
                lease=lease_path.open('a+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            else:
                actual,expected=os.fstat(int(fd)),lease_path.stat()
                if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):raise RuntimeError('Wrong inherited GPU lease')
                lease=os.fdopen(int(fd),'a+',closefd=False);borrowed=True
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            os.environ['CUDA_VISIBLE_DEVICES']='0'
            uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'],text=True)
            if any(line.split(',')[0].strip()==uuid for line in apps.splitlines()):raise RuntimeError('Qualification GPU is already occupied')
            state['other_GPU_work']=apps.strip();state['selected_GPU_idle_preflight']=True
        import torch
        torch.set_num_threads(1)
        if args.device=='cpu':assert not torch.cuda.is_initialized()
        plan=json.loads((S/'jobs/M0-release-pruning-v42-development-H10/plan.json').read_text())
        if args.device=='cpu':plan=dict(plan,inference_backend='tensor')
        sys.path.insert(0,plan['development_source']['path'])
        from diagnostic_policy import DiagnosticPolicy
        with record_dynamic_source():package=DiagnosticPolicy(plan,device=args.device)
        model=package.model
        assert sum(p.numel() for p in model.parameters())==1098888
        assert int(model.world_optimizer_steps)==620
        from deferred_residual_finite_candidate_v57 import install
        def weight_digest():
            h=hashlib.sha256()
            for name,p in model.named_parameters():h.update(name.encode());h.update(p.detach().cpu().contiguous().numpy().tobytes())
            return h.hexdigest()
        initial_digest=weight_digest();parameter_ids=tuple(id(p) for p in model.parameters())
        save(phase='restored_exact_full_model',logical_parameters=1098888,
             teacher_checkpoint=plan['checkpoint'],torch=str(torch.__version__),python=sys.version,
             GPU=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,
             weights_sha256=initial_digest)
        if args.probe:
            assert not torch.cuda.is_initialized()
            save(phase='CPU_restore_probe_complete',CUDA_started=False);return
        source=S/'jobs/M0-release-aligned-v39-development-H10/seed2026112101'
        actions_saved=json.loads((S/'native-diagnostics-v55/ACTIONS.json').read_text())['actions']
        nominal=json.loads((D/'NOMINAL_PLAN_FIXTURES.json').read_text())['rows']
        selected=[0] if args.device=='cpu' else [0,45,75,120,165]
        sync=lambda:torch.cuda.synchronize() if args.device.startswith('cuda') else None
        rows=[];belief=None;stats=None;last_batched=None
        def predict(b,a):
            sync();started=time.perf_counter()
            with torch.no_grad():p=model.imagine(b,a)
            sync();return p,time.perf_counter()-started
        for index in range(max(selected)+1):
            raw=torch.load(source/('public-observation-%03d.pt'%index),map_location='cpu',weights_only=True)
            observation=package.PublicObservation.from_dict({k:v.to(args.device) for k,v in raw.items()},model.cfg.image_size)
            package._observability.update(observation)
            with torch.no_grad():belief=model.observe(observation,belief,initial_velocity_is_known_zero=index==0)
            save(phase='causal_visual_history',frames_processed=index+1,rows=rows)
            if index not in selected:continue
            if not bool(belief.geometry_valid.all() and belief.velocity_valid.all()):raise RuntimeError('Invalid engineering fixture belief at'+str(index))
            cases=[(1,1,belief,torch.tensor(actions_saved[index],device=args.device).float().reshape(1,1,5))]
            if args.device.startswith('cuda'):
                sequence=torch.tensor(nominal[str(index)]['sequence'],device=args.device).float()
                assert sequence.shape==(5,5)
                gen=torch.Generator(device=args.device).manual_seed(2026112101+index)
                noise=torch.randn(16,5,5,device=args.device,generator=gen)
                for step in range(1,5):noise[:,step]=.8*noise[:,step-1]+math.sqrt(1-.8**2)*noise[:,step]
                proposals=(sequence[None]+.35*noise).clamp(-1,1);proposals[0]=sequence
                cases.append((16,5,belief.repeat_interleave(16),proposals))
            for batch,horizon,b,a in cases:
                if stats is not None:model.physics._deferred_callback_check_enabled_v57=False
                original,baseline_s=predict(b,a);reference=tensors(original)
                if len(original.states)!=horizon:raise RuntimeError('Requested full horizon was not computed')
                if stats is None:stats=install(model.physics)
                model.physics._deferred_callback_check_enabled_v57=True
                revised,candidate_s=predict(b,a);actual=tensors(revised)
                equal=set(actual)==set(reference) and all(torch.equal(v,actual[k]) for k,v in reference.items())
                row=dict(frame=index,batch=batch,horizon=horizon,baseline_s=baseline_s,candidate_s=candidate_s,
                         tensor_count=len(reference),all_forward_tensors_bitwise_equal=equal)
                rows.append(row)
                if not equal:
                    row['different_tensors']=[k for k in reference if k not in actual or not torch.equal(reference[k],actual[k])]
                    raise RuntimeError('A complete predicted tensor changed')
                if batch==16:last_batched=(b,a)
                save(phase='full_prediction_equivalence',frames_processed=index+1,rows=rows,stats=stats)
        steady=[]
        if last_batched is not None:
            b,a=last_batched
            for repeat in range(3):
                for enabled in [False,True]:
                    model.physics._deferred_callback_check_enabled_v57=enabled
                    prediction,elapsed=predict(b,a)
                    steady.append(dict(repeat=repeat,candidate=enabled,seconds=elapsed,batch=16,horizon=5))
                    save(phase='engineering_steady_rollout_timing',rows=rows,steady=steady,stats=stats)
            model.physics._deferred_callback_check_enabled_v57=True
        assert stats['deferred_microstep_checks']>stats['deferred_host_checks']>0
        assert parameter_ids==tuple(id(p) for p in model.parameters()) and initial_digest==weight_digest()
        save(phase='complete_inference_qualification',all_forward_tensors_bitwise_equal=True,
             rows=rows,steady=steady,stats=stats,weights_changed=False,neural_architecture_changed=False,
             admitted_for_native_evaluation=False,
             timing_scope='Belief+candidate actions to complete predicted states; excludes CNN/MPC/SDK and shares CPU quota with QAT on the other GPU')
        if args.device=='cpu':assert not torch.cuda.is_initialized()
    except BaseException as error:
        save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        if lease is not None and not borrowed:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()


if __name__=='__main__':main()
