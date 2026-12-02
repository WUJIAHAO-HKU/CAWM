"""Own-seed CPU training while the native GPU is genuinely idle.

The native lease prevents concurrent latency measurement. An actual completed
main teacher always preempts these resumable CPU jobs. No GPU context is made.
"""
from pathlib import Path
import fcntl,hashlib,json,math,os,signal,subprocess,time,traceback

D=Path(__file__).resolve().parent
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference';R=D.parent
PY='/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
children={};completed=[];torch=None
state=dict(phase='await_native_GPU_idle_for_CPU_equivalence',pid=os.getpid(),GPU_jobs_started=0,formal_Task2_SR=None)
def save(**v):
    state.update(v,epoch=time.time());p=D/'STATUS.pending';p.write_text(json.dumps(state,indent=2));p.replace(D/'STATUS.json')
def interrupted(*_):raise KeyboardInterrupt('Native CPU offload owner stopped')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(48*3600)
def teacher_ready():return any(R.glob('matched-M0-transfer-v*/EXPORT.json'))
def apps():return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
def cpu_capacity():
    q=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');p=q.with_name('cpu.cfs_period_us')
    quota=int(q.read_text())/int(p.read_text());return max(0,min(4,int((quota-8)//3))),quota
def stop_children(reason):
    for row in list(children.values()):
        p=row['process']
        if p.poll() is None:p.send_signal(signal.SIGINT)
    for key,row in list(children.items()):
        p=row['process']
        if p.poll() is None:
            try:p.wait(timeout=45)
            except subprocess.TimeoutExpired:p.terminate();p.wait(timeout=30)
        row['log'].close();del children[key]
    save(phase='CPU_checkpoints_saved_and_native_lease_yielding',reason=reason)
def get_idle_lease():
    lease=Path('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock').open('a+')
    while True:
        slots,quota=cpu_capacity()
        if slots and not teacher_ready():
            try:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                if not apps():return lease
                fcntl.flock(lease,fcntl.LOCK_UN)
            except BlockingIOError:pass
        save(phase='awaiting_idle_native_GPU_lease_and_CPU_capacity',actual_CPU_quota_cores=quota,worker_slots=slots,actual_completed_teacher_has_priority=teacher_ready(),completed=completed)
        time.sleep(15)
def compare_steps():
    global torch
    import torch as tm
    torch=tm;torch.set_num_threads(1)
    a=torch.load(D/'reference/ONE_STEP.pt',map_location='cpu',weights_only=True)
    b=torch.load(D/'qualification/ONE_STEP.pt',map_location='cpu',weights_only=True)
    assert a['source_checkpoint_sha256']==b['source_checkpoint_sha256']
    assert a['sample']['sample_indices']==b['sample']['sample_indices']
    assert a['parameter_groups']==b['parameter_groups']
    assert all(torch.equal(x,y) for x,y in zip(a['before'],b['before']))
    assert len(a['before'])==len(b['before']) and len(a['gradients'])==len(b['gradients'])
    terms={};ok=True
    for k,x in a['sample']['stats']['terms'].items():
        y=b['sample']['stats']['terms'][k];relative=abs(x-y)/max(1.,abs(x));terms[k]=dict(reference=x,candidate=y,relative_difference=relative);ok &= relative<=1e-5
    sum_delta=0.;sum_reference=0.;maximum_gradient_difference=0.;maximum_after_difference=0.
    for x,y in zip(a['gradients'],b['gradients']):
        assert (x is None)==(y is None)
        if x is not None:
            assert torch.isfinite(x).all() and torch.isfinite(y).all()
            sum_delta+=float(((x.double()-y.double())**2).sum());sum_reference+=float((x.double()**2).sum())
            maximum_gradient_difference=max(maximum_gradient_difference,float((x-y).abs().max()))
    for x,y in zip(a['after'],b['after']):maximum_after_difference=max(maximum_after_difference,float((x-y).abs().max()))
    relative_gradient=math.sqrt(sum_delta/max(sum_reference,1e-30))
    ok &= relative_gradient<=1e-4 and maximum_after_difference<=1e-6
    result=dict(phase='CPU_patch_execution_equivalent' if ok else 'CPU_patch_execution_rejected',
        reference_torch=a['torch_version'],candidate_torch=b['torch_version'],same_exact_starting_parameters=True,same_B16_samples=True,
        terms=terms,relative_gradient_L2=relative_gradient,maximum_gradient_difference=maximum_gradient_difference,
        maximum_after_parameter_difference=maximum_after_difference,
        criteria=dict(term_relative_max=1e-5,relative_gradient_L2_max=1e-4,after_parameter_abs_max=1e-6),
        actual_engineering_steps_per_execution=1,formal_optimizer_updates=0,source_checkpoint_sha256=a['source_checkpoint_sha256'])
    (D/'CPU_EXECUTION_EQUIVALENCE.json').write_text(json.dumps(result,indent=2));assert ok,'CPU numerical patch qualification failed'
    return result
def launch(job,index,ready):
    variant,seed=job;out=T/'runs'/variant/('seed'+str(seed))/'grounding';ckpt=out/'checkpoint.pt'
    p=torch.load(ckpt,map_location='cpu',weights_only=True);counts=p['resume']['phase_updates']
    assert p['training_protocol']['variant_id']==variant and p['training_protocol']['seed']==seed
    assert all(counts[k]==0 for k in ['H1','H5','H10'])
    if counts['grounding']==5000:
        completed.append(dict(variant=variant,seed=seed,checkpoint=str(ckpt),actual_counts=counts,checkpoint_sha256=sha(ckpt),execution_torch=torch.__version__))
        return
    assert 0<counts['grounding']<5000
    args=[PY,'-u',str(T/'source/train_full_joint.py'),'--model-source',str(T/'source'),'--model-source-sha',ready['source_manifest_sha256'],
        '--runtime',str(B/'round11/integrated-release-v7-margin2'),'--runtime-sha','794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
        '--campaign',str(T/'campaign'),'--seed',str(seed),'--variant',variant,'--device','cpu','--phase','grounding',
        '--horizon','1','--burn-in','3','--max-seconds','6900','--output',str(out),'--resume',str(ckpt)]
    for key in ['dataset','labels','quality','events']:
        v=ready['bindings'][key];args+=['--'+key,v['path'],'--'+key+'-sha',v['sha256']]
    v=ready['bindings']['rewards'];args+=['--reward-sidecar',v['path'],'--reward-sha',v['sha256']]
    if variant=='A2':
        path=B/'round6/formal-main-campaign-v1/ablation_variants.py';args+=['--variant-source',str(path),'--variant-sha',sha(path)]
    cores=sorted(os.sched_getaffinity(0))[-12:][index*3:index*3+3];assert len(cores)==3
    command=['nice','-n','15','taskset','--cpu-list',','.join(map(str,cores)),*args]
    log=(D/('%s-seed%d-training.log'%(variant,seed))).open('ab')
    process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3',NUMEXPR_NUM_THREADS='1'))
    children[job]=dict(process=process,log=log,out=out,before=counts['grounding'],command=command,slot=index)
try:
    with (D/'owner.lock').open('a+') as own_lock:
        fcntl.flock(own_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(D/'MIRROR_READY.json')['phase']=='frozen_training_mirror_and_real_seed_checkpoints_verified'
        save()
        lease=get_idle_lease()
        try:
            probe=D/'qualification';assert not (probe/'RESULT.json').exists()
            child=subprocess.Popen([PY,'-u',str(probe/'probe.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(B/'source-v4-kernel5'),OMP_NUM_THREADS='3',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3'),stdout=(probe/'probe.log').open('ab'),stderr=subprocess.STDOUT)
            save(phase='same_B16_CPU_execution_qualification_running',qualification_pid=child.pid)
            rc=child.wait(timeout=180);assert rc==0 and (probe/'RESULT.json').exists(),'Native CPU execution qualification failed'
            result=compare_steps();save(phase='CPU_execution_qualification_passed',equivalence=result)
        finally:fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
        jobs=[(v,s) for s in [1,2] for v in ['M0','A2']];ready=read(T/'READY.json')
        while len(completed)<len(jobs):
            lease=get_idle_lease()
            try:
                while True:
                    slots,quota=cpu_capacity()
                    if teacher_ready() or apps() or len(children)>slots:
                        stop_children('Actual full-teacher/GPU demand or CPU resource change');break
                    for job,row in list(children.items()):
                        p=row['process']
                        if p.poll() is None:continue
                        row['log'].close();status=read(row['out']/'status.json');del children[job]
                        assert p.returncode==0 and status.get('phase')!='failed',str(status.get('error'))
                        assert status['phase_updates']['grounding']>row['before'] or status.get('complete')
                    done={(r['variant'],r['seed']) for r in completed}
                    for job in jobs:
                        if len(children)>=slots:break
                        if job not in children and job not in done:
                            index=next(i for i in range(slots) if i not in {r['slot'] for r in children.values()});launch(job,index,ready)
                    save(phase='own_seed_CPU_grounding_running' if children else 'CPU_seed_grounding_finished',
                        actual_CPU_quota_cores=quota,reserved_native_CPU_cores=8,completed=completed,
                        children=[dict(variant=job[0],seed=job[1],pid=row['process'].pid,before_grounding=row['before'],output=str(row['out'])) for job,row in children.items()],
                        native_GPU_idle_lease_owned=True,execution_torch=torch.__version__,full_joint_updates_in_this_owner=0)
                    if len(completed)==len(jobs):break
                    time.sleep(10)
            finally:
                if children:stop_children('Yielding the native lease')
                fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
        save(phase='all_own_seed_grounding_complete',completed=completed,full_joint_updates_in_this_owner=0)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
finally:
    if children:stop_children('Native CPU owner teardown')
