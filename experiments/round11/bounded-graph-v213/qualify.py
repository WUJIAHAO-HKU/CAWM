"""Validate on the deployment GPU, then admit one separate immutable cohort."""
import fcntl,json,os,signal,subprocess,sys,time,traceback
import numpy as np
from prepare import D,S,pkg,job,parent,read,sha
def save(name,obj):
    p=D/name
    tmp=p.with_suffix('.pending')
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(p)
def state(phase,**kw):
    save('STATUS.json',dict(phase=phase,epoch=time.time(),pid=os.getpid(),**kw))
def main():
    prep=read(D/'PREPARED.json')
    plan=read(job/'plan.json')
    assert sha(job/'plan.json')==prep['plan']['sha256']
    assert sha(pkg/'source-manifest.json')==prep['package']['sha256']
    lease=open(plan['native_queue_lock'],'a+')
    deadline=time.monotonic()+4*3600
    while time.monotonic()<deadline:
        try:fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            state('waiting_for_current_trial')
            time.sleep(5)
            continue
        apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
        if not apps.strip():break
        fcntl.flock(lease,fcntl.LOCK_UN)
        state('waiting_for_GPU_cleanup',apps=apps)
        time.sleep(5)
    else:raise TimeoutError('GPU lease unavailable')
    for mode in ['eager','candidate']:
        state('checking_physics',mode=mode)
        with (D/(mode+'.log')).open('ab') as log:
            proc=subprocess.Popen([sys.executable,'-u',str(D/'check.py'),mode],stdout=log,stderr=log,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1'))
            try:
                end=time.monotonic()+900
                while proc.poll() is None:
                    if time.monotonic()>end:raise TimeoutError(mode)
                    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
                    cgroup='/sys/fs/cgroup/memory/memory.'
                    sample=dict(mode=mode,epoch=time.time(),gpu_MiB=gpu,host_bytes=int(open(cgroup+'usage_in_bytes').read()),host_failcnt=int(open(cgroup+'failcnt').read()))
                    with (D/'memory.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
                    time.sleep(4)
                assert proc.returncode==0,(D/(mode+'.log')).read_text()[-1800:]
            finally:
                if proc.poll() is None:proc.kill();proc.wait()
    ref,can=[read(D/(mode+'.json')) for mode in ['eager','candidate']]
    assert ref['case']==can['case'] and ref['weights']==can['weights']
    fields={}
    for key,values in ref['output'].items():
        x=np.asarray(values);y=np.asarray(can['output'][key])
        tol=1e-10 if key.endswith('_m') else 1e-8 if key.endswith('_m_s') else 1e-6
        fields[key]=bool(x.shape==y.shape and np.allclose(x,y,atol=tol,rtol=1e-6))
    proof=dict(fields=fields,flags_equal=ref['flags']==can['flags'],
               impulses_close=bool(np.allclose(ref['impulses'],can['impulses'],atol=1e-17,rtol=1e-5)),
               stats=can['stats'],attempts=can['adaptive']['attempts'])
    save('COMPARISON.json',proof)
    assert all(fields.values()) and proof['flags_equal'] and proof['impulses_close'],proof
    active=read(S/'ACTIVE_EVALUATION_FAMILY.json');required=read(S/'REQUIRED_PHYSICS_PROFILE.json')
    assert active['formal_job_names']=={'M0':parent.name} and required['package']==read(parent/'plan.json')['package']
    save('PREVIOUS_ACTIVE.json',active);save('PREVIOUS_REQUIRED.json',required)
    amendment=dict(package=prep['package'],comparison=str(D/'COMPARISON.json'),prior_job=str(parent),
                   same_registered32_seeds=True,previous_attempts_separate=True,training_updates=0)
    save('AMENDMENT.json',amendment)
    def switch(p,obj):
        tmp=p.with_suffix('.v213-pending');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
    switch(S/'ACTIVE_EVALUATION_FAMILY.json',dict(active,formal_job_names={'M0':job.name},runtime_repair_amendment=str(D/'AMENDMENT.json')))
    switch(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=prep['package'],reason='Bounded graph cache and eager fine/repair kernels'))
    lease.close()
    state('activated',job=str(job),package=prep['package'])
if __name__=='__main__':
    try:main()
    except BaseException as e:state('requires_repair',error=repr(e),traceback=traceback.format_exc());raise
