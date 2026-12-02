"""Temporarily prioritize a bounded numerical audit over the owned pilot."""
from pathlib import Path
import os,json,signal,subprocess,time,fcntl,traceback
D=Path(__file__).resolve().parent;R=D.parent
S=R/'fixed10-matched-evaluation-v3-measurement-tolerance';Q=R/'quick-sr-frozen4-v1'
P=Path('/opt/data/private/qawm_assembly');py=P/'envs/isaac-glibc235/bin/python'
def read(p):return json.loads(Path(p).read_text())
def save(phase,**kw):(D/'DEBUG_OWNER_STATUS.json').write_text(json.dumps(dict(phase=phase,pid=os.getpid(),epoch=time.time(),**kw),indent=2))
def owns(pid,token):
    p=Path('/proc')/str(pid)/'cmdline'
    return p.exists() and token.encode() in p.read_bytes()
def wait_exit(pid,seconds):
    end=time.time()+seconds
    while (Path('/proc')/str(pid)/'cmdline').exists() and time.time()<end:time.sleep(.2)
paused=None;child=None
try:
    save('reserving_owned_GPU_for_grasp_numerical_audit')
    native=read(S/'EVALUATION_STATUS.json');pilot=read(Q/'PILOT_STATUS.json')
    assert native['phase']=='waiting_shared_native_GPU',native
    paused=native['pid'];assert owns(paused,'fixed10_native_evaluation_owner_io_v4.py')
    os.kill(paused,signal.SIGSTOP)
    pid=pilot['pid'];worker=pilot.get('worker_pid')
    assert owns(pid,'pilot4_fixed_checkpoint_owner.py')
    os.kill(pid,signal.SIGSTOP)
    if worker and owns(worker,'run_diagnostic_native.py'):
        os.kill(worker,signal.SIGINT);wait_exit(worker,20)
        if owns(worker,'run_diagnostic_native.py'):os.kill(worker,signal.SIGTERM);wait_exit(worker,5)
    os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);wait_exit(pid,5)
    record=dict(reason='User prioritizes grasp-segment root-cause repair over a four-run SR batch',
        prior_pilot_status=pilot,active_training_not_interrupted=True,interrupted_pilot_not_a_complete_task_SR=True,
        old_raw_records_preserved=True,epoch=time.time())
    (Q/'DEFERRED_FOR_GRASP_REPAIR.json').write_text(json.dumps(record,indent=2))
    lock=read(S/'BASE_PLAN.json')['native_queue_lock']
    with open(lock,'a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        for _ in range(12):
            apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True,timeout=10)
            if not apps.strip():break
            save('waiting_prior_owned_context_exit');time.sleep(3)
        else:raise RuntimeError('GPU context has not exited; no unknown process is killed')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',QAWM_DEVELOPMENT_LEASE_FD=str(lease.fileno()))
        with (D/'GPU_PROBE.log').open('ab') as log:
            child=subprocess.Popen([str(py),'-u',str(D/'grasp_execution_parity_probe.py'),'--mode','gpu'],env=env,
                stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),),start_new_session=True)
            save('exact_belief_GPU_probe_running',worker_pid=child.pid,no_SDK_or_task_actions=True)
            try:child.wait(timeout=900)
            except subprocess.TimeoutExpired:
                child.send_signal(signal.SIGINT)
                try:child.wait(timeout=20)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                raise RuntimeError('Bounded numerical GPU probe timed out')
        if child.returncode:raise RuntimeError('GPU numerical probe failed; inspect GPU_PROBE.log')
    if owns(paused,'fixed10_native_evaluation_owner_io_v4.py'):os.kill(paused,signal.SIGCONT)
    paused=None
    with (D/'CPU_PROBE.log').open('ab') as log:
        cpu=subprocess.Popen([str(py),'-u',str(D/'grasp_execution_parity_probe.py'),'--mode','cpu'],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    save('GPU_audit_complete_native_owner_resumed',CPU_probe_pid=cpu.pid)
except BaseException as error:save('requires_attention',error=repr(error),traceback=traceback.format_exc());raise
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    if paused is not None and owns(paused,'fixed10_native_evaluation_owner_io_v4.py'):os.kill(paused,signal.SIGCONT)
