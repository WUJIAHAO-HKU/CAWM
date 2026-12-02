"""Finish a verified repaired prefix, then run the full buffered-QA pilot."""
from pathlib import Path
import json,os,signal,subprocess,time
ROOT=Path(__file__).resolve().parent;R=ROOT.parent
OLD=R/'intermediate-M0-H5-complete-native-v28-robot-domain'
state=dict(pid=os.getpid(),phase='waiting_verified_prior_prefix',formal_SR=None)
def save(**v):
    state.update(v,epoch=time.time());p=ROOT/'ADVANCE.pending';p.write_text(json.dumps(state,indent=2));p.replace(ROOT/'ADVANCE.json')
def argv(pid):
    try:return [v.decode() for v in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if v]
    except (FileNotFoundError,ProcessLookupError):return []
save()
deadline=time.time()+2*3600
while time.time()<deadline:
    p=OLD/'seed202610902/status.json';status=json.loads(p.read_text()) if p.exists() else {}
    owner=json.loads((OLD/'OWNER.json').read_text())
    if any(R.glob('matched-M0-transfer-v*/EXPORT.json')):
        save(phase='skipped_actual_completed_teacher_has_priority');raise SystemExit(0)
    controls=status.get('executed_controls',0)
    terminal=status.get('phase') in ['complete_diagnostic_attempt','failed']
    if terminal and controls<24:
        save(phase='not_started_prior_semantic_failure_requires_repair',prior_status=status);raise SystemExit(0)
    if controls>=24:
        if not terminal:
            pid=owner['worker_pid'];expected=argv(pid)
            if str(OLD/'package/run_diagnostic_native.py') not in expected:raise RuntimeError('Prior worker PID identity changed')
            if str(OLD/'seed202610902') not in expected:raise RuntimeError('Wrong prior output binding')
            receipt=dict(reason='After a24-control repaired-domain development prefix, rerun the full300-control protocol with qualified buffered full-rate QA; partial prefix is not formal SR',
                actual_last_confirmed_completed_controls=controls,old_status=status,worker_pid=pid,worker_command=expected,
                next_root=str(ROOT),epoch=time.time(),formal_SR=None)
            (OLD/'DEVELOPMENT_RESOURCE_CUTOFF_FOR_BUFFERED_QA.json').write_text(json.dumps(receipt,indent=2))
            os.kill(pid,signal.SIGINT);save(phase='graceful_owned_prefix_cutoff_requested',previous_worker_pid=pid,
                actual_prior_confirmed_controls=controls)
            end=time.time()+120
            while argv(pid)==expected and time.time()<end:time.sleep(1)
            if argv(pid)==expected:raise RuntimeError('Owned native worker graceful shutdown pending; do not duplicate GPU work')
        break
    save(phase='waiting_verified_prior_prefix',actual_prior_controls=controls);time.sleep(5)
else:raise TimeoutError('Bounded verified-prefix wait expired')
plan=json.loads((ROOT/'plan.json').read_text());P=plan['native_project_root']
launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
    'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
    'export PYTHONPATH="'+str(ROOT/'package')+':'+P+':'+P+'/Mini:'+P+'/src"',
    'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
    'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
    'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
    'exec "$QAWM_NATIVE_PYTHON" -u '+str(ROOT/'run_H5_native_development_owner.py')])
child=subprocess.Popen(['bash','-c',launch],stdout=(ROOT/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1)
if child.poll() is not None:raise RuntimeError('Buffered full-model native owner exited at startup')
save(phase='buffered_full_rate_native_owner_started',native_owner_pid=child.pid,
    actual_prior_confirmed_controls=controls,full300_control_protocol=True)
