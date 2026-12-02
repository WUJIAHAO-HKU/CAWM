"""Bind the actual multi-step checkpoint and corrected optimizer to native execution."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    plan=read(s,D+'/jobs/M0-H5-U10/plan.json')
    receipt=read(s,D+'/jobs/M0-H5-U10/training-receipt.json')
    assert receipt['actual_phase_updates']['H1']==100 and receipt['actual_phase_updates']['H5']>=10
    assert plan['optimizer_reference']['alpha']==.05
    source=(H/'current-fixed10_native_owner.py').read_text(encoding='utf-8')
    old="str(D/'package/run_diagnostic_native.py')"
    assert source.count(old)==1
    source=source.replace(old,"str(Path(plan['package']['path'])/'run_diagnostic_native.py')",1)
    old="   if not p or (job/'ENGINEERING_REPAIR_REQUIRED.json').exists():continue"
    assert source.count(old)==1
    source=source.replace(old,"   if not p or (job/'ENGINEERING_REPAIR_REQUIRED.json').exists() or (job/'DEVELOPMENT_SUPERSEDED.json').exists():continue",1)
    compile(source,'fixed10-plan-bound-runner-owner.py','exec')
    with s.open(D+'/fixed10_native_evaluation_owner_io_v4.py','w') as f:f.write(source)
    code=r'''from pathlib import Path
import json,os,signal,time,subprocess
D=Path(__ROOT__);P=Path('/opt/data/private/qawm_assembly')
state=json.loads((D/'EVALUATION_STATUS.json').read_text());old_pid=state['pid'];worker=state.get('worker_pid')
assert state['job']=='M0-H1' and state['split']=='development',state
cmd=Path('/proc')/str(old_pid)/'cmdline'
assert cmd.exists() and b'fixed10_native_evaluation_owner_io_v3.py' in cmd.read_bytes()
record=dict(reason='Replace development-only H1 checkpoint/degenerate MPPI reference with actual H5-trained weights and audited warm Gaussian reference',
    old_status=state,old_actions_preserved=True,task_success_claimed=False,formal_SR=None,
    checkpoint_or_optimizer_switch_is_not_a_completed_task_episode=True,epoch=time.time())
for job in (D/'jobs').iterdir():
    p=json.loads((job/'plan.json').read_text()) if (job/'plan.json').exists() else None
    if p and p['split']=='development' and 'optimizer_reference' not in p:
        (job/'DEVELOPMENT_SUPERSEDED.json').write_text(json.dumps(record,indent=2))
# Freeze only our owner while its own worker exits via Python cleanup. This
# prevents another SDK job from starting during the owner handoff.
os.kill(old_pid,signal.SIGSTOP)
if worker:
    cmd=Path('/proc')/str(worker)/'cmdline'
    if cmd.exists() and b'run_diagnostic_native.py' in cmd.read_bytes() and str(D).encode() in cmd.read_bytes():
        os.kill(worker,signal.SIGINT)
        deadline=time.time()+20
        while cmd.exists() and time.time()<deadline:time.sleep(.2)
        if cmd.exists():os.kill(worker,signal.SIGTERM)
os.kill(old_pid,signal.SIGTERM);os.kill(old_pid,signal.SIGCONT)
deadline=time.time()+10
while (Path('/proc')/str(old_pid)/'cmdline').exists() and time.time()<deadline:time.sleep(.2)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner_io_v4.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner-v4.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record.update(new_owner_pid=p.pid,new_job='M0-H5-U10',runner_binding='each immutable plan package path',
    training_checkpoint=json.loads((D/'jobs/M0-H5-U10/training-receipt.json').read_text()),
    full_model_and_same10_data_retained=True)
(D/'MULTISTEP_OPTIMIZER_ACTIVATION.json').write_text(json.dumps(record,indent=2))
doc=P/'Mini/doc';(doc/'fixed10_multistep_optimizer_activation_20261102.json').write_text(json.dumps(record,indent=2))
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Actual H5-trained checkpoint enters native closed loop\n\n'
        'Both M0 and A2 completed100actual H1updates on the same frozen10complete trajectories. M0 additionally completed10actual H5updates and entered the unchanged full H10objective; A2 entered H5. The new M0-H5-U10 checkpoint is bound to the audited warm-reference MPPI package. The earlier H1-only development prefix is preserved as intentionally superseded, with no complete-task SR assigned. The owner now dispatches the runner from each frozen plan package, fixing the former hardcoded old-package path. No test seeds are used for H10-progress exports; only actual100/100/100final exports use the32independent nominal test seeds. Current model, observation contract, simulator, physics constraints, training data and final budgets remain intact.\n')
print(json.dumps(dict(new_owner_pid=p.pid,new_job=record['new_job'],actual_counts=record['training_checkpoint']['actual_phase_updates'],old_controls=state.get('current',{}).get('executed_controls'),formal_SR=None)))
'''.replace('__ROOT__',repr(D))
    raw=execute(c,'python3 -c '+shlex.quote(code),timeout=45)
    v=json.loads(raw.strip().splitlines()[-1])
    (H/'FIXED10_MULTISTEP_OPTIMIZER_ACTIVATION.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
