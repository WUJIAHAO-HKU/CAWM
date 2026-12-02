"""Prioritize the already-frozen H10 checkpoint over an older development run."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    code=r'''from pathlib import Path
import json,os,signal,time,subprocess
D=Path(__ROOT__);P=Path('/opt/data/private/qawm_assembly');job=D/'jobs/M0-H10-runtime-v2-U10'
assert not (D/'ACTUAL_H10_EXECUTION_ACTIVATION.json').exists()
plan=json.loads((job/'plan.json').read_text());receipt=json.loads((job/'training-receipt.json').read_text())
assert plan['split']=='development' and receipt['actual_phase_updates']['H10']>=10
assert plan['episode_seeds']==[2026112101,2026112102]
assert 'unique_runtime_v2.py' in plan['native_bridge']['path'] and 'pruning-v5' in plan['package']['path']
state=json.loads((D/'EVALUATION_STATUS.json').read_text());pid=state['pid'];worker=state.get('worker_pid')
assert state['job']=='M0-H5-U10' and state['split']=='development'
cmd=Path('/proc')/str(pid)/'cmdline'
assert cmd.exists() and b'fixed10_native_evaluation_owner_io_v4.py' in cmd.read_bytes()
record=dict(reason='Actual H10-trained checkpoint is frozen; prioritize it over the older H5-only developer prefix',
    superseded_status=state,new_checkpoint=plan['checkpoint'],actual_training_updates=receipt['actual_phase_updates'],
    development_prefix_interruption_is_not_a_complete_task_SR=True,first_completed_failed_episode_preserved=True,
    full_world_model_architecture_and_fixed10_data_retained=True,training_interrupted=False,epoch=time.time())
(D/'jobs/M0-H5-U10/DEVELOPMENT_SUPERSEDED.json').write_text(json.dumps(record,indent=2))
os.kill(pid,signal.SIGSTOP)
if worker:
    cmd=Path('/proc')/str(worker)/'cmdline'
    if cmd.exists() and b'run_diagnostic_native.py' in cmd.read_bytes() and str(D).encode() in cmd.read_bytes():
        os.kill(worker,signal.SIGINT);deadline=time.time()+20
        while cmd.exists() and time.time()<deadline:time.sleep(.2)
        if cmd.exists():os.kill(worker,signal.SIGTERM)
os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
deadline=time.time()+10
while (Path('/proc')/str(pid)/'cmdline').exists() and time.time()<deadline:time.sleep(.2)
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner_io_v4.py')+'"'])
new=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner-actual-h10.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record.update(new_owner_pid=new.pid,new_job=job.name,formal_Task2_SR=None)
(D/'ACTUAL_H10_EXECUTION_ACTIVATION.json').write_text(json.dumps(record,indent=2))
doc=P/'Mini/doc';(doc/'fixed10_actual_H10_execution_activation_20261102.json').write_text(json.dumps(record,indent=2))
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Bind the actual early H10 checkpoint to developer execution\n\n'
        'The first M0-H5-U10episode remains a42-control task failure (no feasible candidates); a second old-H5-only developer prefix is intentionally superseded while preserving its raw records. It is not recorded as a completed task success rate. The already-frozen checkpoint with actual100H1/10H5/10H10updates now receives priority under the same full network, fixed10data, H5/K16/I1planner and common observer contract. Its package includes exact invalid-prefix pruning and the unique-runtime bridge. A100training was not interrupted, and independent final-test seeds remain unused.\n\n'
        'The failed42-control episode reached only1.255umpeak lift and sustained bilateral contact for3controls. A causal public-observation CPU replay at its final state estimated position with7.362umoffline3Derror, including7.108umheight error, despite0.99382object confidence. Both hybrid and residual-off single zero-action transitions were physically feasible on CPU. This does not match the horizon or deployed GPU batch and therefore does not establish a batched-executor bug; an explicit B1/B16and H1/H5comparison is running separately. Current evidence also shows that accepted high-score trajectories predicted almost no lift, motivating targeted checks of grasp prediction and task-score alignment. No new private diagnostic field enters training or policy inputs.\n')
print(json.dumps(dict(new_owner_pid=new.pid,new_job=job.name,actual_training_updates=receipt['actual_phase_updates'],superseded_prefix_controls=state.get('current',{}).get('executed_controls'),formal_Task2_SR=None)))
'''.replace('__ROOT__',repr(D))
    value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=45).strip().splitlines()[-1])
    (H/'FIXED10_ACTUAL_H10_EXECUTION_ACTIVATION.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
finally:s.close();c.close()
