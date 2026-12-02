"""Version SDK runtime isolation and requeue infrastructure-only failures."""
from pathlib import Path
import ast,json,shlex,tempfile
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
text=(H/'current-native_bridge_600Hz.py').read_text(encoding='utf-8')
helper='''def _isolated_runtime_directory(parent,worker_pid):
    import tempfile
    parent=Path(parent);parent.mkdir(parents=True,exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=str(worker_pid)+'-',dir=str(parent)))


'''
anchor='class NativeControlFailure(RuntimeError):'
assert text.count(anchor)==1
text=text.replace(anchor,helper+anchor,1)
anchor="        runtime=Path('/tmp/qawm-formal-independent-evaluation')/str(os.getpid())\n        runtime.mkdir(parents=True,exist_ok=False)"
assert text.count(anchor)==1
text=text.replace(anchor,"        runtime=_isolated_runtime_directory('/tmp/qawm-formal-independent-evaluation',os.getpid())",1)
compile(text,'native-bridge-unique-runtime-v2.py','exec')
# Exercise the actual helper with a reused worker ID, including an existing
# historical PID directory; no SDK, GPU or project runtime is started.
node=next(x for x in ast.parse(text).body if isinstance(x,ast.FunctionDef) and x.name=='_isolated_runtime_directory')
scope={'Path':Path};exec(compile(ast.Module(body=[node],type_ignores=[]),'<unique-runtime-test>','exec'),scope)
with tempfile.TemporaryDirectory(prefix='qawm-runtime-isolation-check-') as root:
    parent=Path(root);historical=parent/'58877';historical.mkdir();(historical/'preserved.txt').write_text('historical')
    values=[scope['_isolated_runtime_directory'](parent,58877) for _ in range(3)]
    assert len(set(values))==3 and all(p.is_dir() for p in values)
    assert (historical/'preserved.txt').read_text()=='historical'
bridge=H/'native_bridge_unique_runtime_v2.py';bridge.write_text(text,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    target=D+'/native_bridge_unique_runtime_v2.py'
    try:s.stat(target);raise RuntimeError('Versioned repair already exists')
    except FileNotFoundError:pass
    s.put(str(bridge),target)
    code=r'''from pathlib import Path
import hashlib,json,shutil,time,os,ast,tempfile
D=Path(__ROOT__);bridge=D/'native_bridge_unique_runtime_v2.py'
source=bridge.read_text();compile(source,str(bridge),'exec')
node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name=='_isolated_runtime_directory')
namespace={'Path':Path};exec(compile(ast.Module(body=[node],type_ignores=[]),'<native-runtime-helper-check>','exec'),namespace)
with tempfile.TemporaryDirectory(prefix='qawm-sdk-isolation-helper-') as root:
    old=Path(root)/'58877';old.mkdir();(old/'history').write_text('preserved')
    paths=[namespace['_isolated_runtime_directory'](root,58877) for _ in range(3)]
    assert len(set(paths))==3 and (old/'history').read_text()=='preserved'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
bind=lambda p:dict(path=str(p),sha256=sha(p))
base=json.loads((D/'BASE_PLAN.json').read_text());save(D/'BASE_PLAN_BEFORE_UNIQUE_RUNTIME.json',base)
base['native_bridge']=bind(bridge);base['sdk_runtime_isolation']='Atomic mkdtemp, worker PID prefix plus unique suffix; old directories preserved'
pending=D/'BASE_PLAN.pending';save(pending,base);pending.replace(D/'BASE_PLAN.json')
requeued=[]
for old_name,new_name in [('A2-H5-U10','A2-H5-runtime-v2-U10'),('M0-H10-U10','M0-H10-runtime-v2-U10')]:
    old=D/'jobs'/old_name;new=D/'jobs'/new_name
    plan=json.loads((old/'plan.json').read_text());assert plan['split']=='development'
    # The A2 attempt failed before any action/SDK startup. The H10 plan has
    # never executed. Neither is a completed task outcome to overwrite.
    attempts=list(old.glob('seed*/PAIRED_ATTEMPT.json'));assert not attempts,old_name
    if old_name.startswith('A2'):
        failure=json.loads((old/'ENGINEERING_REPAIR_REQUIRED.json').read_text())
        assert failure['actual_status']['SDK_started'] is False and failure['actual_status']['executed_controls']==0
        assert 'FileExistsError' in failure['actual_status']['error']
    else:assert not list(old.glob('seed*/ATTEMPT_STARTED.json'))
    new.mkdir()
    for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
        shutil.copy2(old/name,new/name)
    plan['native_bridge']=bind(bridge);plan['sdk_runtime_isolation']=base['sdk_runtime_isolation']
    for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=bind(new/name)
    plan['executor_agreement_receipt']=str(new/'FIRST_EXECUTOR_AGREEMENT.json')
    plan['infrastructure_repair_of']=str(old/'plan.json')
    assert plan['checkpoint']['sha256']==json.loads((old/'plan.json').read_text())['checkpoint']['sha256']
    save(new/'plan.json',plan)
    record=dict(reason='Isolated SDK runtime directory now tolerates PID reuse',replacement_job=str(new),
        previous_failed_infrastructure_preserved=True,checkpoint_weights_and_model_physics_unchanged=True,
        task_failure_or_success_not_overwritten=True,epoch=time.time())
    save(old/'DEVELOPMENT_SUPERSEDED.json',record);save(new/'INFRASTRUCTURE_REQUEUE.json',record)
    requeued.append(dict(old=old_name,new=new_name,checkpoint=plan['checkpoint'],same_seeds=plan['episode_seeds']))
receipt=dict(schema='qawm-native-PID-reuse-runtime-repair-v2',native_bridge=bind(bridge),requeued=requeued,
    helper_test='Three unique directories with the same worker ID; historical PID directory preserved',
    current_native_trial_interrupted=False,training_interrupted=False,scene_control_and_success_criteria_changed=False,
    future_exports_use_repaired_bridge=True,formal_Task2_SR=None,epoch=time.time())
save(D/'RUNTIME_COLLISION_REPAIR.json',receipt)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'fixed10_native_runtime_collision_repair_20261102.json',receipt)
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Runtime PID-reuse collision repaired without altering task outcomes\n\n'
        'The first M0-H5-U10development episode ended after42actual controls because both16-candidate banks had no physically feasible sequence. It is a recorded learned-planner task failure, not an SDK exception or successful grasp. The second paired episode remains running. Its final failed planning call took270.335seconds; first-episode steady policy latency averaged49.955seconds with p953125.763seconds (the raw metrics preserve125762.527ms).\n\n'
        'Separately, A2-H5-U10failed before SDK startup and before any action because /tmp/qawm-formal-independent-evaluation/58877already existed from an earlier process. A versioned bridge uses atomic mkdtempwith a PID prefix and unique suffix, preserving all historical directories. Its actual helper passed reused-PID tests on Windows and the native host. The infrastructure-failed A2job and the not-yet-executed M0-H10-U10plan are preserved and superseded by cloned, bound repair jobs with identical weights, seeds, scene, physics and endpoint criteria. Future exports inherit the repaired bridge. No running native trial or A100training process was stopped. These are infrastructure retries, not replacement of an observed task failure.\n')
print(json.dumps(receipt))
'''.replace('__ROOT__',repr(D))
    # Correct prose units before saving the experiment record.
    code=code.replace('p953125.763seconds','p95125.763seconds')
    value=json.loads(execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=20).strip().splitlines()[-1])
    (H/'FIXED10_RUNTIME_COLLISION_REPAIR.json').write_text(json.dumps(value,indent=2),encoding='utf-8')
    print(json.dumps(value))
finally:s.close();c.close()
