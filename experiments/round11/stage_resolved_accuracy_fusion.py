"""Preregister physical-unit tolerances before running a new fused-core check."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/resolved-accuracy-core-fusion-v2';trial=R+'/intermediate-M0-H5-complete-native-v26-feasible-MPPI'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing independent execution validation')
    files={}
    for name in ['resolved_accuracy_fusion_worker.py','resolved_accuracy_fusion_owner.py']:
        raw=(HERE/name).read_bytes();compile(raw,name,'exec')
        with s.open(D+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    raw=(HERE/'fused_velocity_checked.py').read_bytes()
    old=b"    from exact_repair_exit import install as install_repair_exit\n    stats['repair_identity_exit']=install_repair_exit(physics)\n"
    raw=raw.replace(b'\r\n',b'\n');assert raw.count(old)==1;raw=raw.replace(old,b'')
    name='fused_velocity_equations_only.py';compile(raw,name,'exec')
    with s.open(D+'/'+name,'wb') as f:f.write(raw)
    files[name]=hashlib.sha256(raw).hexdigest()
    plan=read(s,trial+'/plan.json')
    inputs={}
    for key,path in [('plan',trial+'/plan.json'),('observation',trial+'/seed202610902/public-observation-000.pt'),('checkpoint',plan['checkpoint']['path'])]:
        inputs[key]=dict(path=path,sha256=hashlib.sha256(s.open(path,'rb').read()).hexdigest())
    criteria=dict(scope='New independent floating execution-resolution validation, not a retrospective change of old rejected tests',
        primitive_tolerances_unchanged=dict(velocity_absolute_m_s=2e-9,relative=2e-5,boolean_flags_exact=True),
        full_prediction_position_max_error_m=5e-8,full_prediction_finger_tip_max_error_m=5e-8,
        object_orientation_surface_error_m=5e-8,returned_command_tip_motion_difference_bound_m=5e-8,
        event_probability_max_absolute_error=.01,return_score_max_error_fraction_of_bank_std=.01,
        return_score_absolute_floor=1e-6,candidate_and_returned_physical_flags_identical=True,
        task_success_and_constraints_changed=False,formal_task_SR_admitted=False)
    for name,value in [('BINDINGS.json',dict(inputs=inputs)),('RESOLUTION_CRITERIA.json',criteria)]:
        raw=json.dumps(value,indent=2).encode()
        with s.open(D+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files=files),indent=2))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+P+':'+P+'/Mini:'+P+'/src"',
        'export TORCHINDUCTOR_COMPILE_THREADS=4 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1',
        'exec '+P+'/envs/isaac-glibc235/bin/python -u '+D+'/resolved_accuracy_fusion_owner.py'])
    code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'RESOLVED_ACCURACY_FUSION_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
