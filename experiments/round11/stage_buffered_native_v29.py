"""Prepare an actual full-rate-audited native run after numerical qualification."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v29-buffered-QA'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    proof=read(s,R+'/batched-full-rate-geometry-v5/ADMISSION.json')
    assert proof['phase']=='qualified_all800_original_geometry_audits'
    assert hashlib.sha256((HERE/'batched_phase_geometry.py').read_bytes()).hexdigest()==proof['batched_audit_source_sha256']
    code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);OLD=R/'intermediate-M0-H5-complete-native-v28-robot-domain'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
if D.exists():raise RuntimeError('Preserve existing buffered native pilot')
D.mkdir();shutil.copytree(OLD/'package',D/'package');pkg=D/'package'
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:
 shutil.copy2(OLD/name,D/name)
runner=pkg/'run_diagnostic_native.py';text=runner.read_text()
anchor='        real_step=bridge.step';assert text.count(anchor)==1
text=text.replace(anchor,'        from buffered_native_geometry_qa import install as buffered_full_rate_QA\n        bridge._buffered_full_rate_QA=buffered_full_rate_QA(bridge)\n'+anchor,1)
compile(text,str(runner),'exec');runner.write_text(text)
shutil.copy2(OLD/'run_H5_native_development_owner.py',D/'run_H5_native_development_owner.py')
print(json.dumps(dict(root=str(D))))
'''%(R,D)
    execute(c,'python3 -c '+shlex.quote(code),timeout=60)
    files={}
    for name in ['batched_phase_geometry.py','buffered_native_geometry_qa.py']:
        raw=(HERE/name).read_bytes();compile(raw,name,'exec')
        with s.open(D+'/package/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    raw=(HERE/'advance_buffered_native_owner.py').read_bytes();compile(raw,'advance_buffered_native_owner.py','exec')
    with s.open(D+'/advance_buffered_native_owner.py','wb') as f:f.write(raw)
    code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);OLD=D.parent/'intermediate-M0-H5-complete-native-v28-robot-domain';pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['batched_phase_geometry.py','buffered_native_geometry_qa.py','run_diagnostic_native.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((OLD/'plan.json').read_text());package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,diagnostic_execution_receipt=bind(pkg/'diagnostic_policy.py'),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(plan['visual_observability'],source=bind(pkg/'visual_observability_mppi.py')),
 native_QA_execution=dict(source=bind(pkg/'buffered_native_geometry_qa.py'),batch_geometry=bind(pkg/'batched_phase_geometry.py'),
  offline_all800_tick_proof=bind(D.parent/'batched-full-rate-geometry-v5/ADMISSION.json'),
  physics_rate_hz=4000,control_rate_hz=10,all400_states_retained=True,native_physics_or_actions_changed=False,
  independent_original_mesh_checks_retained=True,live_reference_shadow_required=True,
  private_simulator_tensors_never_model_inputs_or_training_labels=True),
 execution_scope='Full H5-complete model DEVELOPMENT; known command domain, calibrated FOV, buffered full-rate independent QA with live shadow comparisons',
 formal_SR_authorized=False,formal_qualification=False)
save(D/'plan.json',plan);save(D/'READY.json',dict(phase='buffered_full_rate_native_prepared',plan=bind(D/'plan.json'),
 logical_parameters=1098888,actual_native_shadow_comparison_still_required=True,formal_SR=None))
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'))))
'''%D
    prepared=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
    code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'advance_buffered_native_owner.py')],stdout=(D/'advance.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D),prepared=%r);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python',prepared)
    result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'BUFFERED_NATIVE_V29_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
