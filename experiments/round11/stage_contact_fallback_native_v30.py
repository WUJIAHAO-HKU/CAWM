"""Resume the full native protocol with authoritative contact-frame auditing."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v30-contact-reference-QA'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);OLD=R/'intermediate-M0-H5-complete-native-v29-buffered-QA'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
status=json.loads((OLD/'seed202610902/status.json').read_text())
assert status['phase']=='complete_diagnostic_attempt' and status['outcome']=='native_QA_failure'
failure=json.loads((OLD/'seed202610902/native/202610902/private-control-007-failed.json').read_text())
assert 'Buffered full-rate QA live reference mismatch' in failure['error']
if D.exists():raise RuntimeError('Preserve existing contact-reference attempt')
D.mkdir();shutil.copytree(OLD/'package',D/'package')
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json','run_H5_native_development_owner.py']:
 shutil.copy2(OLD/name,D/name)
save(D/'PREVIOUS_CAPTURE_FAILURE.json',dict(actual_attempt=str(OLD),status=status,error=failure,
 action_or_physics_failure_not_inferred_from_capture_mismatch=True,original_failed_artifacts_retained=True))
print('prepared')
'''%(R,D)
    execute(c,'python3 -c '+shlex.quote(code),timeout=45)
    raw=(HERE/'buffered_native_geometry_qa_v2.py').read_bytes();compile(raw,'buffered_native_geometry_qa.py','exec')
    with s.open(D+'/package/buffered_native_geometry_qa.py','wb') as f:f.write(raw)
    code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);OLD=D.parent/'intermediate-M0-H5-complete-native-v29-buffered-QA';pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
manifest=json.loads((pkg/'source-manifest.json').read_text());manifest['files']['buffered_native_geometry_qa.py']=sha(pkg/'buffered_native_geometry_qa.py');save(pkg/'source-manifest.json',manifest)
plan=json.loads((OLD/'plan.json').read_text());package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,diagnostic_execution_receipt=bind(pkg/'diagnostic_policy.py'),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(plan['visual_observability'],source=bind(pkg/'visual_observability_mppi.py')),
 native_QA_execution=dict(plan['native_QA_execution'],source=bind(pkg/'buffered_native_geometry_qa.py'),
  contact_positive_frames='original_actual_live_reference_geometry_and_contact_snapshot',
  raw_capture_disagreements_retained_not_used_as_authoritative_contact_fields=True),
 execution_scope='Full H5-complete model DEVELOPMENT; known robot/camera domain; original authoritative reference for every contact-positive audit frame; all400 actual physics ticks retained')
save(D/'plan.json',plan);save(D/'READY.json',dict(phase='full_model_original_contact_QA_ready',plan=bind(D/'plan.json'),logical_parameters=1098888,formal_SR=None))
print(json.dumps(dict(root=str(D),plan_sha256=sha(D/'plan.json'))))
'''%D
    prepared=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
    launch='\n'.join(['cd '+P,'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
        'export LD_LIBRARY_PATH="'+P+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
        'export PYTHONPATH="'+D+'/package:'+P+':'+P+'/Mini:'+P+'/src"',
        'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
        'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
        'export QAWM_NATIVE_PYTHON="'+P+'/envs/isaac-glibc235/bin/python"',
        'exec "$QAWM_NATIVE_PYTHON" -u '+D+'/run_H5_native_development_owner.py'])
    code="from pathlib import Path;import subprocess,json,time;D=Path(%r);p=subprocess.Popen(['bash','-c',%r],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);time.sleep(1);assert p.poll() is None;v=dict(pid=p.pid,root=str(D),prepared=%r);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,launch,prepared)
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'CONTACT_REFERENCE_NATIVE_V30_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8');print(json.dumps(out))
finally:s.close();c.close()
