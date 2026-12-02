from pathlib import Path
import json,shlex,hashlib
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
N='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2'
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=a.open_sftp();t=n.open_sftp()
try:
 for src,dest in [(N+'/REPAIRED_TRAINING_PROTOCOL.json',S+'/REPAIRED_TRAINING_PROTOCOL_V23.json'),('/opt/qawm-contact/round11/canonical-runtime-v23-synchronous-grasp/source-manifest.json',S+'/REPAIRED_TRAINING_BACKEND_MANIFEST_V23.json')]:
  with s.open(src,'rb') as f:data=f.read()
  try:
   with t.open(dest,'rb') as f:old=f.read()
  except OSError:old=None
  if old is not None and old!=data:raise RuntimeError('Immutable repaired protocol already differs')
  if old is None:
   with t.open(dest,'wb') as f:f.write(data)
 code=r'''from pathlib import Path
import json,hashlib,shutil,time
S=Path(__S__);pkg=S/'package-repaired-training-v24'
read=lambda p:json.loads(Path(p).read_text());save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();bind=lambda p:dict(path=str(p),sha256=sha(p))
protocol=read(S/'REPAIRED_TRAINING_PROTOCOL_V23.json')
assert protocol['source_backend']['sha256']==sha(S/'REPAIRED_TRAINING_BACKEND_MANIFEST_V23.json')
assert protocol['early_development_curriculum']==[[1,10],[5,10],[10,10],[1,100],[5,100],[10,100]]
old=read(S/'jobs/M0-grasp-repaired-v22r2-U10/plan.json')
if not pkg.exists():
 shutil.copytree(old['package']['path'],pkg)
 p=pkg/'diagnostic_policy.py';text=p.read_text()
 anchor="    if stage>1 and actual['H1']!=100:raise RuntimeError('H1 budget must complete before multi-step training')"
 assert text.count(anchor)==1
 replacement="""    repaired=plan.get('repaired_training_provenance')
    if repaired:
        protocol=json.loads(verify_file(plan['repaired_training_protocol']).read_text())
        expected=[[1,10],[5,10],[10,10],[1,100],[5,100],[10,100]]
        if protocol['early_development_curriculum']!=expected:raise RuntimeError('Unregistered repaired curriculum')
        if repaired['actual_phase_updates']!=actual:raise RuntimeError('Repaired counter provenance mismatch')
        if repaired['source_backend']!=protocol['source_backend']:raise RuntimeError('Repaired backend mismatch')
        if stage>1 and actual['H1']<10:raise RuntimeError('Repaired H1 substage not trained')
    elif stage>1 and actual['H1']!=100:raise RuntimeError('H1 budget must complete before multi-step training')"""
 text=text.replace(anchor,replacement);compile(text,'registered-repaired-curriculum-v24.py','exec');p.write_text(text)
 manifest=read(pkg/'source-manifest.json');manifest['files']['diagnostic_policy.py']=sha(p);save(pkg/'source-manifest.json',manifest)
plan=dict(old)
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
 if key in plan:plan[key]=bind(pkg/'diagnostic_policy.py')
plan['repaired_training_protocol']=bind(S/'REPAIRED_TRAINING_PROTOCOL_V23.json')
plan['execution_scope']='Complete learned architecture, same ten TRAIN episodes, repaired-backend joint curriculum; actual new counters and auxiliary lineage disclosed'
plan.pop('grasp_dynamics_amendment',None)
save(S/'REPAIRED_BASE_PLAN_V24.json',plan)
# This only changes the next queued job. The current frozen v22 episode continues.
save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=plan['package'],formal_test_requires_repaired_training_provenance=True,
 reason='Queue corrected-backend trained exports; preserve the already running v22 attempt'))
v=dict(package=plan['package'],base_plan=bind(S/'REPAIRED_BASE_PLAN_V24.json'),training_protocol=plan['repaired_training_protocol'],
 current_native_episode_not_interrupted=True,NN_or_physics_changed_from_v22=False,formal_SR=None,epoch=time.time())
save(S/'REPAIRED_EVALUATION_V24_READY.json',v);print(json.dumps(v))
'''.replace('__S__',repr(S))
 v=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=25))
 (H/'REPAIRED_EVALUATION_V24_READY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();t.close();a.close();n.close()
