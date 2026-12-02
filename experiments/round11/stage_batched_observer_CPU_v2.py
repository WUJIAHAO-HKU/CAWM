"""Prepare the real B1/B4 observer comparison without changing active workers."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/batched-contact-observer-CPU-v2'
def main():
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import json,shutil
R=Path(%r);D=Path(%r);source=R/'M0-H5-contact-consistent-native-v1'
assert not D.exists();D.mkdir();plan=json.loads((source/'plan.json').read_text())
baseline=dict(plan,inference_backend='tensor');(D/'baseline-plan.json').write_text(json.dumps(baseline,indent=2))
shutil.copytree(Path(plan['package']['path']),D/'candidate-package')
(D/'base-candidate-plan.json').write_text(json.dumps(baseline,indent=2));print('prepared')
'''%(R,D)
  execute(c,'python3 -c '+shlex.quote(code),timeout=30)
  for name in ['batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v3.py']:
   s.put(str(HERE/name),D+'/candidate-package/'+name)
  for name in ['batched_observer_fresh_owner.py','batched_observer_fresh_worker.py']:
   s.put(str(HERE/name),D+'/'+name)
  code=r'''from pathlib import Path
import json,hashlib,subprocess,os
D=Path(%r);pkg=D/'candidate-package';sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=pkg/'diagnostic_policy.py';text=p.read_text()
for old,new in [('from temporal_rgb_keypoint_candidate import install as temporal_RGB','from batched_temporal_rgb_keypoint_candidate import install as temporal_RGB'),
                ('from contact_consistent_rgb_observer_candidate import install as contact_RGB','from contact_consistent_rgb_observer_v3 import install as contact_RGB')]:
 assert text.count(old)==1;text=text.replace(old,new,1)
compile(text,str(p),'exec');p.write_text(text)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v3.py']:manifest['files'][name]=sha(pkg/name)
(pkg/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
plan=json.loads((D/'base-candidate-plan.json').read_text())
old=plan['package']['path']
def relocate(v):
 if isinstance(v,dict):return {k:relocate(x) for k,x in v.items()}
 if isinstance(v,list):return [relocate(x) for x in v]
 if isinstance(v,str) and v.startswith(old+'/'):return str(pkg)+v[len(old):]
 return v
plan=relocate(plan)
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan['diagnostic_execution_receipt']=dict(path=str(p),sha256=sha(p));(D/'candidate-plan.json').write_text(json.dumps(plan,indent=2))
p=subprocess.Popen(['nice','-n','15','/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'batched_observer_fresh_owner.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src'),
 stdout=(D/'check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=p.pid,root=str(D),GPU_jobs_started=0,active_native_or_training_modified=False);(D/'DEPLOY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%D
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(HERE/'BATCHED_OBSERVER_CPU_CHECK_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()

if __name__=='__main__':main()
