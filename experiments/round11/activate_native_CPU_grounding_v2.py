"""Install the prepared owner while all former owned CPU processes are absent."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/native-CPU-grounding-offload-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(HERE/'native_CPU_grounding_owner_v2.py'),D+'/native_CPU_grounding_owner_v2.prepared.py')
 code=r'''from pathlib import Path
import hashlib,json,os,subprocess,time
D=Path(%r);canonical=D/'native_CPU_grounding_owner.py'
for p in Path('/proc').glob('[0-9]*/cmdline'):
 try:args=[x.decode() for x in p.read_bytes().split(b'\0') if x]
 except (OSError,UnicodeDecodeError):continue
 assert str(canonical) not in args,'Existing own CPU owner is live'
 assert not (any(x.endswith('/train_full_joint.py') for x in args) and '--device' in args and args[args.index('--device')+1]=='cpu'),'CPU fitting worker still live'
assert not (D/'qualification/RESULT.json').exists(),'Inspect a prior completed probe before restart'
old=canonical.read_bytes();(D/'native_CPU_grounding_owner.v1.archive.py').write_bytes(old)
new=(D/'native_CPU_grounding_owner_v2.prepared.py').read_bytes();compile(new,str(canonical),'exec')
manifest=json.loads((D/'EXECUTION_MANIFEST.json').read_text());(D/'EXECUTION_MANIFEST.v1.archive.json').write_text(json.dumps(manifest,indent=2))
manifest.update(schema='qawm-native-CPU-only-execution-resource-amendment-v2',owner_sha256=hashlib.sha256(new).hexdigest(),
 scientific_recipe_changed=False,maximum_CPU_workers=4,threads_per_worker=3,native_CPU_cores_reserved=8,
 reserve_memory_bytes=8*1024**3,initial_additional_worker_memory_budget_bytes=4*1024**3,
 CUDA_VISIBLE_DEVICES='',GPU_context_created=False,native_GPU_lease_acquired=False,
 development_only_overlap_allowed=True,contended_native_timings_formal_benchmark_eligible=False,
 formal_teacher_export_or_quiescence_request_stops_children=True,epoch=time.time())
(D/'EXECUTION_MANIFEST.json').write_text(json.dumps(manifest,indent=2));canonical.write_bytes(new)
child=subprocess.Popen(['nice','-n','15','/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(canonical)],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 stdout=(D/'owner-v2.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
result=dict(pid=child.pid,root=str(D),owner_sha256=manifest['owner_sha256'],formal_optimizer_updates_at_deployment=0,epoch=time.time())
(D/'CPU_V2_DEPLOY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''%D
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(HERE/'NATIVE_CPU_V2_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
