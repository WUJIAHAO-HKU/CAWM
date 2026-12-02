from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
L=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance';F=S+'/transport-speed-v135'
c=connection('219.223.181.7',25118)
try:
 s=c.open_sftp()
 for name in ['compacted_adaptive_retry_v135.py','qualify_compacted_retry_v135.py']:
  compile((L/name).read_text(encoding='utf-8'),name,'exec');s.put(str(L/name),F+'/'+name)
 code=r'''
from pathlib import Path
import shutil,json,hashlib,subprocess,os,time
S=Path(__S__);F=S/'transport-speed-v135';P=S/'package-transport-speed-v135'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not P.exists()
shutil.copytree(S/'package-public-stop-recorded-v128',P,ignore=shutil.ignore_patterns('__pycache__'))
shutil.copy2(F/'compacted_adaptive_retry_v135.py',P/'compacted_adaptive_retry_v135.py')
path=P/'independent_adaptive_inference_v2.py';path.write_text(path.read_text()+"\n\n_original_full_batch_install_v135=install\ndef install(physics,near_substep_s):\n    original=_original_full_batch_install_v135(physics,near_substep_s)\n    from compacted_adaptive_retry_v135 import install as compacted\n    return compacted(physics,original)\n")
manifest=json.loads((P/'source-manifest.json').read_text());manifest['files']={p.name:sha(p) for p in sorted(P.glob('*.py'))};(P/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
binding=dict(path=str(P),sha256=sha(P/'source-manifest.json'))
plan=json.loads((S/'jobs/M0-public-stop-recorded-v128-development-H10/plan.json').read_text())
plan.update(package=binding,development_source=binding,policy=dict(path=str(P/'diagnostic_policy.py'),sha256=sha(P/'diagnostic_policy.py')),diagnostic_policy=dict(path=str(P/'diagnostic_policy.py'),sha256=sha(P/'diagnostic_policy.py')),executor_agreement_receipt=str(F/'QUALIFICATION_FIRST_AGREEMENT.json'))
(F/'QUALIFICATION_PLAN.json').write_text(json.dumps(plan,indent=2))
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0',PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src')
p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(F/'qualify_compacted_retry_v135.py')],env=env,cwd='/opt/data/private/qawm_assembly',stdout=(F/'qualification.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),package=binding);(F/'QUALIFICATION_START.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('__S__',repr(S))
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
 (L/'COMPACTED_RETRY_QUALIFICATION_START_V135.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(result)
finally:c.close()
