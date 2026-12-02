"""Prospective20um estimated-pose tolerance probe on one TRAIN trajectory.

Only the observer's estimated-CAD rejection allowance changes. Actual contact
constraints, solver iterations/tolerances and native task endpoints are intact.
The native owner and both A100 trainers continue with their existing plans.
"""
from pathlib import Path
import shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,json,subprocess
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly')
text=(G/'grasp_single_train_trace_v2.py').read_text()
text=text.replace("'SINGLE_TRAIN_TRACE_STATUS.json'","'TOLERANCE20_TRAIN_TRACE_STATUS.json'").replace("'SINGLE_TRAIN_TRACE.json'","'TOLERANCE20_TRAIN_TRACE.json'")
anchor="sys.path.insert(0,plan['package']['path'])"
insert="""import hashlib
binding=plan['measurement_pose_tolerance_contract'];profile=json.loads(Path(binding['path']).read_text())
profile['estimated_pose_negative_gap_tolerance_m']=20e-6
profile['scope']='Prospective estimated-pose tolerance test on TRAIN only; physical solver tolerances unchanged'
profile_path=D/'measurement-pose-tolerance20-probe.json';profile_path.write_text(json.dumps(profile,indent=2))
plan['measurement_pose_tolerance_contract']=dict(path=str(profile_path),sha256=hashlib.sha256(profile_path.read_bytes()).hexdigest())
"""
assert text.count(anchor)==1;text=text.replace(anchor,insert+anchor)
# Match records to each frame rather than retaining the receipt's mutable list.
text=text.replace("observation_correction=policy._oriented_support['records'][-1:]","observation_correction=__import__('copy').deepcopy(policy._oriented_support['records'][-1:])")
p=G/'grasp_tolerance20_train_trace_v4.py';p.write_text(text)
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','900',str(P/'envs/isaac-glibc235/bin/python'),'-u',str(p)],env=env,cwd=str(P),
 stdout=(G/'tolerance20-train-trace-v4.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='CPU-only prospective TRAIN observation-continuity/teacher-action probe',native_evaluation_changed=False)))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
