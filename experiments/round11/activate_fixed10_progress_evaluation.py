from pathlib import Path
import json,shlex,subprocess,sys,time
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
policy=(H/'fixed10-evaluation-policy.py').read_text(encoding='utf-8')
old="    if actual!=dict(grounding=0,**expected):raise RuntimeError('Incomplete declared new-data stage')"
new="""    if plan.get('interim_training_progress'):
        if not r.get('interim_training_progress') or stage!=1 or plan['split']!='development':raise RuntimeError('Training-progress exports are development only')
        if actual['H1']<10 or actual['grounding'] or actual['H5'] or actual['H10']:raise RuntimeError('Insufficient actual progress updates')
    elif actual!=dict(grounding=0,**expected):raise RuntimeError('Incomplete declared new-data stage')"""
assert policy.count(old)==1;policy=policy.replace(old,new);compile(policy,'progress-policy.py','exec')
(H/'fixed10-evaluation-policy.py').write_text(policy,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 # Prospective amendment: no evaluation has begun, model/search/endpoint unchanged.
 code=r'''from pathlib import Path
import json,signal,os
D=Path(DEST);assert not list((D/'jobs').glob('*/plan.json'))
pid=json.loads((D/'EVALUATION_DEPLOY.json').read_text())['pid'];q=Path('/proc')/str(pid)/'cmdline'
if q.exists() and str(D/'fixed10_native_evaluation_owner.py').encode() in q.read_bytes().split(bytes([0])):os.kill(pid,signal.SIGTERM)
print(json.dumps(dict(stopped_idle_owner=pid)))'''.replace('Path(DEST)','Path('+repr(N)+')')
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 s.put(str(H/'fixed10-evaluation-policy.py'),N+'/package/diagnostic_policy.py')
 s.put(str(H/'fixed10_native_evaluation_owner.py'),N+'/fixed10_native_evaluation_owner.py')
 code=r'''from pathlib import Path
import hashlib,json,subprocess,time
D=Path(DEST);P=Path('/opt/data/private/qawm_assembly');pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
manifest=json.loads((pkg/'source-manifest.json').read_text())
(D/'PACKAGE_MANIFEST_BEFORE_PROGRESS_AMENDMENT.json').write_text(json.dumps(manifest,indent=2))
manifest['files']['diagnostic_policy.py']=sha(pkg/'diagnostic_policy.py');(pkg/'source-manifest.json').write_text(json.dumps(manifest,indent=2))
plan=json.loads((D/'BASE_PLAN.json').read_text())
for key in ['package','development_source']:plan[key]['sha256']=sha(pkg/'source-manifest.json')
for key in ['policy','diagnostic_policy']:
 if key in plan:plan[key]['sha256']=sha(pkg/'diagnostic_policy.py')
(D/'BASE_PLAN.json').write_text(json.dumps(plan,indent=2))
amendment=dict(schema='qawm-fixed10-training-parallel-evaluation-amendment-v1',
 interim='Freeze first observed>=10 real new-data updates on development only; report actual count',
 full_training_targets_unchanged=[100,100,100],final_H10_checkpoint_32_reset_comparison_unchanged=True,
 physical_model_search_and_endpoint_unchanged=True,no_prior_heldout_outcomes=True,epoch=time.time())
(D/'PROGRESS_EVALUATION_AMENDMENT.json').write_text(json.dumps(amendment,indent=2))
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),prospective_progress_evaluation_amendment=amendment,epoch=time.time());(D/'PROGRESS_EVALUATION_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(N)+')')
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
finally:s.close();c.close()
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 s.put(str(H/'fixed10_progress_export_owner.py'),A+'/fixed10_progress_export_owner.py')
 code=r'''from pathlib import Path
import json,subprocess,os,time
D=Path(DEST)
p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(D/'fixed10_progress_export_owner.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 stdout=(D/'progress-export.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),epoch=time.time());(D/'PROGRESS_EXPORT_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''.replace('Path(DEST)','Path('+repr(A)+')')
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
finally:s.close();c.close()
