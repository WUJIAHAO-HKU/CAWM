from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute,copy
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=a.open_sftp();ns=n.open_sftp()
try:
 mkdir(ns,N+'/CPU-admission')
 for variant in ['M0','A2']:
  copy(s,ns,A+'/runs/'+variant+'/H1/checkpoint.pt',N+'/CPU-admission/'+variant+'-current.pt')
 code=r'''from pathlib import Path
import json,hashlib,sys,torch
D=Path(DEST);plan=json.loads((D/'BASE_PLAN.json').read_text())
torch.set_num_threads(1)
sys.path[:0]=[str(D/'package'),plan['model_source']['path'],plan['framework']['path'],plan['runtime']['path']]
from variant_inference_factory_v2 import restore
results=[]
for variant in ['M0','A2']:
 checkpoint=D/'CPU-admission'/(variant+'-current.pt');p=torch.load(checkpoint,map_location='cpu',weights_only=True)
 model,inventory=restore(p,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],
  variant_helper_path=plan['ablation_helper']['path'],variant_helper_sha256=plan['ablation_helper']['sha256'],
  expected_variant=variant,device='cpu',backend='tensor',allow_observer_migration=True)
 assert p['training_protocol']['dataset_manifest_sha256']=='709d58e5bc6ff041223facf1d8eeebd34ece815b47a8aa676f0f86044893e7e3'
 assert all(torch.isfinite(v).all() for v in model.parameters())
 results.append(dict(variant=variant,inventory=inventory,actual_new_data_updates=p['resume']['phase_updates'],
  expected_parameter_count=p['training_protocol']['logical_parameters'],finite_weights=True,CPU_only=True,
  no_task_actions_or_success_rate_measured=True))
result=dict(scope='Actual newly trained full M0/A2 checkpoint constructor/source-binding admission',results=results)
(D/'CPU-admission/RESULT.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
'''.replace('Path(DEST)','Path('+repr(N)+')')
 output=execute(n,"env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=55)
 v=json.loads(output.strip().splitlines()[-1]);(H/'FIXED10_ACTUAL_CHECKPOINT_CPU_ADMISSION.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 # Update the idle evaluation owner only; no active native attempt is interrupted.
 code=r'''from pathlib import Path
import json,os,signal,time
D=Path(DEST);v=json.loads((D/'EVALUATION_STATUS.json').read_text())
assert v['phase'].startswith('waiting_'),v['phase']
q=Path('/proc')/str(v['pid'])/'cmdline'
if q.exists() and str(D/'fixed10_native_evaluation_owner.py').encode() in q.read_bytes().split(bytes([0])):os.kill(v['pid'],signal.SIGTERM)
print(json.dumps(dict(stopped_idle_owner=v['pid'])))'''.replace('Path(DEST)','Path('+repr(N)+')')
 print(execute(n,'python3 -c '+shlex.quote(code),timeout=20))
 ns.put(str(H/'fixed10_native_evaluation_owner.py'),N+'/fixed10_native_evaluation_owner.py')
 code=r'''from pathlib import Path
import json,subprocess,time
D=Path(DEST);P=Path('/opt/data/private/qawm_assembly')
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'fixed10_native_evaluation_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'evaluation-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),infrastructure_failures_not_policy_SR=True,epoch=time.time());(D/'VALIDATED_EVALUATION_OWNER_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))'''.replace('Path(DEST)','Path('+repr(N)+')')
 print(execute(n,'python3 -c '+shlex.quote(code),timeout=20))
finally:s.close();ns.close();a.close();n.close()
