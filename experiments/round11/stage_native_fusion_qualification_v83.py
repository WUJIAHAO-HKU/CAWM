"""Queue a native4090 check only after complete A100 equivalence and a speed gain."""
from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
D=S+'/fused-tiny-QP-native-v83'
def prepare():
 s=(HERE/'qualify_fused_tiny_qp_v79.py').read_text()
 s=s.replace("Path('/opt/qawm-contact/tools/private-native-compiler-v75/READY.json')","D/'SYSTEM_COMPILER.json'")
 a=s.index("  lease=Path('/opt/qawm-contact/leases/gpu0.lock')")
 b=s.index("  import torch\n",a)
 s=s[:a]+'''  signal.signal(signal.SIGALRM,timeout);signal.alarm(6*86400)
  until=time.time()+6*86400
  while not (D/'A100_PROOF_COMPLETE.json').exists():
   save(phase='waiting_complete_A100_numerical_and_speed_proof_before_GPU');time.sleep(20)
   if time.time()>=until:raise TimeoutError('A100 prerequisite proof did not complete')
  prerequisite=json.loads((D/'A100_PROOF_COMPLETE.json').read_text())
  proof=json.loads((D/'A100_STATUS_PROOF.json').read_text())
  assert hashlib.sha256((D/'A100_STATUS_PROOF.json').read_bytes()).hexdigest()==prerequisite['sha256']
  assert proof['phase']=='complete' and len(proof['rows'])==10
  assert all(r['all_forward_tensors_bitwise_equal'] for r in proof['rows'])
  assert proof['source_sha256']==hashlib.sha256((D/'fused_tiny_qp_candidate_v76.py').read_bytes()).hexdigest()
  if prerequisite['steady_speedup']<1.2:
   save(phase='native_GPU_check_cancelled_no_reliable_A100_gain',A100_speedup=prerequisite['steady_speedup']);return
  lease=Path('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock').open('a+')
  save(phase='waiting_native_shared_GPU_lease_after_complete_A100_proof',A100_speedup=prerequisite['steady_speedup'])
  fcntl.flock(lease,fcntl.LOCK_EX);signal.alarm(2400)
  uuid=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
  until=time.time()+120
  while True:
   apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
   if not any(row.split(',')[0].strip()==uuid for row in apps.splitlines()):break
   if time.time()>=until:raise RuntimeError('Native GPU remains occupied despite the acquired shared lease')
   time.sleep(5)
'''+s[b:]
 s=s.replace("S/'jobs/M0-release-pruning-v42-development-H10/plan.json'","S/'jobs/M0-static-clearance-v68-development-H10/plan.json'")
 s=s.replace("S/'deferred-sync-A100-v67/NOMINAL_PLAN_FIXTURES.json'","D/'NOMINAL_PLAN_FIXTURES.json'")
 anchor="    candidate,right_s=predict(b,actions,lambda:fused);right=tensors(candidate)"
 assert s.count(anchor)==1
 s=s.replace(anchor,anchor+'''
    import dataclasses
    scoring_module=next(sys.modules[cls.__module__] for cls in type(package.planner).__mro__
     if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
    budget=dataclasses.replace(package.planner.budget,horizon=horizon,candidates=batch)
    for key in ['declared_tool_static_validity','declared_tool_static_clearance_m']:
     left['.'+key]=getattr(baseline,key).detach().cpu();right['.'+key]=getattr(candidate,key).detach().cpu()
    ls,lv=scoring_module.trajectory_scores(baseline,budget);rs,rv=scoring_module.trajectory_scores(candidate,budget)
    left['.actual_MPPI_scores']=ls.detach().cpu();right['.actual_MPPI_scores']=rs.detach().cpu()
    left['.actual_MPPI_validity']=lv.detach().cpu();right['.actual_MPPI_validity']=rv.detach().cpu()
''')
 ast.parse(s);return s

if __name__=='__main__':
 source=prepare();(HERE/'qualify_native_fused_tiny_qp_v83.py').write_text(source,encoding='utf8')
 n=connection('219.223.181.7',25118);a=connection('10.103.9.37',50791);sn=n.open_sftp();sa=a.open_sftp()
 try:
  mkdir(sn,D)
  for name in ['fused_tiny_qp_candidate_v76.py','qualify_native_fused_tiny_qp_v83.py','qualify_deferred_residual_v57.py']:
   sn.put(str(HERE/name),D+'/'+name)
  with sa.open(S+'/deferred-sync-A100-v67/NOMINAL_PLAN_FIXTURES.json','rb') as f:data=f.read()
  with sn.open(D+'/NOMINAL_PLAN_FIXTURES.json','wb') as f:f.write(data)
  code=r'''from pathlib import Path
import json,hashlib,os,subprocess,time
D=Path(DIR);assert not (D/'START.json').exists()
compiler=dict(CC='/usr/bin/gcc',CXX='/usr/bin/g++',C_shared_library_smoke=True,CPP17_shared_library_smoke=True,
 source='Existing native Ubuntu20 compiler; private-library smokes qualified on identical compiler version, and actual Triton smoke is required in this worker',
 local_CPU_compatibility={'torch':'2.7.0+cu128','triton':'3.3.0','CUDA_started':False})
# Run actual local C/C++ compile tests, without CUDA or SDK.
for suffix,program,flags,text in [('c','gcc',[],'int add(int a,int b){return a+b;}'),('cpp','g++',['-std=c++17'],'#include <vector>\nextern "C" int add(int a,int b){std::vector<int> v{a,b};return v[0]+v[1];}')]:
 p=D/('cpu-smoke.'+suffix);p.write_text(text.replace('\\n','\n'))
 subprocess.run(['/usr/bin/'+program,'-shared','-fPIC',*flags,str(p),'-o',str(D/('cpu-smoke-'+suffix+'.so'))],check=True,timeout=60)
import ctypes
for suffix in ['c','cpp']:assert ctypes.CDLL(str(D/('cpu-smoke-'+suffix+'.so'))).add(2,3)==5
(D/'SYSTEM_COMPILER.json').write_text(json.dumps(compiler,indent=2)+'\n')
script=D/'qualify_native_fused_tiny_qp_v83.py'
env=dict(os.environ,PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
env.pop('TORCH_COMPILE_DISABLE',None)
p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(script)],env=env,cwd='/opt/data/private/qawm_assembly',stdout=(D/'qualification.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),formal_SR=None,not_deployed=True,
 prerequisite='All10 A100 full-model comparisons bitwise equal plus mean steady gain>=1.2; then acquire the native shared lease without interrupting a trial',
 actual_native_static_constraint_and_MPPI_score_checked=True)
(D/'START.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''
  result=json.loads(execute(n,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(code.replace('DIR',repr(D))),90))
 finally:sn.close();sa.close();n.close();a.close()
 (HERE/'NATIVE_FUSION_QUALIFICATION_START_V83.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
