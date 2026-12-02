"""Queue the mirrored own-seed CPU cohort after native evaluation releases GPU."""
from pathlib import Path
import hashlib,json,shlex,subprocess,sys,os
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/native-CPU-grounding-offload-v1'
A='/opt/qawm-contact/round11/native-CPU-grounding-patch-reference-v1'

def main():
 a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);s=a.open_sftp();d=n.open_sftp()
 try:
  for path in [D+'/qualification',D+'/reference']:mkdir(d,path)
  with s.open(A+'/RESULT.json') as f:reference=json.loads(f.read().decode())
  assert reference['phase']=='one_isolated_CPU_grounding_step_recorded' and reference['torch_version']=='2.7.1+cu128'
  for name in ['ONE_STEP.pt','RESULT.json']:
   with s.open(A+'/'+name,'rb') as source,d.open(D+'/reference/'+name,'wb') as target:
    target.set_pipelined(True)
    while True:
     block=source.read(1024*1024)
     if not block:break
     target.write(block)
  for local,remote in [('CPU_grounding_patch_equivalence_probe.py','qualification/probe.py'),('native_CPU_grounding_owner.py','native_CPU_grounding_owner.py')]:
   compile((HERE/local).read_text(encoding='utf-8'),local,'exec');d.put(str(HERE/local),D+'/'+remote)
  manifest=dict(files={remote:hashlib.sha256((HERE/local).read_bytes()).hexdigest() for local,remote in
   [('CPU_grounding_patch_equivalence_probe.py','qualification/probe.py'),('native_CPU_grounding_owner.py','native_CPU_grounding_owner.py')]},
   reference_checkpoint_sha256=reference['source_checkpoint_sha256'],
   numerical_criteria=dict(term_relative_max=1e-5,relative_gradient_L2_max=1e-4,after_parameter_abs_max=1e-6),
   maximum_CPU_workers=4,threads_per_worker=3,native_CPU_cores_reserved=8,GPU_jobs_started=0,
   native_GPU_latency_measurement_concurrency=False,actual_complete_teacher_preempts_CPU_jobs=True)
  with d.open(D+'/EXECUTION_MANIFEST.json','w') as f:f.write(json.dumps(manifest,indent=2))
  code=r'''from pathlib import Path
import subprocess,json,os
D=Path(%r);assert not (D/'DEPLOY.json').exists()
p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'native_CPU_grounding_owner.py')],
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='/opt/qawm-contact/source-v4-kernel5',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
 stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,root=str(D),GPU_jobs_started=0);(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))
'''%D
  result=json.loads(execute(n,'python3 -c '+shlex.quote(code),timeout=30))
  flags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0
  with (HERE/'native-CPU-return.log').open('ab') as log:
   p=subprocess.Popen([sys.executable,'-u',str(HERE/'return_native_CPU_seed_checkpoints.py')],stdout=log,stderr=subprocess.STDOUT,creationflags=flags)
  result['local_checkpoint_return_owner_pid']=p.pid
  (HERE/'NATIVE_CPU_GROUNDING_OFFLOAD_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();d.close();a.close();n.close()

if __name__=='__main__':main()
