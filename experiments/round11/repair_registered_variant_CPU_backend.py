"""Preserve the failed CPU/GPU-backend mismatch and use an explicit CPU plan."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
from stage_registered_variant_native_v2 import WORKER

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly';R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/registered-variant-native-factory-v2-CPU-tensor'

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import hashlib,json,os,shutil
R=Path(%r);D=Path(%r);old=R/'registered-variant-native-factory-v2'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
failed=read(old/'status.json');assert failed['phase']=='failed' and 'CUDA Tensor inputs required' in failed['error']
if D.exists():raise RuntimeError('Preserve existing explicit CPU-backend proof')
D.mkdir();shutil.copytree(old/'package',D/'package')
for name in ['training-receipt.json','TRAINING_PROTOCOL.json','VISUAL_GEOMETRY_BINDING.json','TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json']:shutil.copy2(old/name,D/name)
os.link(old/'checkpoint.pt',D/'checkpoint.pt')
def rebase(value):
 if isinstance(value,dict):return {k:rebase(v) for k,v in value.items()}
 if isinstance(value,list):return [rebase(v) for v in value]
 if isinstance(value,str) and value.startswith(str(old)+'/'):return str(D)+value[len(str(old)):]
 return value
plan=rebase(read(old/'plan.json'));plan.update(inference_backend='tensor',compile_geometry=False,
 execution_scope='Explicit CPU tensor-backend registered-variant construction/current-RGB proof; GPU deployment comparison remains unexecuted')
(D/'plan.json').write_text(json.dumps(plan,indent=2))
(D/'PREVIOUS_CPU_BACKEND_FAILURE.json').write_text(json.dumps(dict(actual_previous_failure=failed,
 actual_separately_trained_checkpoint_sha256=sha(D/'checkpoint.pt'),only_CPU_test_backend_binding_changed=True,
 native_GPU_pipeline_or_weights_changed=False),indent=2))
print('prepared')
'''%(R,D)
        execute(c,'python3 -c '+shlex.quote(code),timeout=30)
        with s.open(D+'/check_current_variant.py','w') as f:f.write(WORKER)
        code="from pathlib import Path;import json,subprocess,os;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'check_current_variant.py')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=%r,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),stdout=(D/'CPU-check.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D));(D/'DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,P+'/envs/isaac-glibc235/bin/python',P+':'+P+'/Mini:'+P+'/src')
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'REGISTERED_VARIANT_NATIVE_V2_CPU_TENSOR_DEPLOY.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
