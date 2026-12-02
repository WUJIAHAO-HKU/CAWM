from pathlib import Path
import ast,json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
D='/opt/qawm-contact/round11/exact-fixed-point-qualification-v86'
if __name__=='__main__':
 source=(HERE/'qualify_fused_tiny_qp_v79.py').read_text()
 source=source.replace('from fused_tiny_qp_candidate_v76 import FusedTinyQPContact,disable_triton_fp_fusion',
  'from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion\n  from exact_fixed_point_contact_v85 import ExactFixedPointContact as FusedTinyQPContact,record_dynamic_source')
 source=source.replace("  package=DiagnosticPolicy(plan,device='cuda:0');model=package.model", "  with record_dynamic_source():package=DiagnosticPolicy(plan,device='cuda:0')\n  model=package.model")
 source=source.replace("compile_options=compile_receipt)","compile_options=compile_receipt,fixed_point_stats=fused.fixed_point_stats)")
 source=source.replace("native_admission_requires_review=True,source_sha256=fused.source_sha256)","native_admission_requires_review=True,source_sha256=fused.source_sha256,fixed_point_stats=fused.fixed_point_stats)")
 ast.parse(source);path=HERE/'qualify_exact_fixed_point_v86.py';path.write_text(source,encoding='utf8')
 c=connection('10.103.9.37',50791);s=c.open_sftp()
 try:
  mkdir(s,D)
  for name in ['fused_tiny_qp_candidate_v76.py','exact_fixed_point_contact_v85.py','qualify_exact_fixed_point_v86.py','qualify_deferred_residual_v57.py']:
   s.put(str(HERE/name),D+'/'+name)
  code=r'''from pathlib import Path
import json,hashlib,os,subprocess,time
D=Path(DIR);script=D/'qualify_exact_fixed_point_v86.py';assert not (D/'START.json').exists()
contract=dict(scope='Inference execution only; no training/architecture/physics-limit change',
 exact_exit='Skip remaining deterministic updates only when velocity,omega,normal impulse,tangent impulse and valid_all are bitwise unchanged for the entire batch',
 derivative='Value equality does not prove derivative equality; training keeps every original iteration',
 comparison='Same5visual histories, B1H1 and B16H5, all predicted tensors and original physical validity',
 final_SR=None,native_deployment_admission=False)
(D/'COMPARISON_CONTRACT.json').write_text(json.dumps(contract,indent=2)+'\n')
env=dict(os.environ,PYTHONPATH='/opt/data/private/qawm_assembly:/opt/data/private/qawm_assembly/Mini:/opt/data/private/qawm_assembly/src',CUDA_VISIBLE_DEVICES='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env.pop('TORCH_COMPILE_DISABLE',None)
p=subprocess.Popen(['/opt/qawm-contact/envs/train/bin/python','-u',str(script)],env=env,cwd='/opt/qawm-contact',stdout=(D/'qualification.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
v=dict(pid=p.pid,epoch=time.time(),source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),formal_SR=None,not_deployed=True)
(D/'START.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v))
'''
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code.replace('DIR',repr(D))),30))
 finally:s.close();c.close()
 (HERE/'EXACT_FIXED_POINT_START_V86.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result))
