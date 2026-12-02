"""Install only the numerically qualified original-function fusion for inference."""
from pathlib import Path
import hashlib,json,os,sys
import torch

def install(policy,proof_binding,verify_file):
 proof=json.loads(verify_file(proof_binding).read_text())
 if proof.get('phase')!='complete' or len(proof.get('rows',[]))!=10:
  raise RuntimeError('Complete native numerical proof required')
 if not all(r.get('all_forward_tensors_bitwise_equal') for r in proof['rows']):
  raise RuntimeError('Every complete predicted tensor and MPPI score must match')
 from fused_tiny_qp_candidate_v76 import FusedTinyQPContact,disable_triton_fp_fusion
 import fused_tiny_qp_candidate_v76 as implementation
 digest=hashlib.sha256(Path(implementation.__file__).read_bytes()).hexdigest()
 if proof['source_sha256']!=digest:raise RuntimeError('Qualified mathematical executor source differs')
 if str(torch.__version__)!=proof['torch'] or torch.cuda.get_device_name()!=proof['GPU']:
  raise RuntimeError('Native execution proof belongs to different hardware/software')
 model=policy.model;before=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]
 os.environ.update(CC='/usr/bin/gcc',CXX='/usr/bin/g++',TORCHINDUCTOR_COMPILE_THREADS='1',MAX_JOBS='1')
 os.environ.pop('TORCH_COMPILE_DISABLE',None)
 from torch._dynamo import config as dynamo_config
 dynamo_config.disable=False
 compilation=disable_triton_fp_fusion()
 previous=model.physics._mathematical_core;previous_handle=previous()
 raw=getattr(previous_handle,'reference',getattr(previous_handle,'function',None))
 if not callable(raw):raise RuntimeError('Original complete tensor program required')
 fused=FusedTinyQPContact(raw);qualified=set()
 receipt=dict(schema='qawm-qualified-original-tiny-QP-fusion-memory-v114',source_sha256=digest,
  proof=proof_binding,compile_options=compilation,signature_checks=[],actual_core_calls=0,
  numerical_equations_constraints_substeps_iterations_and_NN_unchanged=True,
  fused_runtime_active=True,reference_comparison_uses_eager_original=True,duplicate_reference_CUDA_graph_pools_created=False,exact_signature_mismatch_policy='Use original complete tensor executor and report the declined optimization',
  first_signature_reference_comparison_included_in_cold_timing=True)
 def execute(*args):
  if torch.is_grad_enabled():raise RuntimeError('Inference fusion cannot replace the training VJP')
  key=tuple((tuple(x.shape),str(x.dtype),str(x.device)) if torch.is_tensor(x) else ('constant',x) for x in args)
  if not receipt['fused_runtime_active']:
   receipt['actual_core_calls']+=1
   return raw(*args)
  baseline=raw(*args) if key not in qualified else None
  result=fused(*args);receipt['actual_core_calls']+=1
  if baseline is not None:
   equal=len(baseline)==len(result) and all(torch.equal(a,b) for a,b in zip(baseline,result))
   receipt['signature_checks'].append(dict(signature=str(key),all_outputs_bitwise_equal=equal))
   if not equal:
    receipt.update(fused_runtime_active=False,optimization_declined='Actual first-signature outputs differ; original complete solver retained')
    return baseline
   qualified.add(key)
  return result
 model.physics._mathematical_core=lambda:execute
 if before!=[(n,id(p),tuple(p.shape)) for n,p in model.named_parameters()]:raise RuntimeError('A learned module changed')
 original_act=policy.act
 def act(observation):
  action,record=original_act(observation)
  record['planner']['qualified_original_tensor_fusion']=dict(receipt)
  return action,record
 policy.act=act
 return receipt
