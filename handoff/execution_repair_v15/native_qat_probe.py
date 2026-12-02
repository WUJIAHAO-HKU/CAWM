"""Independent native CUDA W8A8 probe from the frozen synthetic checkpoint.
Operator verification only: never counted as a successful planning call.
"""
from pathlib import Path
from types import SimpleNamespace
import fcntl,gzip,hashlib,json,os,subprocess,sys,time
import numpy as np
D=Path(__file__).resolve().parent;V7=Path('/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106')
lease=open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+')
while True:
    fcntl.flock(lease,fcntl.LOCK_EX)
    if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    fcntl.flock(lease,fcntl.LOCK_UN);time.sleep(5)
sys.path.insert(0,str(V7));import run_bindings as native
import torch
from profiles import precision_phase
torch.set_num_threads(1);torch.manual_seed(1501)
base=torch.load(native.V4/'float/checkpoint.pt',map_location='cpu',weights_only=False)
m=native.restore(base,device='cuda');p=SimpleNamespace(model=m,planner=SimpleNamespace(),_static_residual_cache={})
exe,receipt=native.load_qat(p,V7/'qat/contact.pt',V7/'qat/contact-binding.json')
saved=torch.load(gzip.open(D/'task2-r5/policy-000-failed.pt.gz','rb'),weights_only=False)
h=torch.from_numpy(saved['posterior']['hidden']).cuda().float().flatten()
mm=torch._int_mm;arrays={};calls=[]
def logged(x,y,*a,**kw):
    z=mm(x,y,*a,**kw);i=len(calls)
    arrays[f'mm_{i}_x']=x.cpu().numpy();arrays[f'mm_{i}_y']=y.cpu().numpy();arrays[f'mm_{i}_z']=z.cpu().numpy()
    calls.append(dict(id=i,x_dtype=str(x.dtype),y_dtype=str(y.dtype),z_dtype=str(z.dtype),device=str(x.device)))
    return z
torch._int_mm=logged;checks=[]
with torch.no_grad(),exe.profile('W8A8'),precision_phase(m,'imagination'):
    for name,row in exe.layers.items():
        layer=row['layer'];x=h.repeat((layer.in_features+h.numel()-1)//h.numel())[:layer.in_features][None].repeat(16,1)
        y=layer(x);ref=row['fake_forward'](x)
        error=float((y-ref).abs().max());torch.testing.assert_close(y,ref,rtol=2e-4,atol=2e-5)
        checks.append(dict(operator=name,max_abs_error=error))
np.savez_compressed(D/'native_qat_operands.npz',**arrays)
integer_checks=[np.array_equal(arrays[f'mm_{i}_x'].astype(np.int32)@arrays[f'mm_{i}_y'].astype(np.int32),arrays[f'mm_{i}_z']) for i in range(len(calls))]
result=dict(data_origin='synthetic_checkpoint_actual_cuda_operator_probe',receipt=receipt,calls=calls,
  checks=checks,all_int32_products_exact=all(integer_checks),native_calls=len(calls),
  input_source='observed posterior hidden state repeated to operator width; numeric fixture',
  policy_action_generated=False,closed_loop_success=False,
  arrays_sha256=hashlib.sha256((D/'native_qat_operands.npz').read_bytes()).hexdigest(),
  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(D/'NATIVE_QAT_PROBE.json').write_text(json.dumps(result,indent=2));print('NATIVE_INT8',len(calls),'EXACT',all(integer_checks),flush=True)
