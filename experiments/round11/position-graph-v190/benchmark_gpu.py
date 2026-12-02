"""Exclusive warmed GPU comparison; separate cold graph setup from inference."""
from pathlib import Path
import fcntl, json, os, signal, subprocess, sys, time
import torch
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'support-qp-speed-v183'))
sys.path.insert(0,str(D.parent/'integrated-release-v7-margin2'))
from expanded_reference import minimum_metric_projection as reference, PositionQPResult
from early_kkt_projection import accelerated
from cuda_graph_kernel import CapturedContactKernel
from tensor_projection import CapturedPositionQP
from cases import make_cases

signal.alarm(240);torch.set_num_threads(1)
lease=Path('/opt/qawm-contact/leases/gpu1.lock').open('a+')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(r.split(',')[0].strip()==uuid for r in apps.splitlines()),'GPU1 occupied'
os.environ['CUDA_VISIBLE_DEVICES']='1'
torch.cuda.set_per_process_memory_fraction(.1,0)
early=accelerated(reference);candidate=CapturedPositionQP(early,PositionQPResult,CapturedContactKernel)
cases=make_cases(D);details=[];cold=[]
def timed(fn,A,b,w,kw):
    torch.cuda.synchronize();t=time.perf_counter();v=fn(A,b,w,**kw);torch.cuda.synchronize()
    return v,time.perf_counter()-t
with torch.no_grad():
    signatures=set()
    for name,A,b,w,kw in cases:
        A,b,w=A.cuda(),b.cuda(),w.cuda()
        signature=(tuple(A.shape),kw.get('feasibility_tolerance',1e-11))
        if signature not in signatures:
            reference(A,b,w,**kw);early(A,b,w,**kw)
            _,elapsed=timed(candidate,A,b,w,kw);cold.append(dict(shape=list(A.shape),seconds=elapsed));signatures.add(signature)
        r,rt=timed(reference,A,b,w,kw);e,et=timed(early,A,b,w,kw);c,ct=timed(candidate,A,b,w,kw)
        accepted=bool(torch.equal(r.valid,c.valid))
        for field in ['displacement','maximum_violation','metric_cost']:
            accepted &= bool(torch.allclose(getattr(r,field),getattr(c,field),rtol=1e-6,atol=1e-9))
        details.append(dict(case=name,passed=accepted,reference_s=rt,early_KKT_s=et,captured_s=ct,
                            maximum_displacement_error=float((r.displacement-c.displacement).abs().max())))
result=dict(schema='qawm-captured-position-GPU-v190',cases=len(details),all_passed=all(x['passed'] for x in details),
            reference_s=sum(x['reference_s'] for x in details),early_KKT_s=sum(x['early_KKT_s'] for x in details),
            captured_s=sum(x['captured_s'] for x in details),cold_graph_setup=cold,details=details,
            native_admitted=False,device=torch.cuda.get_device_name(0),GPU_uuid=uuid,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),gradient_enabled_calls_use_reference=True)
(D/'GPU_BENCHMARK.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='details'}))
assert result['all_passed']
