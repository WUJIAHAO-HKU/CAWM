"""Exclusive GPU correctness/timing comparison for actual captured contact QPs."""
from pathlib import Path
import fcntl,json,os,signal,subprocess,time
import torch
from early_kkt_projection import accelerated
from expanded_reference import minimum_metric_projection as reference

signal.alarm(180);torch.set_num_threads(1)
D=Path(__file__).resolve().parent
lease=Path('/opt/qawm-contact/leases/gpu1.lock').open('a+')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(r.split(',')[0].strip()==uuid for r in apps.splitlines()),'GPU1 occupied'
os.environ['CUDA_VISIBLE_DEVICES']='1'
torch.cuda.set_per_process_memory_fraction(.10,0)
records=torch.load(D/'actual-support-QPs.pt',map_location='cpu',weights_only=True)
g=torch.Generator().manual_seed(183);cases=[]
for i,r in enumerate(records):
    values=[r['b']]+[r['b']+torch.randn(r['b'].shape,generator=g,dtype=r['b'].dtype)*f for f in (1e-7,1e-5)]
    for j,b in enumerate(values):cases.append((f'{i}-{j}',r['A'].cuda(),b.cuda(),r['w'].cuda(),r['kwargs']))
fast=accelerated(reference);details=[];rt=ft=0.
def timed(fn,A,b,w,kwargs):
    torch.cuda.synchronize();t=time.perf_counter();v=fn(A,b,w,**kwargs);torch.cuda.synchronize()
    return v,time.perf_counter()-t
with torch.no_grad():
    # Warm libraries before comparing the same inputs on the exclusive device.
    _,A,b,w,k=cases[0];reference(A,b,w,**k);fast(A,b,w,**k);torch.cuda.synchronize()
    for name,A,b,w,k in cases:
        r,ts=timed(reference,A,b,w,k);f,fs=timed(fast,A,b,w,k);rt+=ts;ft+=fs
        accepted=bool(torch.equal(r.valid,f.valid) and torch.allclose(r.displacement,f.displacement,atol=1e-9,rtol=1e-6)
            and torch.allclose(r.maximum_violation,f.maximum_violation,atol=1e-9,rtol=1e-6)
            and torch.allclose(r.metric_cost,f.metric_cost,atol=1e-9,rtol=1e-6))
        details.append(dict(case=name,passed=accepted,max_displacement_error=float((r.displacement-f.displacement).abs().max()),
            active_sets_equal=bool(torch.equal(r.active_constraints,f.active_constraints)),reference_s=ts,candidate_s=fs))
result=dict(schema='qawm-exclusive-GPU-support-QP-comparison-v185',cases=len(details),all_passed=all(x['passed'] for x in details),
    device=torch.cuda.get_device_name(0),GPU_uuid=uuid,reference_s=rt,candidate_s=ft,speedup=rt/ft,
    peak_allocated_bytes=torch.cuda.max_memory_allocated(),details=details,
    scope='Captured training inputs with two small perturbations, isolated QP only; no full planner speed claim')
(D/'GPU_BENCHMARK.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='details'}))
assert result['all_passed']
