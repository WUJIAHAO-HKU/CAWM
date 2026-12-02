"""Compare cache certificates to exhaustive KKT on saved training QPs."""
from pathlib import Path
import inspect, json, signal, sys, time, os, fcntl, subprocess
import torch

D = Path(__file__).resolve().parent
Q = D.parent / 'support-qp-speed-v183'
sys.path.insert(0, str(Q))
import reference_small_position_qp as module
from early_kkt_projection import accelerated
from cached_projection import cached_projection

signal.alarm(180)
lease=Path('/opt/qawm-contact/leases/gpu1.lock').open('a+')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(r.split(',')[0].strip()==uuid for r in apps.splitlines()),'GPU1 occupied'
os.environ['CUDA_VISIBLE_DEVICES']='1'
torch.cuda.set_per_process_memory_fraction(.1,0)
torch.set_num_threads(1)
source = inspect.getsource(module)
expanded = D / 'expanded_reference.py'
expanded.write_text(source.replace('constraints>5 or dimension>4', 'constraints>13 or dimension>7'))
import expanded_reference
reference = expanded_reference.minimum_metric_projection
fallback = accelerated(reference)
cached = cached_projection(fallback, module.PositionQPResult)
records = torch.load(Q / 'actual-support-QPs.pt', map_location='cpu', weights_only=True)
g = torch.Generator().manual_seed(189)
cases = []
for i, r in enumerate(records):
    A, b, w, kw = r['A'], r['b'], r['w'], r['kwargs']
    cases.append((f'{i}-original', A, b, w, kw))
    cases.append((f'{i}-repeat', A, b, w, kw))
    for factor in (1e-8, 1e-6, 1e-4):
        perturbed = b + torch.randn(b.shape, generator=g, dtype=b.dtype) * factor
        cases.append((f'{i}-rhs-{factor}', A, perturbed, w, kw))
    changed_A = A + torch.randn(A.shape, generator=g, dtype=A.dtype) * 1e-3
    cases.append((f'{i}-rows', changed_A, b, w, kw))
    cases.append((f'{i}-permuted', A.flip(1), b.flip(1), w, kw))
    cases.append((f'{i}-single', A[:1], b[:1], w, kw))
# Explicitly conflicting halfspaces force the invalid-row fallback.
A = torch.tensor([[[1., 0.], [-1., 0.]]])
cases += [('infeasible', A, torch.ones(1, 2), torch.ones(2), {}),
          ('zero', A, -torch.ones(1, 2), torch.ones(2), {}),
          ('different-active', A, torch.tensor([[.2, -1.]]), torch.ones(2), {})]
details = []
with torch.no_grad():
    _,A,b,w,kw=cases[0];A,b,w=A.cuda(),b.cuda(),w.cuda()
    reference(A,b,w,**kw);fallback(A,b,w,**kw);cached(A,b,w,**kw);torch.cuda.synchronize()
    cached.clear()
with torch.no_grad():
    for name, A, b, w, kw in cases:
        A,b,w=A.cuda(),b.cuda(),w.cuda()
        torch.cuda.synchronize(); start = time.perf_counter(); ref = reference(A, b, w, **kw); torch.cuda.synchronize(); rt = time.perf_counter() - start
        torch.cuda.synchronize(); start = time.perf_counter(); uncached = fallback(A, b, w, **kw); torch.cuda.synchronize(); et = time.perf_counter() - start
        torch.cuda.synchronize(); start = time.perf_counter(); out = cached(A, b, w, **kw); torch.cuda.synchronize(); ct = time.perf_counter() - start
        good = torch.equal(ref.valid, out.valid)
        for field in ['displacement', 'maximum_violation', 'metric_cost']:
            good &= torch.allclose(getattr(ref, field), getattr(out, field), rtol=1e-6, atol=1e-9)
        details.append(dict(name=name, passed=bool(good), reference_s=rt, early_KKT_s=et, cached_s=ct,
                            displacement_error=float((ref.displacement-out.displacement).abs().max())))
# Autograd must continue through the exhaustive reference, with identical grads.
A, b, w = [x.cuda() for x in cases[0][1:4]]
b1 = b.clone().requires_grad_(); b2 = b.clone().requires_grad_()
r1 = reference(A, b1, w); r2 = cached(A, b2, w)
g1, = torch.autograd.grad(r1.displacement.square().sum(), b1)
g2, = torch.autograd.grad(r2.displacement.square().sum(), b2)
result = dict(schema='qawm-exclusive-active-cache-GPU-v189', cases=len(details),
              passed=all(x['passed'] for x in details),
              gradient_equal=bool(torch.equal(g1, g2)), cache_statistics=cached.statistics,
              reference_s=sum(x['reference_s'] for x in details),
              early_KKT_s=sum(x['early_KKT_s'] for x in details),
              cached_s=sum(x['cached_s'] for x in details),
              native_admitted=False, device=torch.cuda.get_device_name(0), GPU_uuid=uuid, peak_allocated_bytes=torch.cuda.max_memory_allocated(), details=details)
(D/'GPU_BENCHMARK.json').write_text(json.dumps(result, indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='details'}))
assert result['passed'] and result['gradient_equal']
