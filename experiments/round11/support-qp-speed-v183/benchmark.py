"""Bounded CPU comparison on captured training QPs, never evaluation episodes."""
import inspect
import json
import signal
import time
from pathlib import Path
import torch
import reference_small_position_qp as module
from early_kkt_projection import accelerated

signal.alarm(300)
torch.set_num_threads(1)
root = Path(__file__).resolve().parent
source = inspect.getsource(module.minimum_metric_projection)
assert source.count('constraints>5 or dimension>4') == 1
scope = dict(module.minimum_metric_projection.__globals__)
exec(source.replace('constraints>5 or dimension>4','constraints>13 or dimension>7'), scope)
reference = scope['minimum_metric_projection']
# inspect.getsource cannot access exec strings; retain a real source module.
expanded = root / 'expanded_reference.py'
expanded.write_text(inspect.getsource(module).replace('constraints>5 or dimension>4','constraints>13 or dimension>7'))
import expanded_reference
reference = expanded_reference.minimum_metric_projection
fast = accelerated(reference)
records = torch.load(root/'actual-support-QPs.pt', map_location='cpu', weights_only=True)
g = torch.Generator().manual_seed(183)
cases = []
for i,r in enumerate(records):
    cases.append((str(i),r['A'],r['b'],r['w'],r['kwargs']))
    for factor in (1e-7, 1e-5):
        b = r['b'] + torch.randn(r['b'].shape, generator=g, dtype=r['b'].dtype) * factor
        cases.append((str(i)+'-perturbed-'+str(factor),r['A'],b,r['w'],r['kwargs']))
details = [];reference_total=0.;fast_total=0.
with torch.no_grad():
    for name,A,b,w,kwargs in cases:
        t=time.perf_counter();r=reference(A,b,w,**kwargs);rt=time.perf_counter()-t
        t=time.perf_counter();f=fast(A,b,w,**kwargs);ft=time.perf_counter()-t
        reference_total+=rt;fast_total+=ft
        agreement = torch.equal(r.valid,f.valid) and torch.allclose(r.displacement,f.displacement,rtol=1e-6,atol=1e-9)
        agreement &= torch.allclose(r.maximum_violation,f.maximum_violation,rtol=1e-6,atol=1e-9)
        agreement &= torch.allclose(r.metric_cost,f.metric_cost,rtol=1e-6,atol=1e-9)
        details.append(dict(case=name,passed=bool(agreement),max_displacement_error=float((r.displacement-f.displacement).abs().max()),
            active_set_identical=bool(torch.equal(r.active_constraints,f.active_constraints)),reference_s=rt,candidate_s=ft))
result=dict(schema='qawm-inference-support-QP-candidate-v183',
    captured_QPs=len(records),test_cases=len(cases),all_passed=all(x['passed'] for x in details),
    reference_s=reference_total,candidate_s=fast_total,speedup=reference_total/fast_total,
    device='CPU, one thread',training_behavior='Reference solver whenever gradients are enabled',
    admitted_to_native=False,scope='QP kernels only; complete planner agreement and latency remain unmeasured',details=details)
(root/'BENCHMARK.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='details'}))
assert result['all_passed']
