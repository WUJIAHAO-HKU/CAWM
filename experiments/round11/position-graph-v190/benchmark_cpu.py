from pathlib import Path
import inspect, json, signal, sys, time
import torch
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D.parent/'support-qp-speed-v183'))
import expanded_reference as reference
from tensor_projection import minimum_metric_projection_tensors
from cases import make_cases
torch.set_num_threads(1)
signal.alarm(180)
details=[]
with torch.no_grad():
    for name,A,b,w,kwargs in make_cases(D):
        left=reference.minimum_metric_projection(A,b,w,**kwargs)
        right=reference.PositionQPResult(*minimum_metric_projection_tensors(A,b,w,kwargs.get('feasibility_tolerance',1e-11)))
        close=bool(torch.equal(left.valid,right.valid))
        for field in ['displacement','maximum_violation','metric_cost']:
            close &= bool(torch.allclose(getattr(left,field),getattr(right,field),rtol=1e-6,atol=1e-9))
        details.append(dict(case=name,passed=close,max_displacement_error=float((left.displacement-right.displacement).abs().max())))
result=dict(schema='qawm-capturable-position-CPU-v190',cases=len(details),all_passed=all(x['passed'] for x in details),details=details,
            native_admitted=False,scope='SPD rank certification equivalence; full solver still enumerates every subset')
(D/'CPU_BENCHMARK.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='details'}))
assert result['all_passed']
