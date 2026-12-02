"""Exercise original and independently compiled real floor-QP functions on CPU."""
from pathlib import Path
import itertools
import json
import os
import sys
import time
import torch
from scipy.spatial.transform import Rotation

torch.set_num_threads(1)
F = Path(__file__).resolve().parent
S = F.parent
sys.path.insert(0, str(S.parent / 'intermediate-M0-transfer-v18/runtime'))
from tiny_qp_tensors import prepare_floor_geometry, floor_normal_prepared
from fused_pressure_contractions_v155 import clone_function
from fused_pressure_contractions_v148 import optimized_pressure


if __name__ == '__main__':
    pressure = floor_normal_prepared.__globals__['secondary_pressure']
    candidate = clone_function(floor_normal_prepared, {'secondary_pressure': optimized_pressure(pressure)})
    reference_compiled = torch.compile(floor_normal_prepared, backend='eager', fullgraph=True)
    candidate_compiled = torch.compile(candidate, backend='eager', fullgraph=True)
    rows = []
    for dtype in [torch.float32, torch.float64]:
        for batch in [1, 16]:
            corners = torch.tensor(list(itertools.product((-.5, .5), repeat=3)), dtype=dtype)
            R = torch.tensor(Rotation.from_euler('xyz', [[i*.03, i*.02, 0.] for i in range(batch)]).as_matrix(), dtype=dtype)
            lever = torch.einsum('bij,nj->bni', R, corners)
            gap = (lever[..., 2] - lever[..., 2].amin(-1, keepdim=True)) * 50e-6
            pack = prepare_floor_geometry(lever, gap, .002)
            for normal_v in [-2e-5, 0., 2e-5]:
                y = torch.full((batch, 3), normal_v, dtype=dtype)
                with torch.no_grad():
                    expected = reference_compiled(y, pack)
                    actual = candidate_compiled(y, pack)
                    again = reference_compiled(y, pack)
                validity_equal = torch.equal(expected[-1], actual[-1])
                errors = [float((a-b).abs().max()) for a,b in zip(expected[:-1], actual[:-1])]
                assert validity_equal and max(errors) <= 1e-10
                assert all(torch.equal(a,b) for a,b in zip(expected, again))
                rows.append(dict(dtype=str(dtype), batch=batch, normal_velocity=normal_v,
                                 validity_equal=validity_equal, max_abs_errors=errors,
                                 all_outputs_bitwise_equal=all(torch.equal(a,b) for a,b in zip(expected, actual))))
    assert not torch.cuda.is_initialized()
    result = dict(phase='CPU_real_pressure_regression_passed', pid=os.getpid(), epoch=time.time(),
                  cases=rows, full_pressure_supports_retained=256,
                  CUDA_started=False, model_weights_loaded=False,
                  actual_full_world_GPU_qualification_still_required=True,
                  production_speedup_claim=False)
    (F / 'REAL_PRESSURE_COMPILER_CPU_CHECKS_V160.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(phase=result['phase'], cases=len(rows), all_validity_equal=True,
                         all_bitwise_equal=all(r['all_outputs_bitwise_equal'] for r in rows))))
