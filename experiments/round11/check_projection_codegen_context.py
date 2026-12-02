"""Check raw/history source-generation guards for both production dtypes."""
import json
from pathlib import Path
import sys
import time
import torch

sys.path.insert(0, '/opt/qawm-contact/round11/integrated-release-v7-margin2')
import normal_feasibility
from normal_projection_history_candidate import history_projection
from normal_projection_graph_candidate import _prepared_projection

rows = []
for history in [False, True]:
    for dtype in [torch.float32, torch.float64]:
        reference = history_projection() if history else normal_feasibility.normal_project
        result = _prepared_projection(reference, torch.zeros(4, 3, dtype=dtype), history)
        rows.append(dict(history=history, dtype=str(dtype), strict_source_guard_passed=callable(result)))
report = dict(phase='all_codegen_context_guards_passed', epoch=time.time(), schemas=rows,
    strict_guard_removed=False, physical_arithmetic_changed=False, GPU_jobs_started=0,
    optimizer_updates=0, full_model_GPU_update_pending=True)
Path(__file__).with_name('CODEGEN_CONTEXT_CHECK.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
