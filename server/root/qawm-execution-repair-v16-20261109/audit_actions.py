"""Recompute recorded action, candidate shape and executed-budget consistency."""
from pathlib import Path
import gzip,json
import numpy as np
import torch
D=Path(__file__).resolve().parent
rows=[]
for directory in D.glob('utility-*'):
    if not directory.is_dir() or not (directory/'result.json').exists():continue
    result=json.loads((directory/'result.json').read_text())
    if not result.get('completed'):continue
    with gzip.open(directory/'control-000.pt.gz','rb') as stream:data=torch.load(stream,weights_only=False)
    planned=data['planner']['planner'];config=result['configuration']
    checks=dict(action_equals_first_planned=np.array_equal(planned['returned_sequence'][0],data['action']),
      action_equals_sent=np.array_equal(result['actions'][0],data['action']),
      budget_matches=all(planned['budget'][k]==config[k] for k in ('profile','horizon','candidates','iterations')),
      finite_scores=all(np.isfinite(it['scores']).all() for it in planned['iterations']),
      candidate_shapes=all(np.asarray(it['proposals']).shape==(config['candidates'],config['horizon'],5) for it in planned['iterations']),
      qat_kernel_used=result['kernel_calls'].get(config['profile'],0)>0)
    rows.append(dict(path=str(directory),checks=checks,passed=all(checks.values())))
report=dict(passed=bool(rows) and all(row['passed'] for row in rows),trials=rows)
(D/'NATIVE_ACTION_AUDIT.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
if not report['passed']:raise SystemExit(1)
