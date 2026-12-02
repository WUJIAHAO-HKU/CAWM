"""Run the registered fine-step unit-scaled fixture and its independent replay."""
from pathlib import Path
import subprocess,sys,json
D=Path(__file__).resolve().parent
selection=dict(first='task1-final-r1',second='task1-final-r2',source='task1_native_final.py',physical_dt_s=1/24000)
(D/'TASK1_CANONICAL.json').write_text(json.dumps(selection,indent=2))
for index in (1,2):
    name=f'task1-final-r{index}'
    args=[sys.executable,'-u',str(D/selection['source']),'--output',str(D/name)]
    if index==2:args+=['--compare',str(D/selection['first'])]
    with (D/(name+'.log')).open('w') as stream:
        code=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,timeout=1800).returncode
    p=D/name/'result.json'
    if code or not p.exists():raise RuntimeError('Task1 process failed: '+name)
    result=json.loads(p.read_text())
    if not result['endpoint']['success']:
        (D/'TASK1_PAIR_RESULT.json').write_text(json.dumps(dict(passed=False,run=name,result=result),indent=2));break
else:
    comparison=result['fresh_process_replay']
    (D/'TASK1_PAIR_RESULT.json').write_text(json.dumps(dict(passed=bool(comparison['position_agreement_0_1um'] and comparison['force_agreement_1e_14N']),result=result),indent=2))
