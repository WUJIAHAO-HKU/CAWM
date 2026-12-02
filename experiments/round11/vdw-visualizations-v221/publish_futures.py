"""Freeze the finite set of completed sampled forecasts before encoding video 2."""
from pathlib import Path
import json,time,sys,subprocess,os
D=Path(__file__).resolve().parent
# Wait for the individually requested independent snapshots, not the legacy
# exploratory queue. Its first independent samples are collected once.
keys=(5,55,95,167,209,225,245)
for _ in range(180):
    if all((D/f'm0_sample_{k}.jsonl').exists() and (D/f'm0_sample_{k}.jsonl').read_text().endswith('\n') for k in keys):break
    time.sleep(3)
else: raise TimeoutError('Timed out waiting for the requested M0 samples')
samples={}
for f in [D/'m0_futures.jsonl',*[D/f'm0_sample_{k}.jsonl' for k in keys]]:
    for line in f.read_text().splitlines():
        try:r=json.loads(line)
        except ValueError:continue
        if r['t']<=25.9:samples[r['t']]=r
assert all(r['status'] in ('perception only','imagined') for r in samples.values())
(D/'m0_display.jsonl').write_text(''.join(json.dumps(samples[t])+'\n' for t in sorted(samples)))
subprocess.run([sys.executable,str(D/'render.py'),'2'],check=True)
