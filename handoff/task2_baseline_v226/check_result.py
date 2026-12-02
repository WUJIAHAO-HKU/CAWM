"""Summarize the live policy route without distributing per-episode model inputs."""
from pathlib import Path
import hashlib,json
p=Path(__file__).resolve().parent; run=p/'check-dev'
episode=json.loads((run/'episode.json').read_text())
rows=[json.loads(l) for l in (run/'native/vdw_trace.jsonl').read_text().splitlines()]
checks=[row['passed'] for row in episode['sensor_audits']]
assert episode['outcome']=='task_timeout' and episode['executed_controls']==len(rows)==300
assert len(checks)==301 and all(checks)
assert all(row['backend_advances']==12 for row in rows)
assert episode['actions'][0]!=episode['actions'][2]
doc=dict(scope='Interface qualification with smoke policy only',seed=episode['episode_seed'],
outcome=episode['outcome'],executed_controls=len(rows),camera_audits_passed=sum(checks),
solver_advances=sum(row['backend_advances'] for row in rows),backend_sha256=hashlib.sha256((p/'backend.so').read_bytes()).hexdigest(),
mechanics=json.loads((p/'mechanics-check.json').read_text()),episode_path=str(run/'episode.json'))
(p/'QUALIFICATION.json').write_text(json.dumps(doc,indent=2));print(doc)
