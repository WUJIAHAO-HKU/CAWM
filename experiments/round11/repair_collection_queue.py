"""Retry pre-SDK queue failures in new, separately recorded TRAIN groups."""
from pathlib import Path
import hashlib
import json
import shutil

R=Path(__file__).resolve().parent.parent
old=R/'contact-equilibrium-random-v3'
out=R/'contact-equilibrium-random-v4'
out.mkdir(exist_ok=False)
for p in old.iterdir():
    if p.is_file() and (p.suffix in ('.py','.json','.sh') or p.name=='README.md') and not p.name.startswith(('TARGET_', 'launch-')):
        shutil.copy2(p,out/p.name)
for name in ('source','private_geometry'):
    shutil.copytree(old/name,out/name)
catalogue=json.loads((old/'reset-catalogue.json').read_text())
entries=[]
for i,entry in enumerate(catalogue['entries'][1:4]):
    entry=dict(entry,episode_seed=2026111130+i,reset_group='equilibrium-queue-retry-v4-'+str(2026111130+i))
    entry['retries_infrastructure_only_attempt']=2026111116+i
    entries.append(entry)
(out/'reset-catalogue.json').write_text(json.dumps(dict(catalogue,entries=entries),indent=2))
p=out/'training_runner.py'
s=p.read_text()
old_wait="  fcntl.flock(lease,fcntl.LOCK_EX)\n  if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():raise RuntimeError('GPU occupied; no process interrupted')"
new_wait="""  wait_deadline=time.time()+21600
  while time.time()<wait_deadline:
   try:
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
    fcntl.flock(lease,fcntl.LOCK_UN)
   except BlockingIOError:pass
   time.sleep(10)
  else:raise RuntimeError('GPU idle wait expired without interrupting any process')"""
if old_wait not in s:raise RuntimeError('Unexpected runner preflight; preserve source')
p.write_text(s.replace(old_wait,new_wait))
protocol=json.loads((old/'COLLECTION_PROTOCOL.json').read_text())
protocol.update(training_ids=[e['episode_seed'] for e in entries],source_episodes=3,
                queue_fix='Wait for preceding CUDA context teardown; no GPU process interrupted',
                preserved_infrastructure_failures=[2026111116,2026111117,2026111118],
                original_physics_tolerances_unchanged=True)
(out/'COLLECTION_PROTOCOL.json').write_text(json.dumps(protocol,indent=2))
files={str(p.relative_to(out)):hashlib.sha256(p.read_bytes()).hexdigest() for p in out.rglob('*')
       if p.is_file() and p.name!='SOURCE_MANIFEST.json' and '__pycache__' not in p.parts}
(out/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(schema='qawm-contact-random-cohort-source-v1',files=files),indent=2))
launcher=(R/'operations/run_contact_collection_v3.sh').read_text().replace('contact-equilibrium-random-v3','contact-equilibrium-random-v4')
launcher=launcher.replace('2026111115 2026111116 2026111117 2026111118 2026111119 2026111120 2026111121 2026111122','2026111130 2026111131 2026111132')
# Wait time is not episode physics time; retain a bounded six-hour queue/job.
launcher=launcher.replace('--kill-after=30 1800','--kill-after=30 23400')
(R/'operations/run_contact_collection_v4.sh').write_text(launcher)
print(out)
