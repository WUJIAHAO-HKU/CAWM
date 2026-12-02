import json,sys
from pathlib import Path
p=Path('/root/blockdata/qawm-video-v218')/sys.argv[1]
for name in ['PROGRESS.json','RESULT.json','exception.txt']:
 if (p/name).exists():print(name,(p/name).read_text())
f=p/'physics_ticks.jsonl'
if f.exists() and f.stat().st_size:
 with f.open('rb') as stream:
  stream.seek(max(0,f.stat().st_size-30000));lines=stream.read().splitlines()
 for line in reversed(lines):
  try:r=json.loads(line);break
  except (ValueError,UnicodeDecodeError):pass
 else:r={}
 if r:
  print('LAST',json.dumps({k:r.get(k) for k in ['tick','time_s','stage','bond_strain','bonds']}))
  print('TIP_Z_UM',[round(t[2]*1e6,3) for t in r['tips']])
  print('FINGER_FIXTURE_FORCE_N',r.get('finger_fixture_forces_N'))
