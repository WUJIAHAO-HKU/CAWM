"""Advance only an audited successful short clip using the identical frozen recipe."""
from pathlib import Path
import json,time,sys,hashlib,subprocess,traceback
D=Path(__file__).resolve().parent;short,full=sys.argv[1:3];C=D/short
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
try:
 while not (C/'SHORT_VIDEO.json').exists():
  for fn in ['exception.txt','SHORT_FINALIZE_ERROR.txt']:
   if (C/fn).exists():raise RuntimeError((C/fn).read_text())
  time.sleep(5)
 r=json.loads((C/'RESULT.json').read_text());assert r['passed'],r
 subprocess.run([sys.executable,str(D/'opening_audit.py'),str(C)],check=True)
 assert json.loads((C/'OPENING_AUDIT.json').read_text())['approximately_symmetric']
 for current,frozen in [('capture_continuous.py','script_snapshot.py'),('demo_bridge.py','demo_bridge_snapshot.py')]:
  assert sha(D/current)==sha(C/frozen),f'Recipe changed after the short recording: {current}'
 (D/(full+'-recipe-freeze.json')).write_text(json.dumps(dict(short=short,full=full,
  capture_sha256=sha(D/'capture_continuous.py'),bridge_sha256=sha(D/'demo_bridge.py'),
  parameters=json.loads((C/'ADHESION_PARAMETERS.json').read_text())),indent=2))
 log=open('/root/blockdata/qawm-video-v218-'+full+'.log','w')
 worker=subprocess.Popen(['bash',str(D/'launch.sh'),full,'120'],stdout=log,stderr=subprocess.STDOUT)
 final_log=open('/root/blockdata/qawm-video-v218-'+full+'-finalize.log','w')
 final=subprocess.Popen([sys.executable,str(D/'finalize_full.py'),full],stdout=final_log,stderr=subprocess.STDOUT)
 print(json.dumps(dict(full_capture_pid=worker.pid,finalize_pid=final.pid)),flush=True)
 assert worker.wait()==0,'Full capture process failed'
 assert final.wait()==0,'Full finalization failed'
except BaseException:
 (D/(full+'-pipeline-error.txt')).write_text(traceback.format_exc());raise
