"""Advance a successful release diagnostic to a fresh full-task capture."""
from pathlib import Path
import json,sys,time,subprocess,shutil
D=Path(__file__).resolve().parent
C=Path('/root/blockdata/qawm-video-v217')
diagnostic,full=sys.argv[1:3]
while not (C/diagnostic/'RESULT.json').exists():
    if (C/diagnostic/'exception.txt').exists():
        raise RuntimeError((C/diagnostic/'exception.txt').read_text())
    time.sleep(5)
r=json.loads((C/diagnostic/'RESULT.json').read_text())
if not r['passed']:raise RuntimeError('Release diagnostic failed: '+json.dumps(r))
time.sleep(10)
subprocess.run([sys.executable,str(D/'audit_motion.py'),str(C/diagnostic)],check=True)
audit=json.loads((C/diagnostic/'MOTION_AUDIT.json').read_text())
if audit['minimum_support_gap_um']<-.2 or audit['max_tick_displacement_um']>5 or audit['max_fingertip_tick_displacement_um']>5:
    raise RuntimeError('Release diagnostic failed whole-trajectory continuity/contact audit')
if audit.get('max_finger_fixture_contact_force_nN',0)>1:
    raise RuntimeError('Needle clearance failed: tool contacted the fixture')
with Path(str(C)+'-'+full+'.log').open('w') as log:
    p=subprocess.Popen(['bash',str(D/'launch.sh'),full,'120'],stdout=log,stderr=subprocess.STDOUT)
    while not (C/full).exists():
        if p.poll() is not None:raise RuntimeError('Full capture did not start')
        time.sleep(1)
    for src,dst in [('capture_continuous.py','script_snapshot.py'),('demo_bridge.py','demo_bridge_snapshot.py')]:
        shutil.copyfile(D/src,C/full/dst)
    shutil.copyfile(D/'release_fixture.py',C/full/'release_fixture_snapshot.py')
    with Path(str(C)+'-finalize-'+full.replace('dense-','')+'.log').open('w') as flog:
        f=subprocess.Popen([sys.executable,str(D/'finalize.py'),full],stdout=flog,stderr=subprocess.STDOUT)
        code=p.wait()
        if code:raise RuntimeError('Full capture exited '+str(code))
        if f.wait():raise RuntimeError('Full capture failed motion audit/export')
print('FULL_TASK_READY',full,flush=True)
