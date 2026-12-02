"""Finalize only a successful scripted capture; preserve failures as failures."""
from pathlib import Path
import json,time,subprocess,sys
D=Path(__file__).resolve().parent
C=D/sys.argv[1];O=Path('/root/blockdata/qawm-video-v217')/(sys.argv[1]+'-videos')
while not (C/'RESULT.json').exists():
    if (C/'exception.txt').exists():raise RuntimeError((C/'exception.txt').read_text())
    time.sleep(5)
r=json.loads((C/'RESULT.json').read_text())
if not json.loads((C/'DISCLOSURE.json').read_text()).get('full_task',True):raise RuntimeError('Release diagnostic is not a full task recording')
if not r['passed']:raise RuntimeError('Mechanical task failed: '+json.dumps(r))
subprocess.run([sys.executable,str(D/'audit_motion.py'),str(C)],check=True)
audit=json.loads((C/'MOTION_AUDIT.json').read_text())
if audit['max_tick_displacement_um']>5:
    raise RuntimeError('Inspect physical discontinuity before rendering: '+str(audit['max_tick_displacement_um']))
if audit['minimum_support_gap_um']<-.2:
    raise RuntimeError('Inspect support penetration before rendering: '+str(audit['minimum_support_gap_um']))
if audit['max_fingertip_tick_displacement_um']>5:
    raise RuntimeError('Inspect fingertip discontinuity before rendering')
if audit.get('max_finger_fixture_contact_force_nN',0)>1:
    raise RuntimeError('Inspect unintended needle/fixture contact before rendering')
if audit['RGB_sampling']['max_adjacent_frame_displacement_um']>5:
    raise RuntimeError('Inspect motion undersampling before rendering')
subprocess.run([sys.executable,str(D/'render_substeps.py'),str(C),str(O)],check=True)
link=D/(sys.argv[1]+'-videos')
if not link.exists():link.symlink_to(O,target_is_directory=True)
print('READY',O,flush=True)
