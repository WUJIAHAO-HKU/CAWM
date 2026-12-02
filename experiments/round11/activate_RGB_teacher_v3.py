"""Version the collection policy without restarting resident SDK worlds."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-task-RGB-servo-cohort-v2'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(HERE/'rgb_full_task_collection_teacher_v3.py'),D+'/releases/rgb_teacher_v3.py')
 code=r'''from pathlib import Path
import hashlib,json,time
D=Path(%r);p=D/'releases/rgb_teacher_v3.py';compile(p.read_text(),str(p),'exec')
old=json.loads((D/'ACTIVE_TEACHER.json').read_text());(D/'ACTIVE_TEACHER.v2.archive.json').write_text(json.dumps(old,indent=2))
value=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
 controller_settings_overrides=dict(contact_speed_m_s=80e-6,approach_speed_m_s=180e-6,close_aperture_m=48e-6),
 role='Nonprivileged RGB-servo train-data teacher only; not QAWM result',
 reason='52.5um commanded gap clears50um cube.48um target requests real dynamic gripping. Robot-observed joint tracking and velocity confirm closure; only fresh RGB can confirm lift.',
 physical_forces_CAD_robot_state_or_gravity_changed=False,old_robot_simulator_actual_aperture_range_m=[0.,.95e-3],
 former_diagnostic_aperture_limit='50.508729um was a collection command envelope, explicitly not a hardware limit; new collection uses native actuator range',
 private_contact_or_pose_to_teacher=False,epoch=time.time())
tmp=D/'ACTIVE_TEACHER.pending';tmp.write_text(json.dumps(value,indent=2));tmp.replace(D/'ACTIVE_TEACHER.json')
(D/'COLLECTION_GRIP_RESPONSE_AMENDMENT.json').write_text(json.dumps(value,indent=2));print(json.dumps(value))
'''%D
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(HERE/'RGB_COLLECTION_TEACHER_V3_ACTIVE.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
