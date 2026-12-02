from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,hashlib,math,time
P=Path('/opt/data/private/qawm_assembly');R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';G=R/'grasp-root-cause-v1'
base=R/'fixed10-matched-evaluation-v3-measurement-tolerance/jobs/M0-grasp-repaired-v22r2-U10/seed2026112101/native/2026112101'
v=json.loads((G/'GRASP_NATIVE_MILESTONE_V29.json').read_text());rows=[]
for control in range(22,36):
 p=base/('private-control-'+str(control).zfill(3)+'.json');data=json.loads(p.read_text())
 rows.append(dict(control=control,sim_time_s=data['sim_time_s'],support_gap_m=data['support_gap_m'],object_position_m=data['object_position_m'],
  finger_contact_counts=data['finger_contact_counts'],finger_adhesion_forces_n=data['finger_adhesion_forces_n'],
  source=dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
assert all(all(n>0 for n in row['finger_contact_counts']) for row in rows)
start=json.loads((base/'private-control-001.json').read_text())['object_position_m'];end=rows[-1]['object_position_m']
v.update(schema='qawm-native-grasp-hold-transport-milestone-v32',actual_evidence=rows,max_verified_support_gap_m=max(r['support_gap_m'] for r in rows),
 consecutive_bilateral_contact_controls=len(rows),elapsed_sim_time_s=rows[-1]['sim_time_s']-rows[0]['sim_time_s'],
 horizontal_transport_from_first_control_m=math.hypot(end[0]-start[0],end[1]-start[1]),epoch=time.time())
for p in [G/'GRASP_NATIVE_TRANSPORT_V32.json',P/'Mini/doc/native_grasp_transport_v32_20261102.json']:p.write_text(json.dumps(v,indent=2))
with (P/'Mini/doc/past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02: Sustained native grasp and transport, full placement still executing\n\nThe same frozen complete M0development episode records bilateral finger contact at every control22through35, spanning1.3simulated seconds. The cube has been lifted over40umand transported over110umhorizontally from its initial position. No teacher action or simulator truth enters the policy. The episode remains active; these observations do not certify release, final placement or task success rate. Evidence hashes and the exact checkpoint remain in native_grasp_transport_v32_20261102.json.\n')
print(json.dumps(v))'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20));path=H/'GRASP_NATIVE_TRANSPORT_V32.json';path.write_text(json.dumps(v,indent=2),encoding='utf-8')
 print(json.dumps(dict(record=str(path),max_lift_um=v['max_verified_support_gap_m']*1e6,transport_um=v['horizontal_transport_from_first_control_m']*1e6,
  bilateral_contact_controls=v['consecutive_bilateral_contact_controls'],elapsed_sim_time_s=v['elapsed_sim_time_s'],formal_SR=None)))
finally:c.close()
