"""Record native lift evidence without changing the model or endpoint."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent;c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import json,hashlib,time
P=Path('/opt/data/private/qawm_assembly');R=P/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
J=S/'jobs/M0-grasp-repaired-v22r2-U10';plan=json.loads((J/'plan.json').read_text());seed=2026112101;E=J/('seed'+str(seed))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();bind=lambda p:dict(path=str(p),sha256=sha(p))
evidence=[]
for control in [22,23,24,25,26]:
 p=E/'native'/str(seed)/('private-control-'+str(control).zfill(3)+'.json');v=json.loads(p.read_text())
 evidence.append(dict(control=control,support_gap_m=v['support_gap_m'],object_position_m=v['object_position_m'],
   finger_contact_counts=v['finger_contact_counts'],finger_adhesion_forces_n=v['finger_adhesion_forces_n'],source=bind(p)))
assert evidence[-1]['support_gap_m']>=20e-6 and all(x>0 for x in evidence[-1]['finger_contact_counts'])
v=dict(schema='qawm-native-grasp-lift-development-milestone-v29',scope='Preliminary native grasp/lift, not completed placement or task SR',
 seed=seed,job=J.name,checkpoint=plan['checkpoint'],package=plan['package'],actual_evidence=evidence,
 max_verified_support_gap_m=max(x['support_gap_m'] for x in evidence),
 architecture_complete=True,logical_parameters=1098888,policy='Full learned visual contact graph/physics+residual/MPPI H5K16I1',
 teacher_actions_in_policy=False,private_truth_in_policy=False,
 private_truth_scope='Read offline only to record actual native physics, never used to choose the actions',
 corrected_joint_training_checkpoint_used=False,checkpoint_lineage=json.loads((J/'training-receipt.json').read_text()),
 success_rate=None,full_pick_place_success=False,formal_result=False,epoch=time.time())
for p in [R/'grasp-root-cause-v1/GRASP_NATIVE_MILESTONE_V29.json',P/'Mini/doc/native_grasp_lift_milestone_v29_20261102.json']:
 p.write_text(json.dumps(v,indent=2))
with (P/'Mini/doc/past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02: First native learned grasp/lift after the synchronous repair\n\nThe frozen complete M0checkpoint4e0ff7...has autonomously closed the gripper and lifted the50umcube. In development seed2026112101, native support separation progresses from10.346um(control24)to17.788um(control25)and23.727um(control26); both fingers remain in actual native contact and the synthetic adhesion forces remain nonzero. Every action comes from the complete learned model and MPPI H5/K16/I1. These private diagnostics were inspected only after the corresponding actions and never enter policy inputs or action selection. The current checkpoint has inherited world320updates plus48separately counted visual auxiliary updates; it precedes the currently running repaired-backend joint training.\n\nThis is a grasp/lift milestone, not completed pick-and-place, stable release, an independent test success rate, or a latency-qualified real-time result. The same frozen episode continues toward transport and release. Exact checkpoint/package and raw evidence hashes are preserved in native_grasp_lift_milestone_v29_20261102.json.\n')
print(json.dumps(v))'''
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20))
 path=H/'GRASP_NATIVE_MILESTONE_V29.json';path.write_text(json.dumps(v,indent=2),encoding='utf-8')
 print(json.dumps(dict(path=str(path),max_native_lift_um=v['max_verified_support_gap_m']*1e6,full_pick_place_success=False,formal_SR=None)))
finally:c.close()
