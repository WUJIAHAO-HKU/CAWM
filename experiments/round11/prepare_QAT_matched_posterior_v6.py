"""Freeze prospective QAT observer parity without changing float training."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
T='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference'
D=T+'/QAT/source-v6-matched-posterior-rows'
helpers=['temporal_rgb_keypoint_candidate.py','batched_temporal_rgb_keypoint_candidate.py',
 'pixel_likelihood_goal_plane_candidate.py','contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py']
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 code='''from pathlib import Path
import shutil
T=Path(%r);D=Path(%r)
assert not (T/'QAT/seed0/fit/status.json').exists() and not (T/'QAT/seed0/calibration/status.json').exists()
assert not D.exists();shutil.copytree(T/'QAT/source-v3-visual-geometry-score',D)
print('prepared')
'''%(T,D)
 execute(c,'python3 -c '+shlex.quote(code))
 for name in helpers:s.put(str(HERE/name),D+'/'+name)
 code=r'''from pathlib import Path
import hashlib,json
T=Path(%r);D=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=D/'train_task_qat.py';text=p.read_text()
old='  from support_consistent_rgb_geometry_v1 import install as support_RGB\n  from visual_task_potential_v1 import install as task_potential\n  support_RGB(teacher);task_potential(teacher)'
assert text.count(old)==1;text=text.replace(old,'  from matched_contact_observer_install import install as matched_observer\n  matched_observer(teacher)',1)
old='   support_RGB(model);task_potential(model)';assert text.count(old)==1;text=text.replace(old,'   matched_observer(model)',1)
anchor="\n  atomic_json(out/'protocol.json',protocol)";assert text.count(anchor)==2
amendment=dict(schema='qawm-matched-contact-RGB-QAT-v6',posterior_neural_and_H1_physics_microbatch=1,
 observer_order=['independent_per_row_causal_dual_RGB_tracking','pixel_likelihood_goal_plane','known_support_RGB_consistency','known_tool_CAD_measurement_rejection','existing_actual_action_full_world_prior'],
 same_operator_for_frozen_float_teacher_and_both_precision_students=True,
 original_visibility_and_stereo_and3px_and_confidence_lifetime_retained=True,
 training_or_simulator_truth_added=False,neural_modules_removed=False,
 selected_prior_rows_use_full_world_model_without_planner_only_camera_decorators=True,
 target_optimizer_updates_per_recipe=300,profiles=['FP16','W8A8'],effective_batch=4,
 source_files={name:sha(D/name) for name in %r})
text=text.replace(anchor,"\n  protocol['matched_contact_RGB_observer_amendment']="+repr(amendment)+anchor,1)
compile(text,str(p),'exec');p.write_text(text)
owner=(T/'qat_owner_v7_visual_geometry_score.py').read_text()
owner=owner.replace('QAT/source-v3-visual-geometry-score/','QAT/source-v6-matched-posterior-rows/')
compile(owner,'qat_owner_v10_matched_posterior_rows.py','exec');owner_path=T/'qat_owner_v10_matched_posterior_rows.py';assert not owner_path.exists();owner_path.write_text(owner)
manifest=dict(schema='qawm-prospective-paired-QAT-matched-contact-RGB-v6',
 files={p.name:sha(p) for p in D.iterdir() if p.is_file() and p.name!='source-manifest.json'},
 owner_source=dict(path=str(owner_path),sha256=sha(owner_path)),amendment=amendment,
 actual_completed_M0_required=True,batch_operator_and_actual_native_admission_required=True,
 formal_QAT_optimizer_updates=0,GPU_jobs_started=0,active_owner_replaced=False)
(D/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+chr(10))
print(json.dumps(dict(root=str(D),manifest_sha256=sha(D/'source-manifest.json'),owner=manifest['owner_source'],formal_QAT_updates=0)))
'''%(T,D,helpers)
 result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
 (HERE/'QAT_MATCHED_CONTACT_V6_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
finally:s.close();c.close()
