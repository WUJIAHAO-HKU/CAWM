"""Actual completed teacher with measured current-RGB temporal coordinates.

All completed-checkpoint, physical execution, native control and development
scope guards are inherited. This adds an observation-estimator amendment and
does not certify task success or independent evaluation.
"""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
text=(HERE/'bind_completed_native_v9.py').read_text()
text=text.replace('matched-M0-transfer-v9','matched-M0-transfer-v10')
text=text.replace('matched-M0-native-v9','matched-M0-native-v10')
exec(compile(text,'<actual-completed-teacher-pixel-and-exact-executor-base>','exec'))

admission=json.loads((HERE/'TEMPORAL_RGB_OBSERVER_ADMISSION.json').read_text())
candidate=HERE/'temporal_rgb_keypoint_candidate.py'
assert sha(candidate)==admission['source_sha256']
for key in ['measurement_tests','retained_development_replay','native_prefix_integration']:
    evidence=admission[key]
    assert sha(evidence['path'])==evidence['sha256'],key
tests=json.loads(Path(admission['measurement_tests']['path']).read_text())
assert tests['phase']=='passed_measured_translation_and_missing_evidence_checks'
prefix=json.loads(Path(admission['native_prefix_integration']['path']).read_text())
assert prefix['actual_executed_controls']>=2 and prefix['first_full_MPPI_agreement']['phase']=='accepted'
assert prefix['full_architecture_parameters']==1098888
assert prefix['formal_Task2_success_claimed'] is False

package=out/'package'
shutil.copy2(candidate,package/candidate.name)
policy=package/'diagnostic_policy.py';text=policy.read_text()
anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
assert text.count(anchor)==1
text=text.replace(anchor,
    '        from temporal_rgb_keypoint_candidate import install as temporal_RGB\n'
    '        self._temporal_RGB_tracker=temporal_RGB(self.model)\n'+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)"
assert text.count(anchor)==1
text=text.replace(anchor,
    "        record['temporal_RGB_measurement']=__import__('copy').deepcopy(self._temporal_RGB_tracker.records[-1:])\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files'][candidate.name]=sha(package/candidate.name)
manifest['files'][policy.name]=sha(policy)
save(package/'source-manifest.json',manifest)
plan=json.loads((out/'plan.json').read_text())
plan['temporal_RGB_observer']=dict(binding(package/candidate.name),qualification=admission,
    actual_current_RGB_measurement=True,NN_architecture_or_precision_unchanged=True,
    all_original_stereo_and_visibility_gates_retained=True,
    training_versus_inference_observer_amendment='Geometry training uses neural image measurements; deployment also uses validated per-camera current-RGB tracking. Match the deployment estimator across comparisons.')
for name in ['package','development_source']:
    plan[name]=dict(path=str(package),sha256=sha(package/'source-manifest.json'))
plan['diagnostic_execution_receipt']=binding(policy)
plan['execution_scope']='Actual completed teacher native DEVELOPMENT; exact fine physics and measured current dual-RGB observation tracking; no formal SR authorization'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='completed_teacher_current_RGB_exact_executor_ready',
    plan_sha256=sha(out/'plan.json'),full_architecture=True,
    actual_training_required=dict(grounding=5000,H1=100,H5=100,H10=100),
    original_visual_gates_retained=True,native_budget=plan['budget'],
    first_input_reference_check_required=True,formal_SR=None))
print(out/'plan.json')
