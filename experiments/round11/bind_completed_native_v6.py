"""Bind the full contact-rich teacher to the matched2um native development scene."""
from pathlib import Path
import hashlib
import json
import shutil

R=Path(__file__).resolve().parent.parent
incoming=R/'matched-M0-transfer-v6'
out=R/'matched-M0-native-v6'
template=Path(__file__).with_name('completed_native_binding_template_v3.py').read_text()
template=template.replace("incoming=R/'matched-M0-transfer-v3'","incoming=R/'matched-M0-transfer-v6'")
template=template.replace("out=R/'matched-M0-native-v3'","out=R/'matched-M0-native-v6'")
template=template.replace('expected=dict(grounding=1000,H1=100,H5=100,H10=100)','expected=dict(grounding=5000,H1=100,H5=100,H10=100)')
exec(compile(template,'<completed-contact-rich-M0-native-binding>','exec'))


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
def binding(p):return dict(path=str(p),sha256=sha(p))


plan=json.loads((out/'plan.json').read_text())
export=json.loads((incoming/'EXPORT.json').read_text())
runtime=incoming/'runtime'
if sha(runtime/'source-manifest.json')!=export['runtime_manifest_sha256']:
    raise RuntimeError('Transferred runtime differs from completed teacher binding')
import torch
payload=torch.load(incoming/'checkpoint.pt',map_location='cpu',weights_only=True)
if payload['training_protocol']['runtime_manifest_sha256']!=export['runtime_manifest_sha256']:
    raise RuntimeError('Teacher was trained with another physical predictor')
save(out/'TRAINING_PROTOCOL.json',payload['training_protocol'])

# The declared development budget retains the complete network/physics model;
# the teacher itself completed the frozen H1/H5/H10 training curriculum.
package=out/'package';policy=package/'diagnostic_policy.py'
source=policy.read_text();needle='FIXED_BUDGET=dict(horizon=10,candidates=16'
if needle not in source:raise RuntimeError('Unexpected development budget template')
policy.write_text(source.replace(needle,'FIXED_BUDGET=dict(horizon=5,candidates=16'))
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files']['diagnostic_policy.py']=sha(policy)
save(package/'source-manifest.json',manifest)

cohort=R/'contact-margin2-train-v6'
scene=out/'native-scene';scene.mkdir()
shutil.copytree(cohort/'source',scene/'source')
for name in ['scene-config.json','sensor-contract.json','declared-native-proxy.json']:
    shutil.copy2(cohort/name,scene/name)
files={str(p.relative_to(scene)):sha(p) for p in scene.rglob('*')
       if p.is_file() and '__pycache__' not in p.parts}
save(scene/'source-manifest.json',dict(schema='qawm-matched2um-native-scene-v5',files=files,
    physical_condition_sha256=export['native_condition_sha256'],training_reset_bank_used=False))
reset_source=Path(plan['reset_catalogue']['path'])
shutil.copy2(reset_source,out/'reset-catalogue.json')
reset=json.loads(Path(plan['reset_contract']['path']).read_text())
reset.update(camera_condition_sha256=sha(scene/'sensor-contract.json'),
    physical_parent_full_condition_sha256=export['native_condition_sha256'],
    catalogue_sha256=sha(out/'reset-catalogue.json'),
    scope='Same literal nearby ungrasped development starts; complete pick-move-place-release-retreat required; matched2um contact-generation condition',
    nominal_300um_approach_claimed=False,
    unchanged_evaluation='300 controls; last10 stable; unchanged endpoint and full-rate QA; explicit FP32 H5/K16/I1 development budget',
    source_contract_sha256=sha(Path(plan['reset_contract']['path'])))
save(out/'reset-contract.json',reset)
plan.update(runtime=dict(path=str(runtime),sha256=sha(runtime/'source-manifest.json')),
    native_scene=dict(path=str(scene),sha256=sha(scene/'source-manifest.json')),
    sensor_contract=binding(scene/'sensor-contract.json'),
    reset_catalogue=binding(out/'reset-catalogue.json'),reset_contract=binding(out/'reset-contract.json'),
    native_physics_reference=binding(runtime/'full-condition.json'),
    full_native_condition_sha256=export['native_condition_sha256'],
    declared_robot_CAD=binding(runtime/'declared-robot-colliders.json'),
    training_protocol=binding(out/'TRAINING_PROTOCOL.json'),
    campaign_manifest=binding(incoming/'campaign/contract-manifest.json'),
    package=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
    development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
    diagnostic_execution_receipt=binding(policy))
plan['budget']['horizon']=5
plan['user_budget_amendment']=dict(horizon=5,candidates=16,iterations=1,
    architecture_unchanged=True,scope='Explicit native development search budget; nominal H10 training recipe retained')
plan['hardware_or_search_budget_reduced']=True
plan['training_scope']='Full fresh contact-rich teacher:5000 grounding,100 H1,100 H5,100 H10; native trial is development, not independent final SR'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='frozen_full_contact_rich_M0_native_ready',
    plan_sha256=sha(out/'plan.json'),native_condition_sha256=export['native_condition_sha256'],
    full_architecture=True,training_horizons=[1,5,10],native_budget=plan['budget'],formal_SR=None))

# Install only the full-plan-checked numerical executor. The original physics
# object is retained for an actual completed-teacher first-input comparison.
import re
package=out/'package';policy=package/'diagnostic_policy.py'
contact_sources=payload.get('contact_recovery_provenance',{}).get('source_files',{})
supported_contact_names=['coupled_friction_completion_candidate.py','normal_projection_history_candidate.py',
    'consistent_residual_certificate_candidate.py','joint_velocity_boundary_candidate.py','joint_contact_velocity_candidate.py']
contact_names=list(contact_sources)
if contact_sources and (not set(contact_names).issubset(supported_contact_names)
    or not set(supported_contact_names[:2]).issubset(contact_names)
    or ('joint_contact_velocity_candidate.py' in contact_names and not set(supported_contact_names).issubset(contact_names))):
    raise RuntimeError('Completed teacher has an unsupported contact execution extension')
for name in contact_names:
    if contact_sources and sha(R/'operations'/name)!=contact_sources[name]:
        raise RuntimeError('Native contact executor differs from the actual completed teacher:'+name)
for name in ['fused_velocity_checked.py','exact_geometry_execution.py','first_plan_executor_agreement.py',*contact_names]:
    shutil.copy2(R/'operations'/name,package/name)
text=policy.read_text()
pattern=r"        from (?:exact_contact_fixedpoint|fused_inference_qps) import install\n        self\._optimization_counters=install\(self\.model(?:,fusion='(?:whole|small_QPs)')?\)"
replacement="""        import copy as executor_copy
        if plan.get('contact_recovery_executor'):
            from coupled_friction_completion_candidate import install as install_contact_recovery
            from normal_projection_history_candidate import install as install_arithmetic_history
            self._contact_recovery_counters=install_contact_recovery(self.model)
            self._history_projection_counters=install_arithmetic_history(self.model)
            if 'consistent_residual_certificate_candidate.py' in plan['contact_recovery_source_bindings']:
                from consistent_residual_certificate_candidate import install as install_cone_certificate
                self._cone_certificate_counters=install_cone_certificate(self.model)
            if 'joint_contact_velocity_candidate.py' in plan['contact_recovery_source_bindings']:
                from joint_contact_velocity_candidate import install as install_joint_response
                install_joint_response(self.model)
        self._reference_physics=executor_copy.deepcopy(self.model.physics)
        from fused_velocity_checked import install
        self._optimization_counters=install(self.model,fusion='whole')
        from exact_geometry_execution import install as install_geometry
        self._optimization_counters['geometry_execution']=install_geometry(self.model,capture=True)
"""
text,count=re.subn(pattern,lambda m:replacement,text)
if count!=1:raise RuntimeError('Native executor template did not match exactly once')
needle="        from Mini.contact_physics_v1.native_model.contracts import PublicObservation"
if text.count(needle)!=1:raise RuntimeError('Native observation/verification anchor differs')
text=text.replace(needle,"        from first_plan_executor_agreement import install as install_first_check\n        install_first_check(self,self._reference_physics,plan['executor_agreement_receipt'])\n"+needle)
text=text.replace("later_missing_velocity_zero_filled=False)","later_missing_velocity_zero_filled=False,executor_agreement_preflight_included=bool(self._executor_agreement_ran))")
policy.write_text(text)
manifest=json.loads((package/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','fused_velocity_checked.py','exact_geometry_execution.py','first_plan_executor_agreement.py',*contact_names]:
    manifest['files'][name]=sha(package/name)
save(package/'source-manifest.json',manifest)
plan=json.loads((out/'plan.json').read_text())
plan.update(inference_backend='cudagraph',executor_agreement_receipt=str(out/'FIRST_EXECUTOR_AGREEMENT.json'),
    contact_recovery_executor=bool(contact_sources),contact_recovery_source_bindings=contact_sources,
    physics_execution_adapter=binding(package/'fused_velocity_checked.py'),
    exact_geometry_adapter=binding(package/'exact_geometry_execution.py'),
    package=binding(package/'source-manifest.json'),
    development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
    diagnostic_execution_receipt=binding(policy))
# Package bindings name the directory, with its manifest as the digest.
plan['package']=dict(path=str(package),sha256=sha(package/'source-manifest.json'))
plan['execution_check']='First native public belief, identical RNG/warm sequence, original and accelerated full MPPI; mismatch aborts before action. Initial latency includes preflight.'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='completed_teacher_checked_executor_native_ready',plan_sha256=sha(out/'plan.json'),
    full_architecture=True,training_horizons=[1,5,10],native_budget=plan['budget'],first_input_reference_check_required=True,formal_SR=None))
