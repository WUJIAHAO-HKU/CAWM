"""Bind the full contact-rich teacher to the matched2um native development scene."""
from pathlib import Path
import hashlib
import json
import shutil

R=Path(__file__).resolve().parent.parent
incoming=R/'matched-M0-transfer-v5'
out=R/'matched-M0-native-v5'
template=Path(__file__).with_name('completed_native_binding_template_v3.py').read_text()
template=template.replace("incoming=R/'matched-M0-transfer-v3'","incoming=R/'matched-M0-transfer-v5'")
template=template.replace("out=R/'matched-M0-native-v3'","out=R/'matched-M0-native-v5'")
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
plan['training_scope']='Full fresh contact-rich teacher:5000 grounding,100 H1,100 H5,100 H10; native trial is development, not independent final SR'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='frozen_full_contact_rich_M0_native_ready',
    plan_sha256=sha(out/'plan.json'),native_condition_sha256=export['native_condition_sha256'],
    full_architecture=True,training_horizons=[1,5,10],native_budget=plan['budget'],formal_SR=None))
