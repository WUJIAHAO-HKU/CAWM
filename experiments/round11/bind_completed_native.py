"""Bind a frozen, actually completed M0 to a new full native development trial."""
from pathlib import Path
import hashlib
import json
import shutil

import torch

R=Path(__file__).resolve().parent.parent
incoming=R/'matched-M0-transfer-v3'
out=R/'matched-M0-native-v3'
out.mkdir(exist_ok=False)


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def save(path,doc):Path(path).write_text(json.dumps(doc,indent=2)+'\n')
def binding(path):return dict(path=str(path),sha256=sha(path))


export=json.loads((incoming/'EXPORT.json').read_text())
checkpoint=incoming/'checkpoint.pt'
if sha(checkpoint)!=export['checkpoint_sha256']:
    raise ValueError('Transferred checkpoint differs from completed training')
payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
expected=dict(grounding=1000,H1=100,H5=100,H10=100)
actual=payload.get('resume',{}).get('phase_updates',{})
if any(actual.get(k)!=v for k,v in expected.items()):raise ValueError('Full training budget incomplete')
if int(payload['state_dict']['world_optimizer_steps'])!=300:raise ValueError('Actual world-update counter differs')
if payload['training_protocol'].get('variant_id','M0')!='M0':raise ValueError('Full M0 required')
source=incoming/'source'
manifest=json.loads((source/'source-manifest.json').read_text())
for name,digest in manifest['files'].items():
    if sha(source/name)!=digest:raise ValueError('Transferred neural source differs')
if sha(source/'source-manifest.json')!=export['source_manifest_sha256']:
    raise ValueError('Source manifest differs from frozen training binding')
receipt=dict(scope='completed_training_budget_native_development',training_complete=True,
             phase_updates=actual,world_optimizer_steps=300,logical_parameters=1098888,
             global_qualification_flags={name:bool(payload['state_dict'][name]) for name in
                 ('scene_qualified','target_marker_qualified','orientation_qualified')},
             checkpoint_sha256=sha(checkpoint),formal_task_success_claimed=False)
save(out/'training-receipt.json',receipt)
plan=json.loads((R/'task2-k16-plan.json').read_text())
package=out/'package';shutil.copytree(Path(plan['development_source']['path']),package)
policy=package/'diagnostic_policy.py';s=policy.read_text()
start=s.index('def diagnostic_execution_receipt(plan):')
end=s.index('\nclass DiagnosticPolicy:',start)
s=s[:start]+'''def diagnostic_execution_receipt(plan):
    if plan.get('split')!='development' or plan.get('episode_seeds')!=DEVELOPMENT_SEEDS:
        raise RuntimeError('Only frozen development resets')
    if plan.get('budget')!=FIXED_BUDGET:raise RuntimeError('Budget binding differs')
    r=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    if r.get('training_complete') is not True or r.get('world_optimizer_steps')!=300:
        raise RuntimeError('Completed full teacher required')
    if r['checkpoint_sha256']!=plan['checkpoint']['sha256']:raise RuntimeError('Receipt/checkpoint mismatch')
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=r['logical_parameters'],actual_model_counters={'world_optimizer_steps':300},
        global_qualification_flags=r['global_qualification_flags'],known_development_accuracy=None,
        completed_training_budget=True,formal_qualification=False,formal_SR=None)
''' + s[end:]
# A passed full fused planner is needed before selecting the new execution
# backend. Otherwise retain the previously measured complete exact backend.
fused=R/'k16-fused-gpu-planning-v3/status.json'
candidate=R/'k16-fused-gpu-planning-v4/status.json'
if candidate.exists() and json.loads(candidate.read_text()).get('phase')=='complete':
    fused=candidate
use_fused=fused.exists() and json.loads(fused.read_text()).get('phase')=='complete'
if use_fused:
    s=s.replace('from exact_contact_fixedpoint import install','from fused_inference_qps import install')
    measured=json.loads(fused.read_text())
    fusion=measured.get('physics_backend',{}).get('fusion','small_QPs')
    if fusion not in ('whole','small_QPs'):raise ValueError('Unknown measured fusion backend')
    s=s.replace('self._optimization_counters=install(self.model)',
                "self._optimization_counters=install(self.model,fusion="+repr(fusion)+")")
# Score calibration is a declared developer-planning configuration, shared
# with subsequent architectural comparisons if adopted after development.
needle='        from Mini.contact_physics_v1.native_model.contracts import PublicObservation'
s=s.replace(needle,"        from return_scale_mppi import install as install_return_scaling\n        self._return_scale_records=install_return_scaling(self.planner)\n"+needle)
s=s.replace("        record['physics_optimization']=dict(self._optimization_counters)",
            "        record['predicted_return_scaling']=self._return_scale_records[-1:]\n        record['physics_optimization']=dict(self._optimization_counters)")
s=s.replace('formal_complete_claimed=False','completed_training_budget=True,formal_complete_claimed=False')
policy.write_text(s)
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files']['diagnostic_policy.py']=sha(policy)
for helper in ('exact_contact_fixedpoint.py','fused_inference_qps.py','exact_repair_exit.py','return_scale_mppi.py'):
    shutil.copy2(R/'operations'/helper,package/helper)
    manifest['files'][helper]=sha(package/helper)
save(package/'source-manifest.json',manifest)
plan.update(model_source=dict(path=str(source),sha256=sha(source/'source-manifest.json')),
            checkpoint=binding(checkpoint),development_source=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
            package=dict(path=str(package),sha256=sha(package/'source-manifest.json')),
            diagnostic_execution_receipt=binding(policy),frozen_training_receipt=binding(out/'training-receipt.json'))
plan['completed_training_export']=export
plan['physics_execution_adapter']=binding(package/('fused_inference_qps.py' if use_fused else 'exact_contact_fixedpoint.py'))
plan['score_scaling_adapter']=binding(package/'return_scale_mppi.py')
plan['development_score_scaling']='Standard deviation of current feasible predicted returns; nominal temperature is a dimensionless multiplier; flat returns retain nominal setting'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='frozen_full_M0_native_ready',plan_sha256=sha(out/'plan.json'),
                          physics_execution_backend='fused_QPs' if use_fused else 'exact_fixedpoint',
                          formal_SR=None))
print(out/'plan.json')
