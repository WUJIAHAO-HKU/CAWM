"""Bind the frozen verified H1=79 full model for native DEVELOPMENT only.

The completed-teacher exporter remains unchanged. This separate package uses
the actual intermediate counters, the same complete neural/physics architecture
and the same development reset/endpoint protocol. It makes no formal SR claim.
"""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
base=(HERE/'bind_completed_native.py').read_text()

def replace_once(text,old,new):
    if text.count(old)!=1:raise RuntimeError('Unexpected binding template: '+old)
    return text.replace(old,new)

base=replace_once(base,'expected=dict(grounding=1000,H1=100,H5=100,H10=100)',
                  'expected=dict(grounding=5000,H1=79,H5=0,H10=0)')
base=base.replace("!=300", "!=79").replace("world_optimizer_steps=300", "world_optimizer_steps=79")
base=base.replace("'world_optimizer_steps':300", "'world_optimizer_steps':79")
base=replace_once(base,"scope='completed_training_budget_native_development',training_complete=True",
                  "scope='intermediate_full_architecture_native_development',training_complete=False")
base=replace_once(base,"r.get('training_complete') is not True",
                  "r.get('scope')!='intermediate_full_architecture_native_development'")
base=base.replace('Completed full teacher required','Registered full-architecture intermediate checkpoint required')
base=base.replace('Full training budget incomplete','Frozen intermediate training counters differ')
base=base.replace('completed_training_budget=True','completed_training_budget=False')
base=base.replace('completed_training_export','intermediate_training_export')
compile(base,'<registered-intermediate-full-model-binding>','exec')
INTERMEDIATE_BASE_TEMPLATE=base

outer=(HERE/'bind_completed_native_v6.py').read_text()
outer=replace_once(outer,"template=Path(__file__).with_name('completed_native_binding_template_v3.py').read_text()",
                    'template=INTERMEDIATE_BASE_TEMPLATE')
outer=outer.replace('matched-M0-transfer-v6','intermediate-M0-transfer-v17')
outer=outer.replace('matched-M0-native-v6','intermediate-M0-native-v17')
outer=outer.replace("fusion='whole'", "fusion='small_QPs'")
outer=outer.replace("training_horizons=[1,5,10]", "training_horizons=[1]")
outer=outer.replace('Full fresh contact-rich teacher:5000 grounding,100 H1,100 H5,100 H10; native trial is development, not independent final SR',
                    'Frozen intermediate full architecture:5000 grounding,79 H1,0 H5,0 H10; full learned native DEVELOPMENT only')
outer=outer.replace('completed_teacher_checked_executor_native_ready','intermediate_full_architecture_checked_executor_ready')
compile(outer,'<intermediate-full-model-native-adapter>','exec')
exec(compile(outer,'<intermediate-full-model-native-adapter>','exec'))

plan=json.loads((out/'plan.json').read_text())
receipt=json.loads((out/'training-receipt.json').read_text())
if receipt['training_complete'] is not False or receipt['world_optimizer_steps']!=79:
    raise RuntimeError('Intermediate checkpoint was misclassified as completed training')
if receipt['phase_updates']!=dict(grounding=5000,H1=79,H5=0,H10=0):
    raise RuntimeError('Actual training lineage changed')
plan.update(intermediate_checkpoint=True,formal_qualification=False,formal_SR_authorized=False,
    full_training_curriculum_completed=False,
    execution_scope='Frozen H1=79 full-model development; native 300-control grasp/move/place/release/retreat endpoint unchanged',
    contact_kernel_fusion='small_QPs')
policy_source=(out/'package/diagnostic_policy.py').read_text()
compile(policy_source,str(out/'package/diagnostic_policy.py'),'exec')
if 'completed_training_budget=True' in policy_source:
    raise RuntimeError('Intermediate policy claims a completed training budget')
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='intermediate_full_architecture_checked_executor_ready',
    plan_sha256=sha(out/'plan.json'),full_architecture=True,
    actual_training_phase_updates=receipt['phase_updates'],native_budget=plan['budget'],
    first_input_reference_check_required=True,formal_SR=None))
print(out/'plan.json')
