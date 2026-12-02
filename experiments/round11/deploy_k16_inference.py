"""Prepare complete-model K16 planning on the dedicated original RTX4090."""
from pathlib import Path
import hashlib
import json
import shutil

P = Path('/opt/data/private/qawm_assembly')
C = P / 'Mini/new_data/contact_physics_v1/campaign-20261029-v2'
R = C / 'round11'
T = R / 'inference-transfer'
O = R / 'runtime'
O.mkdir(exist_ok=True)
destinations = {'round8_full-joint-neural-release-v10-world-prior':'round8/full-joint-neural-release-v10-world-prior',
                'round5_integrated-release-v6':'round5/integrated-release-v6',
                'source-v4-kernel5':'source-v4-kernel5',
                'round7_independent-evaluation-v2-context':'round7/independent-evaluation-v2-context',
                'round8_diagnostic-native-package-v3':'round11/complete-k16-package'}
for a,b in destinations.items():
    path=O/b
    path.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(T/a,path)
native=O/'round7/b2-camera-data-v1'
native.mkdir(parents=True)
shutil.copytree(T/'round7_b2-camera-data-v1_source',native/'source')
for p in T.glob('native-*'):
    shutil.copy2(p,native/p.name[len('native-'):])
checkpoint=O/'round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10/checkpoint.pt'
checkpoint.parent.mkdir(parents=True)
shutil.copy2(T/'round9_contact-adaptation-full-model-v2_M0-seed0-fixedH10_checkpoint.pt',checkpoint)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))
package=O/'round11/complete-k16-package'
policy=package/'diagnostic_policy.py'
s=policy.read_text().replace('horizon=10,candidates=128,iterations=2','horizon=10,candidates=16,iterations=1')
start=s.index('def diagnostic_execution_receipt(plan):')
end=s.index('\nclass DiagnosticPolicy:',start)
s=s[:start]+'''def diagnostic_execution_receipt(plan):
    if plan.get('split')!='development' or plan.get('episode_seeds')!=DEVELOPMENT_SEEDS:
        raise RuntimeError('Only registered development resets')
    if plan.get('budget')!=FIXED_BUDGET:
        raise RuntimeError('Explicit user-authorized K16 budget binding required')
    # These measured checkpoint counts are checked against the restored model
    # below. No formal qualification or task-success claim is promoted here.
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=1098888,actual_model_counters={'world_optimizer_steps':40},
        global_qualification_flags={'scene_qualified':False,'target_marker_qualified':False,'orientation_qualified':False},
        known_development_accuracy=None,formal_qualification=False,formal_SR=None)
''' +s[end:]
needle='        self.model.training_abort_on_invalid_chain=False'
s=s.replace(needle,"        from exact_contact_fixedpoint import install\n        self._optimization_counters=install(self.model)\n"+needle)
s=s.replace("        record['authorization_scope']=record.pop('qualification_scope')",
            "        record['physics_optimization']=dict(self._optimization_counters)\n        record['authorization_scope']=record.pop('qualification_scope')")
policy.write_text(s)
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files']['diagnostic_policy.py']=sha(policy)
(package/'source-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
plan=json.loads((T/'round9_task2-nonrealtime-execution-v3_bindings-m0-contact-adaptation_task2-native-plan.json').read_text())
model=O/'round8/full-joint-neural-release-v10-world-prior';runtime=O/'round5/integrated-release-v6';framework=O/'source-v4-kernel5'
for key,path in [('model_source',model),('runtime',runtime),('framework',framework),('development_source',package),('package',package),('native_scene',native)]:
    plan[key]=dict(path=str(path),sha256=sha(path/'source-manifest.json'))
for key,path in [('checkpoint',checkpoint),('sensor_contract',native/'sensor-contract.json'),
                 ('planner',package/'formal_mppi.py'),('endpoint_evaluator',package/'isolated_endpoint_v2.py'),
                 ('native_bridge',package/'native_bridge.py'),('phase_geometry_reference',O/'round7/independent-evaluation-v2-context/phase_geometry_qa_reference.py'),
                 ('native_physics_reference',runtime/'full-condition.json'),('declared_robot_CAD',runtime/'declared-robot-colliders.json'),
                 ('reset_catalogue',T/'round8_b2-blind-validation-v2_reset-catalogue.json'),('reset_contract',T/'round8_b2-blind-validation-v2_reset-contract.json'),
                 ('diagnostic_protocol',T/'round9_task2-nonrealtime-execution-v3_protocol.json'),
                 ('ablation_helper',T/'formal-main-campaign-v1_ablation_variants.py'),
                 ('training_protocol',T/'round9_task2-nonrealtime-execution-v3_bindings-m0-contact-adaptation_TASK2_TRAINING_PROTOCOL.json')]:
    plan[key]=bind(path)
plan['budget'].update(candidates=16,iterations=1)
plan['native_project_root']=str(P)
plan['native_queue_lock']='/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock'
plan['inference_backend']='cudagraph'
plan['diagnostic_execution_receipt']=bind(policy)
plan['user_budget_amendment']=dict(candidates=16,iterations=1,horizon=10,architecture_unchanged=True,
    source='User request 2026-11-01: candidate range16-32; complete architecture retained')
(R/'task2-k16-plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(R/'task2-k16-plan.json')
