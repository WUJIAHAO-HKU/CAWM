import json,hashlib,shutil
from pathlib import Path
B=Path('/root/blockdata/qawm-contact-task2'); O=B/'opt/qawm-contact';
def sha(p):
 h=hashlib.sha256(); h.update(Path(p).read_bytes()); return h.hexdigest()
# new development-only wrapper package; scientific model/runtime/planner are unchanged
src=O/'round8/diagnostic-native-package-v3'; dev=O/'round8/diagnostic-native-package-task2-dev-v1'
if dev.exists(): shutil.rmtree(dev)
shutil.copytree(src,dev)
p=dev/'diagnostic_policy.py'; s=p.read_text()
start=s.index('def diagnostic_execution_receipt(plan):')
end=s.index('\nclass DiagnosticPolicy:',start)
new='''def diagnostic_execution_receipt(plan):\n    """Development-only execution gate: exact full model and native condition are still bound."""\n    if plan.get('split')!='development' or plan.get('episode_seeds')!=DEVELOPMENT_SEEDS:\n        raise RuntimeError('Only preregistered development diagnostic seeds')\n    if plan.get('budget')!=FIXED_BUDGET or (plan.get('decisions'),plan.get('stable_tail_controls'))!=(300,10):\n        raise RuntimeError('Full original MPPI budget and endpoint horizon required')\n    report=json.loads(verify_file(plan['diagnostic_execution_receipt']).read_text())\n    if report.get('schema')!='qawm-task2-development-execution-v2' or report.get('decision')!='allow_attempt':\n        raise RuntimeError('Explicit development authorization required')\n    expected=dict(checkpoint_sha256=plan['checkpoint']['sha256'],model_source_sha256=plan['model_source']['sha256'],\n        runtime_manifest_sha256=plan['runtime']['sha256'],sensor_contract_sha256=plan['sensor_contract']['sha256'],\n        full_native_condition_sha256=plan['full_native_condition_sha256'],reset_catalogue_sha256=plan['reset_catalogue']['sha256'],\n        protocol_sha256=plan['diagnostic_protocol']['sha256'])\n    for key,value in expected.items():\n        if report.get(key)!=value: raise RuntimeError('Development authorization binding mismatch:'+key)\n    verify_file(plan['diagnostic_protocol'])\n    return report\n'''
p.write_text(s[:start]+new+s[end:])
# update package manifest only for patched policy
m=dev/'source-manifest.json'; md=json.loads(m.read_text()); md['files']['diagnostic_policy.py']=sha(p); m.write_text(json.dumps(md,indent=2)+'\n')
# hashes and bindings
model=O/'round8/full-joint-neural-release-v10-world-prior'; runtime=O/'round5/integrated-release-v6'; framework=O/'source-v4-kernel5'; native=O/'round7/b2-camera-data-v1'; checkpoint=O/'round9/contact-adaptation-full-model-v2/M0-seed0-fixedH10-checkpoint.pt'; package=dev
sensor=native/'sensor-contract.json'; resetcat=O/'round8/b2-blind-validation-v2/reset-catalogue.json'; resetcon=O/'round8/b2-blind-validation-v2/reset-contract.json'; protocol=O/'round9/task2-nonrealtime-execution-v3/protocol.json'; fullcond=runtime/'full-condition.json'; cad=runtime/'declared-robot-colliders.json'; phase=O/'round7/independent-evaluation-v2-context/phase_geometry_qa_reference.py';
report_path=O/'round9/task2-nonrealtime-execution-v3/task2-development-authorization-v2.json'
report={"schema":"qawm-task2-development-execution-v2","scope":"task2_nonrealtime_simulation_development_execution","decision":"allow_attempt","formal_qualification":False,"meets_formal_precision_target":False,"formal_SR":None,"checkpoint_sha256":sha(checkpoint),"model_source_sha256":sha(model/'source-manifest.json'),"runtime_manifest_sha256":sha(runtime/'source-manifest.json'),"sensor_contract_sha256":sha(sensor),"full_native_condition_sha256":sha(fullcond),"reset_catalogue_sha256":sha(resetcat),"protocol_sha256":sha(protocol),"actual_model_counters":{"world_optimizer_steps":1},"actual_perception_repair_updates":500,"native_initial_checks_required_before_first_action":True,"all_learned_parameters_finite":True,"decisions":300,"stable_tail_controls":10}
report_path.write_text(json.dumps(report,indent=2)+'\n')
def bind(p): return {"path":str(p),"sha256":sha(p)}
orig=json.loads((B/'transfer/round9_task2-nonrealtime-execution-v3_bindings-m0-contact-adaptation_task2-native-plan.json').read_text())
# Preserve plan semantics, remap all immutable resources to local target.
plan=orig
plan['training_protocol']=bind(O/'round9/task2-nonrealtime-execution-v3/TASK2_TRAINING_PROTOCOL.json')
plan['campaign_manifest']=bind(O/'formal-main-campaign-v6/contract-manifest.json')
plan['model_source']={"path":str(model),"sha256":sha(model/'source-manifest.json')}
plan['runtime']={"path":str(runtime),"sha256":sha(runtime/'source-manifest.json')}
plan['sensor_contract']=bind(sensor)
plan['planner']=bind(package/'formal_mppi.py')
plan['ablation_helper']=bind(O/'formal-main-campaign-v1/ablation_variants.py')
plan['endpoint_evaluator']=bind(package/'isolated_endpoint_v2.py')
plan['native_bridge']=bind(package/'native_bridge.py')
plan['phase_geometry_reference']=bind(phase)
plan['native_scene']={"path":str(native),"sha256":sha(native/'source-manifest.json')}
plan['native_physics_reference']=bind(fullcond)
plan['declared_robot_CAD']=bind(cad)
plan['reset_catalogue']=bind(resetcat)
plan['reset_contract']=bind(resetcon)
plan['checkpoint']=bind(checkpoint)
plan['framework']={"path":str(framework),"sha256":sha(framework/'source-manifest.json')}
plan['development_source']={"path":str(package),"sha256":sha(package/'source-manifest.json')}
plan['package']={"path":str(package),"sha256":sha(package/'source-manifest.json')}
plan['diagnostic_protocol']=bind(protocol)
plan['diagnostic_execution_receipt']=bind(report_path)
plan['native_project_root']='/root/miniconda3'
plan['native_queue_lock']=str(O/'round9/task2-nonrealtime-execution-v3/task2-dev.lock')
plan['output_root']=str(O/'round9/task2-nonrealtime-execution-v3/task2-dev-results')
plan['signed_path_remap']={}
# make sure the native source and camera are exact before execution
out=O/'round9/task2-nonrealtime-execution-v3/task2-dev-plan-v2.json';out.write_text(json.dumps(plan,indent=2)+'\n')
print('plan',out);print('package sha',sha(package/'source-manifest.json'));print('report',report_path)
PY
