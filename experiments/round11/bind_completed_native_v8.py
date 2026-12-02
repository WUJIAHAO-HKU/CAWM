"""Completed-teacher binder using the actual full-plan-checked exact executor."""
from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent
template = (HERE/'bind_completed_native_v6.py').read_text()
template = template.replace('matched-M0-transfer-v6', 'matched-M0-transfer-v8')
template = template.replace('matched-M0-native-v6', 'matched-M0-native-v8')
exec(compile(template, '<completed-teacher-matched-exact-executor-base>', 'exec'))

admission = json.loads((HERE/'NATIVE_EXACT_EXECUTOR_ADMISSION.json').read_text())
if admission.get('normal_projection_graph_activated') is not True:
    raise RuntimeError('An actual positive normal-graph invocation proof is required')
activation = admission['activation_proof']
activation_path = Path(activation['path'])
if sha(activation_path) != activation['sha256']:
    raise RuntimeError('Actual normal-graph activation proof changed')
activation_record = json.loads(activation_path.read_text())
if not (activation_record['normal_projection_graph_calls'] > 0
        and activation_record['actual_signature_checks']
        and all(r['accepted'] for r in activation_record['actual_signature_checks'].values())):
    raise RuntimeError('Normal-graph source was present but not executed')
candidate = Path(admission['source']['path'])
if sha(candidate/'SOURCE_MANIFEST.json') != admission['source']['manifest_sha256']:
    raise RuntimeError('Admitted exact executor source changed')
proof_path = Path(admission['full_MPPI_proof']['path'])
if sha(proof_path) != admission['full_MPPI_proof']['sha256']:
    raise RuntimeError('Actual full-plan executor agreement changed')
proof = json.loads(proof_path.read_text())
if not (proof['phase'] == 'accepted' and proof['max_action_difference'] == 0.
        and proof['candidate_and_mean_feasibility_equal']):
    raise RuntimeError('Exact executor lacks an accepted full MPPI comparison')

policy = out/'package/diagnostic_policy.py'
text = policy.read_text()
old = """        from fused_velocity_checked import install
        self._optimization_counters=install(self.model,fusion='whole')"""
new = """        graph_source=Path(plan['normal_projection_graph_source']['path'])
        verify_file(plan['normal_projection_graph_source']['manifest'])
        graph_manifest=json.loads((graph_source/'SOURCE_MANIFEST.json').read_text())
        for name,digest in graph_manifest['files'].items():
            if Path(name).name!=name or sha(graph_source/name)!=digest:
                raise RuntimeError('Complete normal projection executor changed:'+name)
        sys.path.append(str(graph_source))
        from normal_projection_graph_candidate import install
        self._normal_graph_handle=install(self.model)
        self._optimization_counters=dict(complete_original_normal_KKT_graph=True,
            partial_core_fusion=False,all_active_bases_retained=True,
            actual_signature_checks=self._normal_graph_handle.receipts)"""
assert text.count(old) == 1
text = text.replace(old, new, 1)
anchor = "        record['physics_optimization']=dict(self._optimization_counters)"
assert text.count(anchor) == 1
text = text.replace(anchor,
    "        self._optimization_counters['normal_projection_graph_calls']=self._normal_graph_handle.calls\n"+anchor, 1)
compile(text, str(policy), 'exec')
policy.write_text(text)
manifest = json.loads((out/'package/source-manifest.json').read_text())
manifest['files']['diagnostic_policy.py'] = sha(policy)
save(out/'package/source-manifest.json', manifest)
plan = json.loads((out/'plan.json').read_text())
plan['normal_projection_graph_source'] = dict(path=str(candidate),
    manifest=binding(candidate/'SOURCE_MANIFEST.json'))
plan['physics_execution_adapter'] = binding(candidate/'normal_projection_graph_candidate.py')
plan['contact_kernel_fusion'] = 'none; original complete KKT tensor equations CUDA graph'
plan['prior_actual_executor_proof'] = admission['full_MPPI_proof']
for name in ['package', 'development_source']:
    plan[name] = dict(path=str(out/'package'), sha256=sha(out/'package/source-manifest.json'))
plan['diagnostic_execution_receipt'] = binding(policy)
save(out/'plan.json', plan)
save(out/'READY.json', dict(phase='completed_teacher_exact_executor_ready',
    plan_sha256=sha(out/'plan.json'), full_architecture=True,
    actual_training_required=dict(grounding=5000, H1=100, H5=100, H10=100),
    native_budget=plan['budget'], first_input_reference_check_required=True,
    prior_full_MPPI_agreement=admission['full_MPPI_proof'], formal_SR=None))
print(out/'plan.json')
