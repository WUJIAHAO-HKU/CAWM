"""Replace the rejected fused executor with a checked raw-equation graph.

The H1-complete checkpoint, all network modules, observation gates, native
scene and 300-control grasp/release endpoint remain unchanged. This is a new
development package; v18 and its rejection receipt are retained verbatim.
"""
from pathlib import Path
import hashlib
import json
import shutil

R = Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
old = R/'intermediate-M0-native-v18'
out = R/'intermediate-M0-native-v19-exact-projection'
candidate = R/'normal-projection-graph-candidate-v4/source'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n')


proof = json.loads((candidate.parent/'gpu-check/REPORT.json').read_text())
assert proof['phase'] == 'complete' and proof['actual_optimizer_updates'] == 0
assert all(x['forward_bitwise_equal'] for x in proof['reports'])
assert all(x['accepted'] and x['VJP_equal'] for x in proof['actual_signature_checks'])
queue = (R/'operations/queue_intermediate_native_v17.py').read_text()
assert 'intermediate-M0-native-v18' in queue
out.mkdir(exist_ok=False)
shutil.copytree(old/'package', out/'package', ignore=shutil.ignore_patterns('__pycache__'))
source = (out/'package/diagnostic_policy.py').read_text()
old_block = """        from fused_velocity_checked import install
        self._optimization_counters=install(self.model,fusion='small_QPs')"""
new_block = """        graph_source=Path(plan['normal_projection_graph_source']['path'])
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
assert source.count(old_block) == 1
source = source.replace(old_block, new_block, 1)
token = "        record['physics_optimization']=dict(self._optimization_counters)"
assert source.count(token) == 1
source = source.replace(token,
    "        self._optimization_counters['normal_projection_graph_calls']=self._normal_graph_handle.calls\n"+token, 1)
compile(source, str(out/'package/diagnostic_policy.py'), 'exec')
(out/'package/diagnostic_policy.py').write_text(source)

manifest = {p.name: sha(p) for p in (out/'package').iterdir()
            if p.is_file() and p.name != 'source-manifest.json'}
save(out/'package/source-manifest.json', dict(files=manifest))
plan = json.loads((old/'plan.json').read_text())


def remap(value):
    if isinstance(value, dict):
        return {k: remap(v) for k, v in value.items()}
    if isinstance(value, list):
        return [remap(v) for v in value]
    if isinstance(value, str):
        return value.replace(str(old/'package'), str(out/'package'))
    return value


plan = remap(plan)
for name in ['package', 'development_source']:
    plan[name] = dict(path=str(out/'package'), sha256=sha(out/'package/source-manifest.json'))
plan['diagnostic_execution_receipt'] = dict(path=str(out/'package/diagnostic_policy.py'),
                                          sha256=sha(out/'package/diagnostic_policy.py'))
plan['executor_agreement_receipt'] = str(out/'FIRST_EXECUTOR_AGREEMENT.json')
plan['normal_projection_graph_source'] = dict(path=str(candidate),
    manifest=dict(path=str(candidate/'SOURCE_MANIFEST.json'), sha256=sha(candidate/'SOURCE_MANIFEST.json')))
plan['physics_execution_adapter'] = dict(path=str(candidate/'normal_projection_graph_candidate.py'),
    sha256=sha(candidate/'normal_projection_graph_candidate.py'))
plan['contact_kernel_fusion'] = 'none; original tensor equations and complete normal projection CUDA graph'
plan['execution_scope'] = 'Fixed H1-complete full architecture native development, original endpoint; no fused contact core'
plan['prior_rejected_executor_receipt'] = dict(path=str(old/'FIRST_EXECUTOR_AGREEMENT.json'),
    sha256=sha(old/'FIRST_EXECUTOR_AGREEMENT.json'))
save(out/'plan.json', plan)
save(out/'READY.json', dict(phase='exact_projection_graph_full_model_development_ready',
    plan_sha256=sha(out/'plan.json'), checkpoint_sha256=plan['checkpoint']['sha256'],
    actual_training_phase_updates=dict(grounding=5000, H1=100, H5=0, H10=0),
    complete_training_curriculum=False, full_architecture=True,
    native_budget=plan['budget'], first_full_MPPI_reference_agreement_required=True,
    isolated_projection_proof_sha256=sha(candidate.parent/'gpu-check/REPORT.json'), formal_SR=None))
queue = queue.replace('intermediate-M0-native-v18', out.name)
(R/'operations/queue_native_exact_projection_v19.py').write_text(queue)
print(out/'plan.json')
