"""Freeze the proved exact projection backend and the pending stable-loss phase.

The v17 neural equations, targets and optimizer are unchanged. v18 corrects
only the intended RGB union likelihood and remains pending a full joint update.
"""
from pathlib import Path
import hashlib
import json
import shutil
import time

B = Path('/opt/qawm-contact/round11')
OLD = B/'canonical-runtime-v16-inactive-cone-certificate'
EXACT = B/'canonical-runtime-v17-exact-normal-graph'
STABLE = B/'canonical-runtime-v18-stable-RGB-contact-likelihood'
PROBE = B/'normal-projection-full-joint-v7'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy_release(parent, target):
    target.mkdir(exist_ok=False)
    manifest = json.loads((parent/'source-manifest.json').read_text())
    for name, digest in manifest['files'].items():
        source = (parent/name).resolve()
        destination = (target/name).resolve()
        if not source.is_relative_to(parent.resolve()) or not destination.is_relative_to(target.resolve()):
            raise RuntimeError('Numerical release member escaped its root')
        if sha(source) != digest:
            raise RuntimeError('Frozen parent changed: '+name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    return manifest


def freeze(target, manifest, extra):
    names = set(manifest['files']) | set(extra)
    manifest = dict(manifest, files={name: sha(target/name) for name in sorted(names)})
    (target/'source-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return sha(target/'source-manifest.json')


comparison = json.loads((PROBE/'COMPARISON.json').read_text())
candidate = json.loads((PROBE/'candidate/status.json').read_text())
if not comparison.get('accepted') or candidate.get('actual_optimizer_updates') != 1 or candidate.get('normal_projection_graph_calls', 0) <= 0:
    raise RuntimeError('An actual complete candidate joint update and comparison are required')
if len(candidate['evidence']) != 18 or any(v['nonzero_gradient_tensors'] == 0 or v['changed_tensors'] == 0 for v in candidate['evidence'].values()):
    raise RuntimeError('Every active full-model learned group must update')

manifest = copy_release(OLD, EXACT)
shutil.copy2(PROBE/'source/normal_projection_graph_candidate.py', EXACT/'normal_projection_graph_candidate.py')
path = EXACT/'run_canonical_backend.py'
source = path.read_text()
anchor = 'geometry_handles=[];early_handles=[];contact_handles=[]'
assert source.count(anchor) == 1
source = source.replace(anchor, anchor+';normal_graph_handles=[]', 1)
anchor = 'from joint_contact_velocity_candidate import install as install_jaw_response'
assert source.count(anchor) == 1
source = source.replace(anchor, anchor+'\nfrom normal_projection_graph_candidate import install as install_normal_graph', 1)
anchor = "    contact_handles.append(dict(friction=install_joint_friction(model),history=install_normal_history(model),cone=install_cone_certificate(model),jaw=install_jaw_response(model)))"
assert source.count(anchor) == 1
extra = '''
    def normal_graph_event(record):
        with (output/'EXACT_NORMAL_GRAPH_CHECKS.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\\n')
    normal_graph_handles.append(install_normal_graph(model,event=normal_graph_event))
'''
source = source.replace(anchor, anchor+extra, 1)
anchor = '    return original_save(payload,*a,**kw)'
assert source.count(anchor) == 1
source = source.replace(anchor, '''    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,normal_projection_graph_provenance=dict(
            source_sha256=sha_normal_graph,
            full_joint_comparison_sha256=normal_graph_comparison_sha,
            all_physical_constraints_and_active_bases_retained=True,
            neural_equations_changed=False,
            snapshots=[dict(calls=h.calls,encountered_calls=h.encountered_calls,
                enabled_calls=h.enabled_calls,receipts=h.receipts,routing=h.routing) for h in normal_graph_handles]))
'''+anchor, 1)
anchor = "manifest_sha=hashlib.sha256((release/'source-manifest.json').read_bytes()).hexdigest()"
assert source.count(anchor) == 1
source = source.replace(anchor, anchor+"\nsha_normal_graph=hashlib.sha256((release/'normal_projection_graph_candidate.py').read_bytes()).hexdigest()\nnormal_graph_comparison_sha="+repr(sha(PROBE/'COMPARISON.json')), 1)
compile(source, str(path), 'exec')
path.write_text(source)
exact_sha = freeze(EXACT, manifest, ['normal_projection_graph_candidate.py'])
admission = dict(phase='qualified_for_training_continuation', epoch=time.time(),
    backend_manifest_sha256=exact_sha, parent_backend_manifest_sha256=sha(OLD/'source-manifest.json'),
    full_B4_H10_comparison=dict(path=str(PROBE/'COMPARISON.json'), sha256=sha(PROBE/'COMPARISON.json')),
    active_normal_graph_calls=candidate['normal_projection_graph_calls'],
    learned_groups=18, gradients_max_abs_difference=max((r['max_abs_difference'] or 0) for r in comparison['checks']['gradients']),
    updated_parameters_bitwise_identical=all((r['max_abs_difference'] or 0) == 0 for r in comparison['checks']['parameters']),
    candidate_development_optimizer_updates=1, formal_training_updates_added=0,
    actual_per_signature_forward_and_VJP_guards_required=True,
    neural_architecture_or_scientific_targets_changed=False, native_MPPI_admission=False)
(EXACT/'ADMISSION.json').write_text(json.dumps(admission, indent=2)+'\n')

manifest = copy_release(EXACT, STABLE)
shutil.copy2(B/'stable-RGB-contact-likelihood-v1/stable_visual_attachment_loss.py', STABLE/'stable_visual_attachment_loss.py')
path = STABLE/'run_canonical_backend.py'
source = path.read_text()
anchor = 'from normal_projection_graph_candidate import install as install_normal_graph'
assert source.count(anchor) == 1
source = source.replace(anchor, anchor+'\nfrom stable_visual_attachment_loss import install as install_stable_RGB_likelihood\nRGB_loss_handles=[]', 1)
anchor = '    result=original_prepare(model,*a,**kw)'
assert source.count(anchor) == 1
source = source.replace(anchor, anchor+'\n    RGB_loss_handles.append(install_stable_RGB_likelihood())', 1)
anchor = '    return original_save(payload,*a,**kw)'
source = source.replace(anchor, '''    if isinstance(payload,dict) and 'state_dict' in payload and 'training_protocol' in payload:
        payload=dict(payload,RGB_attachment_likelihood_provenance=dict(
            implementation=RGB_loss_handles,
            intended_bernoulli_union_likelihood_unchanged=True,
            probability_clamp_gradient_plateau_removed=True,
            supervised_labels_and_neural_architecture_unchanged=True,
            applies_at_matched_H10_phase_boundary=True))
'''+anchor, 1)
compile(source, str(path), 'exec')
path.write_text(source)
stable_sha = freeze(STABLE, manifest, ['stable_visual_attachment_loss.py'])
pending = dict(phase='pending_full_joint_update_validation', epoch=time.time(),
    backend_manifest_sha256=stable_sha, parent_backend_manifest_sha256=exact_sha,
    numerical_regression=dict(path=str(B/'stable-RGB-contact-likelihood-v1/STABLE_ATTACHMENT_CHECKS.json'),
        sha256=sha(B/'stable-RGB-contact-likelihood-v1/STABLE_ATTACHMENT_CHECKS.json')),
    intended_use='Both M0/A2 at the same H10 boundary; QAT inherits the final teacher backend',
    full_B4_H10_update_pending=True, automatic_qualification=False)
(STABLE/'ADMISSION.json').write_text(json.dumps(pending, indent=2)+'\n')
print(json.dumps(dict(exact_backend=str(EXACT), exact_manifest_sha256=exact_sha,
    stable_backend=str(STABLE), stable_manifest_sha256=stable_sha, stable_admission=pending['phase'])), flush=True)
