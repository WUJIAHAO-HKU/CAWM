"""Final actual teacher with the qualified two-view pixel-likelihood estimator."""
from pathlib import Path
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
text=(HERE/'bind_completed_native_v8.py').read_text()
text=text.replace('matched-M0-transfer-v8','matched-M0-transfer-v9')
text=text.replace('matched-M0-native-v8','matched-M0-native-v9')
exec(compile(text,'<actual-complete-teacher-original-exact-physics-binding>','exec'))

geometry=json.loads((HERE/'PIXEL_GOAL_PLANE_BINDING.json').read_text())
candidate=HERE/'pixel_likelihood_goal_plane_candidate.py'
if sha(candidate)!=geometry['sha256']:raise RuntimeError('Qualified image metric helper changed')
for key in ['actual_geometric_tests','public_RGB_replay']:
    if sha(geometry[key]['path'])!=geometry[key]['sha256']:
        raise RuntimeError('Actual image estimator qualification changed:'+key)
tests=json.loads(Path(geometry['actual_geometric_tests']['path']).read_text())
if not (tests['phase']=='passed_geometric_roundtrip_and_incompatible_views_rejection'
        and tests['incompatible_visible_views_rejected']
        and tests['original3px_visibility_positive_depth_and_incidence_limits_unchanged']):
    raise RuntimeError('Image estimator qualification is incomplete')

package=out/'package'
shutil.copy2(candidate,package/candidate.name)
policy=package/'diagnostic_policy.py';text=policy.read_text()
memory=json.loads((HERE/'NATIVE_MEMORY_SAFE_EXECUTOR_ADMISSION.json').read_text())
proof=memory['actual_native_full_MPPI_proof']
if sha(proof['path'])!=proof['sha256']:raise RuntimeError('Actual memory-lifetime executor proof changed')
actual=json.loads(Path(proof['path']).read_text())
if not (actual['phase']=='accepted' and actual['max_action_difference']==0.
        and actual['candidate_and_mean_feasibility_equal']):raise RuntimeError('Memory-lifetime executor lacks actual full-plan agreement')
memory_helper=HERE/'first_plan_executor_agreement_memory_safe.py'
if sha(memory_helper)!=memory['source_sha256']:raise RuntimeError('Qualified memory-lifetime helper changed')
shutil.copy2(memory_helper,package/memory_helper.name)
token='from first_plan_executor_agreement import install'
if text.count(token)!=1:raise RuntimeError('Actual complete-teacher comparison import changed')
text=text.replace(token,'from first_plan_executor_agreement_memory_safe import install',1)
anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
if text.count(anchor)!=1:raise RuntimeError('Actual complete-teacher policy initialization changed')
text=text.replace(anchor,
    "        from pixel_likelihood_goal_plane_candidate import install as pixel_goal\n"
    "        self._pixel_goal_estimator=pixel_goal(self.model)\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
manifest=json.loads((package/'source-manifest.json').read_text())
manifest['files'][candidate.name]=sha(package/candidate.name)
manifest['files'][memory_helper.name]=sha(package/memory_helper.name)
manifest['files']['diagnostic_policy.py']=sha(policy)
helper=HERE/'native_output_io.py'
shutil.copy2(helper,package/helper.name)
manifest['files'][helper.name]=sha(package/helper.name)
entry=package/'run_diagnostic_native.py';entry_text=entry.read_text()
token='from pathlib import Path'
if entry_text.count(token)!=1:raise RuntimeError('Actual native entry import changed')
entry_text=entry_text.replace(token,token+'\nfrom native_output_io import install as install_output_io\ninstall_output_io(Path(__file__).resolve().parent.parent)',1)
compile(entry_text,str(entry),'exec');entry.write_text(entry_text)
manifest['files'][entry.name]=sha(entry)
save(package/'source-manifest.json',manifest)
plan=json.loads((out/'plan.json').read_text())
plan['visual_geometry_adapter']=dict(geometry,path=str(package/candidate.name))
plan['output_io_adapter']=binding(package/helper.name)
plan['executor_agreement_memory_adapter']=dict(binding(package/memory_helper.name),actual_native_proof=proof)
for name in ['package','development_source']:
    plan[name]=dict(path=str(package),sha256=sha(package/'source-manifest.json'))
plan['diagnostic_execution_receipt']=binding(policy)
plan['execution_scope']='Actual completed teacher native development; same complete exact physics and original strict visual limits, pixel-likelihood known-plane RGB estimator'
save(out/'plan.json',plan)
save(out/'READY.json',dict(phase='completed_teacher_pixel_likelihood_exact_executor_ready',
    plan_sha256=sha(out/'plan.json'),full_architecture=True,
    actual_training_required=dict(grounding=5000,H1=100,H5=100,H10=100),
    native_budget=plan['budget'],first_input_reference_check_required=True,
    original_visual_thresholds_and_both_views_retained=True,formal_SR=None))
print(out/'plan.json')
