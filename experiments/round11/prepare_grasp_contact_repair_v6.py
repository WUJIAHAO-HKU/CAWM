"""Freeze two demonstrated grasp-stage fixes without changing the neural model."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    for name in ['independent_adaptive_inference_v2.py','oriented_support_observer_v2.py']:
        s.put(str(H/name),R+'/grasp-root-cause-v1/'+name)
    code=r'''from pathlib import Path
import hashlib,json,shutil,time
R=Path(__ROOT__);S=R/'fixed10-matched-evaluation-v3-measurement-tolerance';D=R/'grasp-root-cause-v1'
assert json.loads((D/'INDEPENDENT_FIX_STATUS.json').read_text())['phase']=='accepted'
assert json.loads((D/'H10_OBSERVER_FIXED_STATUS.json').read_text())['phase']=='complete'
history=json.loads((D/'H10_OBSERVER_FIXED_REPLAY.json').read_text())['rows']
assert len(history)==29 and all(all(row['geometry_valid'][0]) for row in history)
pkg=S/'package-contact-root-v6';assert not pkg.exists()
base=json.loads((S/'BASE_PLAN.json').read_text());shutil.copytree(Path(base['package']['path']),pkg)
for name in ['independent_adaptive_inference_v2.py','oriented_support_observer_v2.py']:shutil.copy2(D/name,pkg/name)
policy=pkg/'diagnostic_policy.py';text=policy.read_text()
anchor='        from adaptive_predictor_substep_candidate import install as adaptive_numerics'
assert text.count(anchor)==1
text=text.replace(anchor,'        from independent_adaptive_inference_v2 import install as adaptive_numerics',1)
anchor='        from contact_consistent_rgb_observer_candidate import install as contact_RGB'
assert text.count(anchor)==1
text=text.replace(anchor,'        from oriented_support_observer_v2 import install as oriented_support\n        self._oriented_support=oriented_support(self.model,maximum_reprojection_px=profile[\'max_object_reprojection_px\'])\n'+anchor,1)
anchor="        record['contact_consistent_RGB_observer']=__import__('copy').deepcopy(self._contact_RGB_observer['records'][-1:])"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n        record['oriented_support_observation']=__import__('copy').deepcopy(self._oriented_support['records'][-1:])",1)
compile(text,'contact-root-repair-policy-v6.py','exec');policy.write_text(text)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
bind=lambda p:dict(path=str(p),sha256=sha(p))
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','independent_adaptive_inference_v2.py','oriented_support_observer_v2.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
save(S/'BASE_PLAN_BEFORE_CONTACT_REPAIR_V6.json',base)
for key in ['package','development_source']:base[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
    if key in base:base[key]=bind(policy)
base['grasp_contact_repair']=dict(version=6,independent_validated_candidate_results=True,orientation_consistent_known_support=True,
    stereo_px_limit_unchanged=10,negative_gap_rejection_tolerance_unchanged_m=10e-6,neural_architecture_or_weights_changed=False)
pending=S/'BASE_PLAN.pending';save(pending,base);pending.replace(S/'BASE_PLAN.json')
jobs=[]
for variant,parent_name in [('M0','M0-H10-runtime-v2-U10'),('A2','A2-H10-U10')]:
    parent=S/'jobs'/parent_name
    if not (parent/'plan.json').exists():continue
    old=json.loads((parent/'plan.json').read_text());assert old['split']=='development'
    job=S/'jobs'/(variant+'-H10-contact-v6-U10');job.mkdir()
    for name in ['checkpoint.pt','training-receipt.json','export-source.json']:shutil.copy2(parent/name,job/name)
    plan=dict(old)
    for key in ['package','development_source','policy','diagnostic_policy','native_bridge','sdk_runtime_isolation','grasp_contact_repair']:
        if key in base:plan[key]=base[key]
    for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=bind(job/name)
    plan['executor_agreement_receipt']=str(job/'FIRST_EXECUTOR_AGREEMENT.json')
    plan['execution_scope']='Same trained checkpoint with validated contact-observer and adaptive-candidate bug fixes, development only'
    save(job/'plan.json',plan);jobs.append(dict(job=job.name,checkpoint=plan['checkpoint']))
v=dict(package=base['package'],jobs=jobs,all_future_variants_share_same_profile=True,
    actual_same_world_model_parameters=True,training_data_and_camera_and_native_physics_unchanged=True,
    changes='Per-candidate validated state selection; current-RGB orientation-consistent support correction',
    validation=dict(independent_cpu_case=json.loads((D/'INDEPENDENT_FIX_STATUS.json').read_text()),
      causal_observation_frames=29,causal_observation_invalid_frames=0),
    remaining_limit='Orientation/height accuracy and full grasp/placement success are still unestablished',epoch=time.time())
save(S/'CONTACT_REPAIR_V6_READY.json',v)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'fixed10_contact_root_repair_v6_20261102.json',v)
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Two concrete grasp-stage implementation defects repaired\n\n'
        'On the exact saved GPUbelief, a16-row recorded bank had15coarse-valid rows and1coarse failure. The old adapter recomputed all16at0.5ms and discarded all15accepted results, returning16failed trajectories. This reproduced in both reference and accelerated GPUengines, while all-zero B1/B16coarse banks passed. The repair retains each actually accepted coarse result and its original audits, taking a fine result only for coarse-rejected rows. It does not force a validity bit or weaken a constraint. A fresh CPUcheck on the exact saved belief recovered6valid rows and retained the zero candidate identically when mixed with failing neighbours. CPU/GPUcoarse validity counts differ and remain separately recorded. The first repair still computes the full fine batch, so no selective-refinement speedup is claimed.\n\n'
        'The early-H10visual failure was caused by a mismatch between a centre-height support correction and the predicted cube orientation: a corrected centre could still put tilted cube corners12umunder the support, causing repeated RGBrejection and a1.4mmlateral physical-prior excursion. An orientation-aware minimum COMheight is now applied only to existing fresh stereo-valid measurements, within the unchanged10pxreprojection allowance and known support footprint. Lifted poses are never pulled down; orientation is retained. Graph ROI/features, contact probabilities from learned heads, position memory and measured velocity are updated consistently. No contact truth or simulator pose is input. The same29public frames now retain valid/fresh observation through frame28, eliminating that prior runaway. Height error in the corrected pose remains about12umand is not claimed to be solved.\n\n'
        'The new inference package keeps the complete1098888-parameter M0world model, full physics/residual solver, H5/K16/I1MPPIbudget and all original native endpoint criteria. The same frozen100H1/10H5/10H10weights are rebound for development execution; no new data, action script or successful outcome is added. All variants inherit the same future inference profile. Current canonical A100training recipe is unchanged; these observation/numerical fixes are development inference amendments pending end-to-end validation and matched training migration.\n')
print(json.dumps(v))
'''.replace('__ROOT__',repr(R))
    value=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=20).strip().splitlines()[-1])
    (H/'GRASP_CONTACT_REPAIR_V6_READY.json').write_text(json.dumps(value,indent=2),encoding='utf-8');print(json.dumps(value))
finally:s.close();c.close()
