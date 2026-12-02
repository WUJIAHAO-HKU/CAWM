from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11';G=R+'/grasp-root-cause-v1';S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 s.put(str(H/'grasp_dynamics_repair_v22.py'),G+'/grasp_dynamics_repair_v22.py')
 code=r'''from pathlib import Path
import hashlib,json,shutil,time
R=Path(__R__);G=R/'grasp-root-cause-v1';S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
admission=json.loads((G/'GRASP_REPAIR_ADMISSION_V22.json').read_text());assert admission['ready_for_native_development'] is True
read=lambda p:json.loads(Path(p).read_text());save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();bind=lambda p:dict(path=str(p),sha256=sha(p))
parent=S/'jobs/M0-H10-contact-v6-U10';old=read(parent/'plan.json');pkg=S/'package-synchronous-grasp-v22';assert not pkg.exists()
shutil.copytree(Path(old['package']['path']),pkg)
source=G/'source-v22-synchronous';names=['contact_batch_independence_v7.py','actuator_tracking_v9.py','estimated_contact_geometry_v12.py',
 'sticking_floor_feasibility_v13.py','matched_contact_activation_v19.py','synchronous_contact_integration_v21.py']
for name in names:shutil.copy2(source/name,pkg/name)
shutil.copy2(G/'grasp_dynamics_repair_v22.py',pkg/'grasp_dynamics_repair_v22.py');names.append('grasp_dynamics_repair_v22.py')
p=pkg/'diagnostic_policy.py';text=p.read_text()
anchor="        install_first_check(self,self._reference_physics,plan['executor_agreement_receipt'])"
assert text.count(anchor)==1
text=text.replace(anchor,"        from grasp_dynamics_repair_v22 import install as repair_grasp_dynamics\n        self._grasp_dynamics_repair=repair_grasp_dynamics(self.model,self._reference_physics,native_condition_path=Path(plan['runtime']['path'])/'full-condition.json')\n"+anchor)
anchor="        record['oriented_support_observation']=__import__('copy').deepcopy(self._oriented_support['records'][-1:])"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n        record['grasp_dynamics_repair']=self._grasp_dynamics_repair")
compile(text,'grasp-repair-policy-v22.py','exec');p.write_text(text)
potential=pkg/'visual_task_potential_v1.py';text=potential.read_text()
anchor="height=(position[...,2]-state.support_plane_z_m.reshape(-1)-cfg.cube_half_side_m).clamp_min(0)"
assert text.count(anchor)==1;text=text.replace(anchor,"height=gaps[...,2].clamp_min(0)");potential.write_text(text)
manifest=read(pkg/'source-manifest.json')
for name in names+['diagnostic_policy.py','visual_task_potential_v1.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
job=S/'jobs/M0-grasp-repaired-v22-U10';job.mkdir()
checkpoint=G/'visual-pose-repair-v1/checkpoint.pt';shutil.copy2(checkpoint,job/'checkpoint.pt')
receipt=read(parent/'training-receipt.json');receipt['checkpoint_sha256']=sha(job/'checkpoint.pt')
receipt['visual_auxiliary_repair']=dict(actual_optimizer_updates=48,episode=202611030002,current_RGB_only=True,
   separate_from_world_updates=True,full_architecture_retained=True,formal_result=False)
receipt['inference_physics_amendment']=dict(admission=admission,package=bind(pkg/'source-manifest.json'),
   matched_new_physics_joint_training_pending=True,formal_qualification=False)
save(job/'training-receipt.json',receipt)
pose=read(old['measurement_pose_tolerance_contract']['path']);pose['estimated_pose_negative_gap_tolerance_m']=20e-6
pose['scope']='Explicit current visual-pose uncertainty bound for repaired development inference'
profile=S/'grasp-repair-visual-pose-tolerance20um.json';save(profile,pose)
plan=dict(old)
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
 if key in plan:plan[key]=bind(pkg/'diagnostic_policy.py')
for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=bind(job/name)
plan['measurement_pose_tolerance_contract']=bind(profile)
plan['numerical_development']=dict(plan['numerical_development'],selected_coarse_substep_s=.002)
plan['executor_agreement_receipt']=str(job/'FIRST_EXECUTOR_AGREEMENT.json')
plan['grasp_dynamics_amendment']=receipt['inference_physics_amendment']
plan['execution_scope']='Full learned M0 with measured grasp prediction repair; development only; no teacher actions or fitted poses in policy'
save(job/'plan.json',plan)
# A new owner admits this repaired profile and keeps the untouched final seeds
# queued until matched corrected-backend training has actually been exported.
save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=plan['package'],formal_test_requires_repaired_training_provenance=True,
 reason='Known old integrator/batch defects repaired; preserve old jobs without consuming protected final seeds'))
owner=(S/'fixed10_native_evaluation_owner_io_v4.py').read_text()
anchor="   if not p or (job/'ENGINEERING_REPAIR_REQUIRED.json').exists() or (job/'DEVELOPMENT_SUPERSEDED.json').exists():continue"
assert owner.count(anchor)==1
owner=owner.replace(anchor,anchor+"\n   required=read(D/'REQUIRED_PHYSICS_PROFILE.json')\n   if required and p.get('package')!=required['package']:continue\n   if p['split']=='final_test' and not p.get('repaired_training_provenance'):continue")
owner=owner.replace("if '-U' in job.name else 100","if '-U' in job.name else 100")
(S/'fixed10_native_evaluation_owner_repaired_v5.py').write_text(owner)
v=dict(job=job.name,checkpoint=plan['checkpoint'],package=plan['package'],admission=admission,
  main_world_architecture_retained=True,protected_test_seeds_not_consumed=True,formal_SR=None,epoch=time.time())
save(S/'GRASP_REPAIRED_V22_READY.json',v)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'grasp_dynamics_repaired_v22_20261102.json',v)
with (doc/'past_experiment.md').open('a') as f:
 f.write('\n\n### 2026-11-02: Repaired grasp integration admitted to native development\n\n'
  'The complete1098888-parameter M0now predicts3.988umfor a4umTRAIN lift, -0.016umunder hold, and19.984umover the five-step20umlift. The same lift is identical alone or in a mixed three-candidate bank, with every physical prefix valid. This is causal learned RGB-state prediction, not native task success. No fitted pose or teacher action is inserted into the actual policy.\n\n'
  'The accepted repair retains all neural, force, friction, adhesion, residual, six-DoF and final-constraint modules. It fixes row-global collapsed contact boxes and row-global position convergence; initializes a bounded, fixed-along-rollout visual/CAD interface offset; matches the native2umcontact detection range instead of10nm; checks the existing sticking candidate against its own floor inequalities; and evaluates contact at a shared time level before advancing object and gripper together. The prior integrator advanced the gripper first and could cancel a sticking lift in its final tapered-tool projection. Initial interface offsets are explicit predictor geometry approximations and do not alter native simulation or its endpoint.\n\n'
  'The earlier assertion that every legacy zero-aperture action froze the actuator was too broad: source inspection confirmed the CAD base already tracked a persistent target. The explicit joint-target implementation clarifies the coordinate mapping; the decisive measured fixes are synchronized integration and contact/geometry handling. Rejected angular-projection and FP64-physics candidates are not deployed.\n\n'
  'The RGBauxiliary candidate has48separately counted current-image updates on one of the existing ten TRAINepisodes; inherited world updates remain320and are not increased by these auxiliary steps. Repaired-backend matched joint training remains to be run before formal comparisons. Development uses unchanged nominal resets, native600Hzphysics, complete300-control endpoint, H5/K16/I1and no scripted actions. Old jobs and failures are preserved; protected final32seeds are held for correctly trained exports.\n')
print(json.dumps(v))
'''.replace('__R__',repr(R))
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
 (H/'GRASP_REPAIRED_V22_READY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
