"""Freeze a10px observation profile without changing weights or frozen3px results."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
OLD='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'
NEW=OLD.replace('-v1','-v2-reprojection10px')
policy=(H/'fixed10-evaluation-policy.py').read_text(encoding='utf-8')
anchor='        from temporal_rgb_keypoint_candidate import install as temporal_RGB'
assert policy.count(anchor)==1
policy=policy.replace(anchor,"""        profile=json.loads(verify_file(plan['geometry_acceptance_contract']).read_text())
        from reprojection_acceptance_v1 import install as install_geometry_acceptance
        self._geometry_acceptance=install_geometry_acceptance(profile['max_object_reprojection_px'])
"""+anchor,1)
anchor='        self._support_RGB_geometry=support_RGB(self.model)'
policy=policy.replace(anchor,anchor+"\n        self._support_RGB_geometry.update(original_visibility_parallax_conditioning_and3px_limits_retained=False,explicit_reprojection_profile=self._geometry_acceptance)",1)
anchor='        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker)'
policy=policy.replace(anchor,anchor+"\n        self._contact_RGB_observer.update(original_stereo_visibility_and3px_gates_retained=False,explicit_reprojection_profile=self._geometry_acceptance)",1)
anchor="        record['support_RGB_geometry']=__import__('copy').deepcopy(self._support_RGB_geometry['records'][-1:])"
policy=policy.replace(anchor,anchor+"\n        record['geometry_acceptance']=dict(self._geometry_acceptance)",1)
compile(policy,'geometry10px-policy.py','exec')
(H/'fixed10-evaluation-policy-10px.py').write_text(policy,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 mkdir(s,NEW)
 for local,name in [('fixed10-evaluation-policy-10px.py','diagnostic_policy.py'),('reprojection_acceptance_v1.py','reprojection_acceptance_v1.py')]:s.put(str(H/local),NEW+'/'+name)
 code=r'''from pathlib import Path
import hashlib,json,shutil,time
old=Path(__OLD__);D=Path(__NEW__);pkg=D/'package'
assert not (D/'PROFILE_READY.json').exists()
shutil.copytree(old/'package',pkg)
for name in ['diagnostic_policy.py','reprojection_acceptance_v1.py']:shutil.copy2(D/name,pkg/name)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
bind=lambda p:dict(path=str(p),sha256=sha(p))
for name in ['CAMPAIGN_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json','development-reset-catalogue.json','development-reset-contract.json']:
 shutil.copy2(old/name,D/name)
contract=dict(schema='qawm-common10px-observation-profile-v1',previous_reprojection_px=3.,max_object_reprojection_px=10.,
 scope='All fixed10 M0/A1/A2/A3 closed-loop inference; training recipe and weights unchanged',
 original_solver_visibility_positive_depth_parallax_conditioning_and_finiteness_checks_retained=True,
 contact_physics_and_success_endpoint_unchanged=True,simulator_truth_not_policy_input=True,
 reason='User authorizes a less strict observation threshold; old early-development errors6.9-8.5px caused initial hard stops',
 no_final_test_outcomes_seen=True,old3px_results_preserved=str(old),epoch=time.time())
save(D/'GEOMETRY_ACCEPTANCE_CONTRACT.json',contract)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','reprojection_acceptance_v1.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((old/'BASE_PLAN.json').read_text())
for key in ['package','development_source']:plan[key]=bind(pkg/'source-manifest.json');plan[key]['path']=str(pkg)
for key in ['policy','diagnostic_policy']:
 if key in plan:plan[key]=bind(pkg/'diagnostic_policy.py')
plan['geometry_acceptance_contract']=bind(D/'GEOMETRY_ACCEPTANCE_CONTRACT.json')
plan['geometry_observation_profile']='common10px-v1'
save(D/'BASE_PLAN.json',plan)
# Reuse immutable actual checkpoints; do not reuse or overwrite their old attempts.
(D/'jobs').mkdir()
for source in (old/'jobs').iterdir():
 if not (source/'plan.json').exists():continue
 job=D/'jobs'/source.name;job.mkdir()
 for name in ['checkpoint.pt','export-source.json','training-receipt.json']:shutil.copy2(source/name,job/name)
 current=json.loads((source/'plan.json').read_text())
 for key in ['package','development_source','policy','diagnostic_policy','geometry_acceptance_contract','geometry_observation_profile']:current[key]=plan[key]
 for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:current[key]=bind(job/name)
 current['fixed10_campaign_contract']=bind(D/'CAMPAIGN_CONTRACT.json')
 kind='final' if current['split']=='final_test' else 'development'
 for key in ['reset_catalogue','reset_contract']:current[key]=bind(D/(kind+'-'+key.replace('_','-')+'.json'))
 current['executor_agreement_receipt']=str(job/'FIRST_EXECUTOR_AGREEMENT.json')
 save(job/'plan.json',current)
v=dict(root=str(D),source=str(old),old3px_attempts_preserved=True,threshold_px=10.,
 full_main_architecture_unchanged=True,training_uninterrupted=True,package=plan['package'],epoch=time.time())
save(D/'PROFILE_READY.json',v);print(json.dumps(v))
'''.replace('__OLD__',repr(OLD)).replace('__NEW__',repr(NEW))
 compile(code,'build-common-10px.py','exec')
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=30));(H/'FIXED10_10PX_PROFILE_READY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
