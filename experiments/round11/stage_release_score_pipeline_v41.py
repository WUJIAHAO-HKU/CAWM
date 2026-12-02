"""Queue a frozen-score development pilot and fresh paired tests behind it."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
S='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
REMOTE=r'''
from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json,os,shutil,subprocess,time
import numpy as np
S=Path(SPATH);F=S/'release-aligned-v39';F.mkdir(exist_ok=False)
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
oldplan=read(S/'jobs/M0-synchronous-H10/plan.json')
assert all(oldplan['repaired_training_provenance']['actual_phase_updates']['H'+str(k)]==100 for k in [1,5,10])
score_root=S.parent/'grasp-root-cause-v1/release-score-v39'
validation=read(score_root/'CPU_VALIDATION.json');score=score_root/'source/visual_task_potential_v1.py'
assert validation['score_monotonicity_pass'] and validation['finite_gradient_pass'] and validation['source_sha256']==sha(score)
pkg=S/'package-release-aligned-v39';shutil.copytree(oldplan['package']['path'],pkg)
shutil.copy2(score,pkg/'visual_task_potential_v1.py')
manifest=read(pkg/'source-manifest.json');manifest['files']['visual_task_potential_v1.py']=sha(pkg/'visual_task_potential_v1.py')
save(pkg/'source-manifest.json',manifest)
base=dict(oldplan)
for key in ['package','development_source']:base[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:base[key]=bind(pkg/'diagnostic_policy.py')
base['visual_task_potential']=dict(source=bind(pkg/'visual_task_potential_v1.py'),CPU_validation=bind(score_root/'CPU_VALIDATION.json'),
 scope='Prospectively frozen target/support-region score revision; all learned weights and neural modules retained',
 success_endpoint_changed=False,all_variant_comparisons_share_this_score=True)
base['release_score_revision']='release-aligned-v39'
# Fresh independent catalogue: the same nominal distribution and same metric.
seeds=list(range(2026112501,2026112533));used=set()
for p in (S/'jobs').glob('*/plan.json'):used.update(read(p).get('episode_seeds',[]))
assert not used.intersection(seeds)
contract=read(S/'CAMPAIGN_CONTRACT.json');contract['test_seeds']=seeds
contract.update(score_revision='release-aligned-v39',test_seed_amendment='Fresh paired seeds frozen after development-only score diagnosis; no score chosen from any test outcome',
 parent_contract=bind(S/'CAMPAIGN_CONTRACT.json'),epoch=time.time())
save(F/'CAMPAIGN_CONTRACT.json',contract)
entries=[]
for seed in seeds:
 rng=np.random.Generator(np.random.PCG64(seed))
 object_xy=rng.uniform(-15e-6,15e-6,2).tolist();hand_xy=rng.uniform(-10e-6,10e-6,2).tolist()
 entries.append(dict(split='final_closed_loop',episode_seed=seed,reset_kwargs=dict(
  object_offset_xy_m=object_xy,hand_offset_m=hand_xy+[float(rng.uniform(250e-6,350e-6))],
  aperture_m=float(rng.uniform(120e-6,180e-6)))))
catalogue=read(S/'final-reset-catalogue.json');catalogue['entries']=entries
catalogue.update(parent_catalogue=bind(S/'final-reset-catalogue.json'),outcomes_seen_before_freeze=False)
save(F/'final-reset-catalogue.json',catalogue)
reset=read(S/'final-reset-contract.json')
reset.update(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
 parent_reset_contract=bind(S/'final-reset-contract.json'),catalogue_file='final-reset-catalogue.json',
 catalogue_sha256=sha(F/'final-reset-catalogue.json'),numpy_version=np.__version__,
 original_literal_catalogue_sha256=sha(F/'final-reset-catalogue.json'),outcomes_seen_before_freeze=False,
 SDK_started=False,test_executed=False,score_revision='release-aligned-v39')
save(F/'final-reset-contract.json',reset)
base['fixed10_campaign_contract']=bind(F/'CAMPAIGN_CONTRACT.json')
save(F/'BASE_PLAN.json',base)
protocol=dict(schema='qawm-prospective-release-score-pipeline-v41',epoch=time.time(),
 score_revision='release-aligned-v39',source_package=base['package'],CPU_validation=base['visual_task_potential']['CPU_validation'],
 main_checkpoint=oldplan['checkpoint'],training_repeated=False,neural_architecture_or_physics_changed=False,
 original_four_geometry_score_weights_preserved=True,success_endpoint=oldplan['endpoint_protocol'],
 native_budget=oldplan['budget'],training_episodes=10,
 development_acceptance=dict(episode_seeds=contract['development_seeds'],full_controls=300,minimum_successes=1,
  purpose='Verify corrected score can complete development task before spending on independent tests; not an80percent performance claim'),
 final_test_seeds=seeds,all_variants=['M0','A1','A2','A3'],
 final_main_target=dict(successes_at_least=26,denominator=32,SR_strictly_above=.8),
 no_test_outcomes_used_for_score_or_checkpoint_selection=True,
 old_current_episode_runs_to_completion=True,old_unstarted_final_trials_preserved_and_deferred_by_profile=True,
 formal_SR=None)
save(F/'PROTOCOL.json',protocol)
# Pilot checkpoint and its receipts are immutable copies of the full M0 export.
J=S/'jobs/M0-release-aligned-v39-development-H10';J.mkdir(exist_ok=False)
for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
 p=S/'jobs/M0-synchronous-H10'/name
 if p.exists():shutil.copy2(p,J/name)
pilot=dict(base)
pilot.update(split='development',episode_seeds=contract['development_seeds'],checkpoint=bind(J/'checkpoint.pt'),
 frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
 reset_catalogue=bind(S/'development-reset-catalogue.json'),reset_contract=bind(S/'development-reset-contract.json'),
 executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'),full_training_stage_complete=True,
 execution_scope='Full learned M0, frozen complete checkpoint; prospective release-score development validation')
save(J/'plan.json',pilot)
# Owner reads the required package only when selecting the NEXT episode.
save(F/'PREVIOUS_REQUIRED_PHYSICS_PROFILE.json',read(S/'REQUIRED_PHYSICS_PROFILE.json'))
temp=S/'REQUIRED_PHYSICS_PROFILE.pending';save(temp,dict(package=base['package'],
 formal_test_requires_repaired_training_provenance=True,reason='Prospective development release-score validation first, then fresh paired tests; do not interrupt current assigned episode',
 protocol=bind(F/'PROTOCOL.json')));temp.replace(S/'REQUIRED_PHYSICS_PROFILE.json')
publisher=S/'release_score_publisher_v41.py'
p=subprocess.Popen(['python3','-u',str(publisher)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),
 cwd=str(S),stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record=dict(publisher_pid=p.pid,epoch=time.time(),phase='development_pilot_queued_after_current_frozen_episode',
 source_package=base['package'],development_job=J.name,protocol=bind(F/'PROTOCOL.json'),
 pending_final_tests_only_after_registered_development_acceptance=True,formal_SR=None)
save(F/'START.json',record)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'release_score_pipeline_v41_20261102.json',dict(record,protocol_contents=protocol))
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-02 Prospective release-score pipeline V41\nThe frozen full M0 checkpoint is queued for two original nominal development resets with the CPU-validated V39 score. The current assigned original-score episode remains unchanged through300controls; its remaining unstarted package is deferred by the next-job profile. After both development trials finish, at least1complete success is required to publish fresh32-seed paired tests for each full100/100/100M0/A1/A2/A3checkpoint. Fresh seeds2026112501-2532 use the same nominal distribution, endpoint and H5/K16/I1budget. No test outcomes were used to choose this amendment. No80percent result yet. See release_score_pipeline_v41_20261102.json.\n')
print(json.dumps(record))
'''
if __name__=='__main__':
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  s.put(str(HERE/'release_score_publisher_v41.py'),S+'/release_score_publisher_v41.py')
  code=REMOTE.replace('SPATH',repr(S));compile(code,'stage-release-score-pipeline-v41.py','exec')
  v=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -c '+shlex.quote(code),timeout=40))
  (HERE/'RELEASE_SCORE_PIPELINE_V41_START.json').write_text(json.dumps(v,indent=2),encoding='utf8')
  print(json.dumps(v))
 finally:s.close();c.close()
