"""Version the certificate repair; preserve every previously assigned trial."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
CODE=r'''
from pathlib import Path
import hashlib,json,os,shutil,signal,subprocess,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p));save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
old=S/'release-aligned-v39';F=S/'release-pruning-v42';F.mkdir(exist_ok=False)
assert not read(old/'PUBLISHER_STATUS.json').get('published')
assert not any((S/'jobs').glob('*-release-aligned-v39-H10/plan.json'))
# Stop only this task's CPU publisher so no old-package tests are promoted.
start=read(old/'START.json');pid=start['publisher_pid'];cmd=Path('/proc')/str(pid)/'cmdline'
if cmd.exists():
 assert b'release_score_publisher_v41.py' in cmd.read_bytes();os.kill(pid,signal.SIGTERM)
save(F/'OLD_PUBLISHER_SUPERSEDED.json',dict(pid=pid,epoch=time.time(),reason='Pre-test implementation repair; old assigned native episodes stay frozen',old_status=read(old/'PUBLISHER_STATUS.json')))
base=read(old/'BASE_PLAN.json');pkg=S/'package-release-pruning-v42';shutil.copytree(base['package']['path'],pkg)
fix=S/'prefix-pruning-repair-v42/infeasible_prefix_pruning_v1.py';shutil.copy2(fix,pkg/fix.name)
manifest=read(pkg/'source-manifest.json');manifest['files'][fix.name]=sha(pkg/fix.name);save(pkg/'source-manifest.json',manifest)
for key in ['package','development_source']:base[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:base[key]=bind(pkg/'diagnostic_policy.py')
base['visual_task_potential']['source']=bind(pkg/'visual_task_potential_v1.py')
base['prefix_certificate_repair']=bind(S/'prefix-pruning-repair-v42/CPU_VALIDATION.json')
for name in ['CAMPAIGN_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json']:shutil.copy2(old/name,F/name)
base['fixed10_campaign_contract']=bind(F/'CAMPAIGN_CONTRACT.json');save(F/'BASE_PLAN.json',base)
protocol=read(old/'PROTOCOL.json');protocol.update(schema='qawm-release-score-prefix-repair-pipeline-v43',
 epoch=time.time(),parent_protocol=bind(old/'PROTOCOL.json'),source_package=base['package'],prefix_certificate_repair=base['prefix_certificate_repair'],
 original_fresh_test_seeds_retained=True,all_these_test_seeds_unconsumed=True,
 development_job='M0-release-pruning-v42-development-H10',formal_job_naming_retains_score_revision='release-aligned-v39',formal_SR=None)
save(F/'PROTOCOL.json',protocol)
J=S/'jobs/M0-release-pruning-v42-development-H10';J.mkdir(exist_ok=False)
src=S/'jobs/M0-release-aligned-v39-development-H10'
for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
 if (src/name).exists():shutil.copy2(src/name,J/name)
pilot=read(src/'plan.json')
for key in ['package','development_source','policy','diagnostic_policy','visual_task_potential','prefix_certificate_repair','fixed10_campaign_contract']:pilot[key]=base[key]
pilot.update(checkpoint=bind(J/'checkpoint.pt'),frozen_training_receipt=bind(J/'training-receipt.json'),diagnostic_execution_receipt=bind(J/'training-receipt.json'),
 executor_agreement_receipt=str(J/'FIRST_EXECUTOR_AGREEMENT.json'))
save(J/'plan.json',pilot)
publisher=(S/'release_score_publisher_v41.py').read_text().replace("F=S/'release-aligned-v39'","F=S/'release-pruning-v42'").replace("S/'jobs/M0-release-aligned-v39-development-H10'","S/'jobs/M0-release-pruning-v42-development-H10'")
anchor=" if any(a.get('executed_controls')!=300 or a.get('worker_exit_code')!=0 for a in attempts):"
assert publisher.count(anchor)==1
publisher=publisher.replace(anchor," if any(a.get('worker_exit_code')!=0 or (a.get('executed_controls')!=300 and not (a.get('success') is False and a.get('outcome')=='planning_or_perception_failure')) for a in attempts):")
file=S/'release_pruning_publisher_v43.py';compile(publisher,str(file),'exec');file.write_text(publisher)
save(F/'PREVIOUS_REQUIRED_PROFILE.json',read(S/'REQUIRED_PHYSICS_PROFILE.json'))
q=S/'REQUIRED_PHYSICS_PROFILE.pending';save(q,dict(package=base['package'],formal_test_requires_repaired_training_provenance=True,
 reason='Use corrected all-prefix-invalid certificate at next episode; preserve active trial',protocol=bind(F/'PROTOCOL.json')));q.replace(S/'REQUIRED_PHYSICS_PROFILE.json')
p=subprocess.Popen(['python3','-u',str(file)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),cwd=str(S),
 stdout=(F/'publisher.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
record=dict(publisher_pid=p.pid,epoch=time.time(),phase='corrected_certificate_development_queued',development_job=J.name,
 package=base['package'],protocol=bind(F/'PROTOCOL.json'),active_native_episode_unchanged=True,formal_SR=None)
save(F/'START.json',record)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'release_pruning_pipeline_v43_20261103.json',dict(record,protocol_contents=protocol))
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-03 Prospective prefix-repair pipeline V43\nQueue the same full M0 checkpoint and V39release objective in a new package with the corrected all-prefix-invalid certificate. Active old-package trial remains frozen. Stop only our unneeded CPU V41publisher before it promotes any test. The32unconsumed fresh paired seeds and all success/search/data settings are retained. Two new-package development trials precede final publication, with at least1full-horizon success required. Early normal policy/perception failures remain failed trials, not erased. No formal SR yet.\n')
print(json.dumps(record))
'''
if __name__=='__main__':
 c=connection('219.223.181.7',25118)
 try:
  v=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= python3 -c '+shlex.quote(CODE),timeout=30))
  (HERE/'PRUNING_PIPELINE_V43_START.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v))
 finally:c.close()
