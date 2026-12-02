"""Publish frozen paired tests only after prespecified development validation."""
from pathlib import Path
import hashlib,json,os,shutil,time,traceback

S=Path(__file__).resolve().parent
F=S/'release-pruning-v42'
VARIANTS=['M0','A1','A2','A3']

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))
def save(p,v):
 p=Path(p);tmp=p.with_suffix('.pending');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)

def cycle():
 protocol=read(F/'PROTOCOL.json')
 pilot=S/'jobs/M0-release-pruning-v42-development-H10'
 seeds=read(pilot/'plan.json')['episode_seeds']
 attempts=[]
 for seed in seeds:
  p=pilot/('seed'+str(seed))/'PAIRED_ATTEMPT.json'
  if p.exists():attempts.append(read(p))
 status=dict(schema='qawm-release-score-test-publisher-v41',pid=os.getpid(),epoch=time.time(),
  development_complete=len(attempts),development_required=len(seeds),published=[],formal_SR=None)
 if (pilot/'ENGINEERING_REPAIR_REQUIRED.json').exists():
  return dict(status,phase='development_infrastructure_repair_required')
 if len(attempts)!=len(seeds):return dict(status,phase='waiting_prespecified_full_development_trials')
 if any(a.get('worker_exit_code')!=0 or (a.get('executed_controls')!=300 and not (a.get('success') is False and a.get('outcome')=='planning_or_perception_failure')) for a in attempts):
  return dict(status,phase='development_incomplete_no_formal_promotion')
 successes=sum(a.get('success') is True for a in attempts)
 status['development_successes']=successes
 if successes<protocol['development_acceptance']['minimum_successes']:
  return dict(status,phase='development_criterion_failed_no_formal_promotion')
 acceptance=F/'DEVELOPMENT_ACCEPTANCE.json'
 if not acceptance.exists():save(acceptance,dict(phase='prospective_development_acceptance_passed',epoch=time.time(),
  requirement=protocol['development_acceptance'],attempts=attempts,
  independent_test_outcomes_used_for_selection=False,formal_SR=None))
 for variant in VARIANTS:
  src=S/'jobs'/(variant+'-synchronous-H10')
  if not (src/'plan.json').exists():continue
  p=read(src/'plan.json');receipt=read(src/'training-receipt.json')
  if any(receipt['actual_phase_updates'].get('H'+str(H))!=100 for H in [1,5,10]):continue
  if sha(src/'checkpoint.pt')!=p['checkpoint']['sha256']:raise RuntimeError('Frozen checkpoint changed')
  target=S/'jobs'/(variant+'-release-aligned-v39-H10')
  if (target/'plan.json').exists():
   committed=read(target/'plan.json')
   if committed['checkpoint']['sha256']!=p['checkpoint']['sha256']:raise RuntimeError('Attempted test-checkpoint replacement')
   status['published'].append(target.name);continue
  target.mkdir(exist_ok=True)
  for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
   if (src/name).exists():shutil.copy2(src/name,target/name)
  plan=read(F/'BASE_PLAN.json')
  plan.update(variant=variant,deployment_id=variant,checkpoint=bind(target/'checkpoint.pt'),
   frozen_training_receipt=bind(target/'training-receipt.json'),diagnostic_execution_receipt=bind(target/'training-receipt.json'),
   split='final_test',episode_seeds=read(F/'CAMPAIGN_CONTRACT.json')['test_seeds'],
   reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'),
   executor_agreement_receipt=str(target/'FIRST_EXECUTOR_AGREEMENT.json'),
   repaired_training_provenance=p['repaired_training_provenance'],trained_horizon=10,
   interim_training_progress=False,full_training_stage_complete=True,
   prospective_release_score_development_acceptance=bind(acceptance))
  save(target/'plan.json',plan);status['published'].append(target.name)
 status['phase']='accepted_development_publishing_prespecified_final_models'
 return status

if __name__=='__main__':
 deadline=time.time()+7*86400
 while time.time()<deadline:
  try:save(F/'PUBLISHER_STATUS.json',cycle())
  except Exception as e:save(F/'PUBLISHER_STATUS.json',dict(pid=os.getpid(),phase='retry',error=repr(e),traceback=traceback.format_exc(),epoch=time.time(),formal_SR=None))
  time.sleep(30)
