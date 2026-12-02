"""Prepare a separate, resumable 600-update branch; preserve frozen results."""
from pathlib import Path
import json, sys, shlex
L = Path(__file__).resolve().parent
sys.path.insert(0, str(L))
from transfer_public_targets import connection
from transfer_completed_native import execute

REMOTE = r'''
from pathlib import Path
import json, hashlib, shutil, time, ast
B=Path('/opt/qawm-contact'); N=B/'round11/fixed10-grasp-repaired-v2'
D=B/'round11/continuation600-v175'; Q=N/'QAT-fixed10-v44'
P=B/'round11/qualified-QAT-owner-v112'
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert not (D/'ACTIVATION.json').exists(), 'Already activated; inspect existing owner'
D.mkdir(exist_ok=True)
sources=Q/'source-chain-contract-v56'; dest=D/'qat-source'
shutil.copytree(sources,dest,dirs_exist_ok=True)
original=(sources/'train_task_qat.py').read_text()
old_digest=read(Q/'fit/protocol.json')['qat_source_sha256']
old_files={p.name:sha(p) for p in sources.glob('*.py')}
assert hashlib.sha256(json.dumps(old_files,sort_keys=True).encode()).hexdigest()==old_digest
changed=original
needle="  if profiles!=PROFILES or target!=300:raise ValueError('This release binds bothFP16/W8A8 and300 matched optimizer updates')"
assert changed.count(needle)==1
changed=changed.replace(needle,needle+"\n  target=600  # Registered budget extension v175; objective and teacher unchanged.")
changed=changed.replace("horizon_schedule='roundrobin by common committed update,100 updates per H at300 total'", "horizon_schedule='roundrobin by common committed update,200 updates per H at600 total',budget_extension='continuation600-v175; parent campaign remains immutable at300'")
# Only the changed entry's source digest may migrate. All other resume bindings
# (teacher, data, optimizer structure, recipe, batch, initialization) stay exact.
helper="\ndef compatible_binding(key,old,new):\n return old==new or (key=='qat_source_sha256' and old=="+repr(old_digest)+")\n"
changed=changed.replace('\ndef main():',helper+'\ndef main():')
for a,b in [
 ("if ip[key]!=protocol[key]:raise ValueError('Calibrated initialization binding changed:'+key)","if not compatible_binding(key,ip[key],protocol[key]):raise ValueError('Calibrated initialization binding changed:'+key)"),
 ("if old['qat_training_protocol'][key]!=protocol[key]:raise ValueError('QAT resume binding changed:'+key)","if not compatible_binding(key,old['qat_training_protocol'][key],protocol[key]):raise ValueError('QAT resume binding changed:'+key)")]:
 assert changed.count(a)==1;changed=changed.replace(a,b)
ast.parse(changed);(dest/'train_task_qat.py').write_text(changed)
assert all(sha(dest/k)==v for k,v in old_files.items() if k!='train_task_qat.py')
parents={}
for v in ['M0','A2','A1','A3']:
 e=read(N/'exports'/v/'H10/EXPORT.json');p=Path(e['checkpoint']['path'])
 assert sha(p)==e['checkpoint']['sha256']
 assert all(e['actual_new_data_phase_updates']['H'+str(h)]==100 for h in [1,5,10])
 parents[v]=e
write(D/'PROTOCOL.json',dict(schema='qawm-matched-600-update-continuation-v175',epoch=time.time(),
 target_total_new_data_updates_per_float_variant=600,target_phase_updates=dict(H1=200,H5=200,H10=200),
 starting_total_per_variant=300,variants=['M0','A2','A1','A3'],parents=parents,
 data=read(N/'DATA_READY.json'),effective_batch=4,seed=0,
 float_learning_rates=dict(vision=1e-5,other=1e-4),
 QAT=dict(target_per_recipe=600,recipes=['ordinary','contact'],profiles=['FP16','W8A8'],
 teacher=read(Q/'PREPARED_CHAIN_CONTRACT_V56.json')['teacher'],
 teacher_is_frozen_300_update_model=True,new_600_float_teacher_not_substituted=True,
 ancestor_source_sha256=old_digest,original_source_files=old_files,
 source_files={p.name:sha(p) for p in dest.glob('*.py')},
 resume_migration='Only QAT source digest changes for explicit budget extension; optimizer, RNG and pending gradients retained'),
 architecture_objectives_dataset_and_existing_ablation_definitions_unchanged=True,
 evaluation=dict(existing_frozen300_evaluation_unchanged=True,new600_results_require_new_checkpoint_binding_and_fresh_seeds=True),
 scheduling='GPU1 exclusive bounded blocks rotate M0,A2,A1,A3,QAT; existing GPU0 baseline and native evaluation continue',
 block_seconds=1800,wall_bound_days=7,former_recipe_nominal_100_overridden_by_explicit_phase_target_200=True))
print(json.dumps(dict(directory=str(D),parents={k:v['checkpoint'] for k,v in parents.items()},qat_parent_source=old_digest)))
'''

if __name__ == '__main__':
 c=connection('10.103.9.37',50791)
 try:
  out=execute(c,'python3 -c '+shlex.quote(REMOTE),timeout=60)
  (L/'CONTINUE600_PREPARED_V175.json').write_text(out,encoding='utf-8');print(out)
 finally:c.close()
