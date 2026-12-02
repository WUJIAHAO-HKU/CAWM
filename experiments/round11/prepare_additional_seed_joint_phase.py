"""Admit own seed1/2 H5 predecessors into the unchanged H10 recipe."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact';T=B+'/round11/matched-contact-campaign-v5-visual-reference'
D=B+'/round11/additional-seeds-joint-handoff-v1'
def main():
 c=connection('10.103.9.37',50791);s=c.open_sftp()
 try:
  code=r'''from pathlib import Path
import hashlib,json,shutil
B=Path(%r);T=Path(%r);D=Path(%r);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not D.exists();(D/'H10-entry').mkdir(parents=True)
phase=json.loads((T/'phase-H10/READY.json').read_text());entry=Path(phase['training_entry']['path']).parent
for name in ['train_full_joint.py','h10_resume_amendment.py']:
 assert sha(entry/name)==phase['expected_new_protocol']['full_source_files'][name]
 shutil.copy2(entry/name,D/'H10-entry'/name)
path=D/'H10-entry/h10_resume_amendment.py';old=path.read_text()
anchor="    if protocol['seed'] != 0 or protocol['variant_id'] != contract['role']:"
assert old.count(anchor)==1
new=old.replace(anchor,"    if protocol['seed'] not in (1,2) or protocol['seed'] != contract.get('seed') or protocol['variant_id'] != contract['role']:",1)
compile(new,str(path),'exec');path.write_text(new)
assert old.replace(anchor,'SEED_BINDING')==new.replace("    if protocol['seed'] not in (1,2) or protocol['seed'] != contract.get('seed') or protocol['variant_id'] != contract['role']:",'SEED_BINDING')
files={p.name:sha(p) for p in (D/'H10-entry').glob('*.py')}
expected=dict(phase['expected_new_protocol'],full_source_files=files,full_source_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
new_phase=dict(phase,training_entry=dict(path=str(D/'H10-entry/train_full_joint.py'),sha256=sha(D/'H10-entry/train_full_joint.py')),
 expected_new_protocol=expected,parent_binder=None,
 source_admission=dict(only_change='Own seed1/2 contract binding replaces the seed0-only admission condition; objective/model/optimizer/update/data code unchanged',
  inherited_phase_ready_sha256=sha(T/'phase-H10/READY.json'),original_trainer_sha256=sha(entry/'train_full_joint.py'),
  new_trainer_sha256=sha(D/'H10-entry/train_full_joint.py'),original_helper_sha256=sha(entry/'h10_resume_amendment.py'),
  new_helper_sha256=sha(path),neural_and_optimization_algorithm_changed=False,existing_seed0_workers_changed=False))
(D/'H10-PHASE-READY.json').write_text(json.dumps(new_phase,indent=2)+chr(10))
config=dict(schema='qawm-additional-own-seed-joint-queue-v1',
 jobs={str(gpu):[dict(variant=role,seed=seed) for seed in [1,2]] for gpu,role in [(0,'M0'),(1,'A2')]},
 priorities={'0':'Complete primary seed0 M0 and ordinary/contact QAT first','1':'Complete primary seed0 A2 plus A1/A3 first'},
 phase_ready=dict(path=str(D/'H10-PHASE-READY.json'),sha256=sha(D/'H10-PHASE-READY.json')),
 immutable_inputs=[dict(path=str(p),sha256=sha(p)) for p in [T/'READY.json',T/'source/source-manifest.json',T/'campaign/contract-manifest.json',
  B/'round11/canonical-runtime-v17-exact-normal-graph/source-manifest.json',B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood/source-manifest.json',
  D/'H10-entry/train_full_joint.py',path,B/'round6/formal-main-campaign-v1/ablation_variants.py']],
 required_grounding_counts=dict(grounding=5000,H1=0,H5=0,H10=0),target_counts=dict(grounding=5000,H1=100,H5=100,H10=100),
 effective_batch=4,physical_microbatch=4,own_seed_optimizer_sampler_and_RNG_retained=True,
 inherited_seed0_tensors=False,grounding_must_be_returned_from_actual_native_completion=True,
 current_float_QAT_native_and_CPU_workers_interrupted=False)
(D/'CONFIG.json').write_text(json.dumps(config,indent=2)+chr(10));print(json.dumps(dict(root=str(D),config_sha256=sha(D/'CONFIG.json'),new_phase=new_phase['source_admission'],queue_started=False)))
'''%(B,T,D)
  result=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=40))
  (HERE/'ADDITIONAL_SEED_JOINT_PHASE_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
 finally:s.close();c.close()
if __name__=='__main__':main()
