"""Fix a prefix certificate check without accepting an invalid trajectory."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
CODE=r'''
from pathlib import Path
import hashlib,importlib.util,json,sys,time,types
import torch
torch.set_num_threads(1)
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
folder=S/'prefix-pruning-repair-v42';folder.mkdir(exist_ok=False)
old=S/'package-release-aligned-v39/infeasible_prefix_pruning_v1.py';text=old.read_text()
anchor="        if pred.requested_horizon!=budget.horizon or bool(pred.feasible.any()):"
assert text.count(anchor)==1
replacement="""        # Earlier feasible steps do not make a whole prefix feasible.
        # A candidate survives only if every evaluated step is feasible.
        surviving_prefix=pred.feasible.reshape(len(pred.reward),-1).bool().all(-1)
        if pred.requested_horizon!=budget.horizon or bool(surviving_prefix.any()):"""
text=text.replace(anchor,replacement);compile(text,'prefix-pruning-v42.py','exec')
new=folder/'infeasible_prefix_pruning_v1.py';new.write_text(text)
spec=importlib.util.spec_from_file_location('prefix_pruning_fix_v42',new);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
module=types.ModuleType('prefix_score_test_v42');sys.modules[module.__name__]=module
module.trajectory_scores=lambda pred,budget:('original_score',True)
Planner=type('Planner',(),{'__module__':module.__name__})
m.install_scores(Planner());budget=types.SimpleNamespace(horizon=5)
def prediction(flags,requested=5,pruned=True):
 feasible=torch.tensor(flags,dtype=torch.bool)
 return types.SimpleNamespace(reward=torch.zeros(feasible.shape[:2]),feasible=feasible,
  requested_horizon=requested,pruned_all_prefix_invalid=pruned)
cases=[[[True,False],[False,True]],[[True,True,False],[False,True,False]],[[False],[False]]]
for flags in cases:
 scores,valid=module.trajectory_scores(prediction(flags),budget)
 assert torch.isneginf(scores).all() and not valid.any()
for pred in [prediction([[True,True],[False,False]]),prediction([[True,False]],requested=4)]:
 try:module.trajectory_scores(pred,budget)
 except RuntimeError as e:assert 'Invalid prefix-pruning evidence' in str(e)
 else:raise AssertionError('An invalid certificate was accepted')
assert module.trajectory_scores(prediction([[True,True]],pruned=False),budget)==('original_score',True)
v=dict(schema='qawm-prefix-certificate-repair-v42',epoch=time.time(),old_source_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
 new_source=dict(path=str(new),sha256=hashlib.sha256(new.read_bytes()).hexdigest()),
 confirmed_bug='Old check used any feasible step rather than any candidate whose entire evaluated prefix survived',
 rejected_prefix_cases_passed=3,invalid_certificate_cases_rejected=2,unchanged_nonpruned_delegation_passed=True,
 candidate_feasibility_or_physics_relaxed=False,full_model_or_training_changed=False,CUDA_used=False,
 old_failed_trial_preserved=True,formal_SR=None)
(folder/'CPU_VALIDATION.json').write_text(json.dumps(v,indent=2)+'\n')
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');(doc/'prefix_certificate_repair_v42_20261103.json').write_text(json.dumps(v,indent=2)+'\n')
with (doc/'past_experiment.md').open('a') as f:f.write('\n\n### 2026-11-03 Prefix certificate repair V42\nFull M0 old-score test seed2026111701 failed at75controls with Invalid prefix-pruning evidence; preserve this failed assigned trial. The certificate incorrectly rejected early-terminated invalid banks whenever any earlier step was feasible. Check instead whether any candidate survives ALL computed steps. No invalid candidate is admitted; surviving and nonpruned trajectories remain unchanged. CPU:3rejected-prefix cases,2invalid-certificate guards,1nonpruned delegation pass. Current assigned V39score development remains frozen; use a new prospective package for the fix.\n')
print(json.dumps(v))
'''
if __name__=='__main__':
 c=connection('219.223.181.7',25118)
 try:
  v=json.loads(execute(c,'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(CODE),timeout=30))
  (HERE/'PREFIX_CERTIFICATE_REPAIR_V42.json').write_text(json.dumps(v,indent=2),encoding='utf8');print(json.dumps(v))
 finally:c.close()
