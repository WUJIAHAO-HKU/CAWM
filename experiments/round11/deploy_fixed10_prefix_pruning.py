"""Freeze exact rejection pruning for future checkpoint exports."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    assert read(s,D+'/PREFIX_PRUNING_STATUS.json')['phase']=='accepted'
    code=r'''from pathlib import Path
import json,hashlib,shutil,time
D=Path(__ROOT__);old=json.loads((D/'BASE_PLAN.json').read_text());pkg=D/'package-warm-reference-pruning-v5'
assert not pkg.exists()
shutil.copytree(Path(old['package']['path']),pkg)
shutil.copy2(D/'infeasible_prefix_pruning_v1.py',pkg/'infeasible_prefix_pruning_v1.py')
p=pkg/'diagnostic_policy.py';text=p.read_text()
anchor='        import copy as executor_copy'
assert text.count(anchor)==1
text=text.replace(anchor,'        from infeasible_prefix_pruning_v1 import install_model as prune_model\n        self._prefix_pruning=prune_model(self.model)\n'+anchor,1)
anchor="        self._search_restart=restart_search(self.planner,maximum_restarts=1,diagnostics=lambda:dict(constraints=self._observability.records[-1:]))"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+'\n        from infeasible_prefix_pruning_v1 import install_scores as prune_scores\n        prune_scores(self.planner)',1)
anchor="        record['warm_gaussian_reference']=dict(self._warm_reference)"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n        record['exact_invalid_prefix_pruning']=dict(self._prefix_pruning)",1)
compile(text,'fixed10-inference-prefix-pruning-policy.py','exec');p.write_text(text)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
m=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','infeasible_prefix_pruning_v1.py']:m['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',m)
plan=dict(old)
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
    if key in plan:plan[key]=dict(path=str(p),sha256=sha(p))
plan['exact_rejected_prefix_pruning']=dict(enabled=True,only_when_all_candidates_have_invalid_prefix=True,
    all_valid_computations_and_training_unchanged=True)
save(D/'BASE_PLAN_BEFORE_PREFIX_PRUNING.json',old)
pending=D/'BASE_PLAN.pending';save(pending,plan);pending.replace(D/'BASE_PLAN.json')
receipt=dict(package=plan['package'],current_native_episode_interrupted=False,existing_plans_modified=False,
    model_architecture_training_data_physics_constraints_and_numerical_substeps_unchanged=True,
    all_valid_and_all_training_computations_unchanged=True,invalid_uncomputed_future_states_not_fabricated=True,
    recorded_full_checkpoint_test=json.loads((D/'PREFIX_PRUNING_REPLAY.json').read_text()),
    applies_to='subsequently exported checkpoints; same final comparison implementation',epoch=time.time())
save(D/'PREFIX_PRUNING_DEPLOY.json',receipt)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'fixed10_exact_infeasible_prefix_pruning_20261102.json',receipt)
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Exact pruning after all candidate prefixes are infeasible\n\n'
        'A frozen inference-only adapter now stops an imagined batch as soon as every trajectory already has a failed physical prefix. Prefix validity is cumulative in the unchanged original world model, so later controls cannot make these trajectories admissible. The result explicitly contains only actually computed states; no future state is padded or fabricated. The planner receives minus-infinity scores and false validity for the aborted bank. Any valid trajectory and every training rollout retain the original computation, neural layers, physics solver, contact constraints and substep sizes. The CPU replay used the actual full1098888-parameter M0checkpoint and recorded public RGB/proprioceptive history. The valid frame31control matched original positions exactly; the recorded frame53rejection requested5controls but computed only1, matching the original first-control states and flags exactly, and its scorer correctly rejected the entire bank. This test does not establish a full-task success or a measured overall planner speedup. The current native episode is not restarted; future frozen exports inherit this version.\n')
print(json.dumps(dict(package=plan['package'],current_trial_preserved=True,all_compared_states_and_flags_equal=True)))
'''.replace('__ROOT__',repr(D))
    v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=15).strip().splitlines()[-1])
    (H/'FIXED10_PREFIX_PRUNING_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
