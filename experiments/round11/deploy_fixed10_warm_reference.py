"""Freeze a revised optimizer package for subsequently exported checkpoints.

Existing immutable job plans and the running native episode are left intact.
"""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
D='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    for name in ['warm_reference_mppi_v1.py','WARM_REFERENCE_RECORDED_AUDIT.json']:
        s.put(str(H/name),D+'/'+name)
    code=r'''from pathlib import Path
import hashlib,json,shutil,time,sys,types
D=Path(__ROOT__);pkg=D/'package-warm-reference-v4'
assert not pkg.exists(),'Frozen package already exists'
shutil.copytree(D/'package',pkg)
shutil.copy2(D/'warm_reference_mppi_v1.py',pkg/'warm_reference_mppi_v1.py')
sys.path.insert(0,str(pkg))
import torch
from correlated_mppi_candidate import corrected_update,whiten
from warm_reference_mppi_v1 import install
torch.set_num_threads(1)
torch.manual_seed(72)
a=torch.randn(16,5,5,dtype=torch.float64)*.2
mu=torch.randn(5,5,dtype=torch.float64)*.5
score=torch.randn(16,dtype=torch.float64);valid=torch.ones(16,dtype=torch.bool);valid[3]=False
for alpha in [1.,.05]:
    mppi_update=lambda proposals,scores,valid,temperature,**kw:corrected_update(proposals,scores,valid,temperature,rho=.8,**kw)
    class Fake:pass
    planner=Fake();install(planner,alpha)
    mean,weights=mppi_update(a,score,valid,1.,nominal=mu,noise_std=.35)
    ratio=-.5*whiten(a-(1-alpha)*mu,.35,.8).square().sum((1,2))+.5*whiten(a-mu,.35,.8).square().sum((1,2))
    direct=torch.softmax(torch.where(valid,score+ratio,torch.full_like(score,-float('inf'))),0)
    assert torch.allclose(weights,direct,rtol=1e-11,atol=1e-11)
    assert torch.allclose(mean,(direct[:,None,None]*a).sum(0),rtol=1e-11,atol=1e-11)
policy=pkg/'diagnostic_policy.py';text=policy.read_text()
anchor='        self._return_scale_records=install_return_scaling(self.planner)'
assert text.count(anchor)==1
text=text.replace(anchor,anchor+'\n        from warm_reference_mppi_v1 import install as warm_reference\n        self._warm_reference=warm_reference(self.planner,alpha=.05)',1)
anchor="        record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)"
assert text.count(anchor)==1
text=text.replace(anchor,anchor+"\n        record['warm_gaussian_reference']=dict(self._warm_reference)",1)
compile(text,'fixed10-warm-reference-policy.py','exec');policy.write_text(text)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','warm_reference_mppi_v1.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
old=json.loads((D/'BASE_PLAN.json').read_text());save(D/'BASE_PLAN_BEFORE_WARM_REFERENCE.json',old)
plan=dict(old)
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
    if key in plan:plan[key]=dict(path=str(policy),sha256=sha(policy))
plan['optimizer_reference']=dict(alpha=.05,mean='0.95*shifted_previous_MPC_sequence',same_covariance_as_proposal=True,
    source='Recorded public development candidate audit; no final-test outcomes seen')
pending=D/'BASE_PLAN.pending';save(pending,plan);pending.replace(D/'BASE_PLAN.json')
audit=json.loads((D/'WARM_REFERENCE_RECORDED_AUDIT.json').read_text())
receipt=dict(root=str(D),package=plan['package'],existing_episode_interrupted=False,existing_job_plans_modified=False,
    applies_to='Subsequently exported checkpoints for every model variant',alpha=.05,actual_CPU_wrapper_matches_direct_Gaussian_density=True,
    recorded_calls=len(audit['rows']),full_neural_architecture_and_all_physics_unchanged=True,
    fixed10_training_data_changed=False,formal_test_outcomes_seen=False,epoch=time.time())
save(D/'WARM_REFERENCE_DEPLOY.json',receipt)
doc=Path('/opt/data/private/qawm_assembly/Mini/doc');save(doc/'fixed10_warm_reference_mppi_20261102.json',receipt)
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Warm Gaussian MPPI reference for subsequent matched fixed10 exports\n\n'
        'The ongoing100-H1-update development episode passed22controls and recorded native finger/object contact at control29, but no full grasp-and-place success was established. A public-log audit of62actual candidate banks found median importance-weight ESS1.211/16. The unchanged full-rank AR1 proposal with a Gaussian reference centered at0.95of its warm-start mean gives median ESS6.831on those same scores. This is an explicit common optimizer hyperparameter amendment (alpha0.05), not a neural architecture or physical-model ablation. A real CPU Torch wrapper test matched direct Gaussian log-density weights and their weighted action mean at1e-11; alpha1reproduces old recorded weights within5.5e-7. It does not establish improved task performance. Existing frozen jobs and the active native episode are preserved. Subsequent checkpoint exports use the new frozen package and all variants share the same rule; old/new optimizer versions are not pooled into a matched SR. Nominal final seeds remain unseen.\n')
print(json.dumps(receipt))
'''.replace('__ROOT__',repr(D))
    v=json.loads(execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=25).strip().splitlines()[-1])
    (H/'FIXED10_WARM_REFERENCE_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
