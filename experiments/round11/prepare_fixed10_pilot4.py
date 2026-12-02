"""Freeze four independent nominal resets and queue one unchanged full model."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/quick-sr-frozen4-v1'
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    mkdir(s,D);s.put(str(H/'pilot4_fixed_checkpoint_owner.py'),D+'/pilot4_fixed_checkpoint_owner.py')
    code=r'''from pathlib import Path
import json,hashlib,shutil,time,subprocess,numpy as np
R=Path(__ROOT__);D=Path(__DEST__);S=R/'fixed10-matched-evaluation-v3-measurement-tolerance'
assert not (D/'PILOT_PROTOCOL.json').exists()
parent=S/'jobs/M0-H10-runtime-v2-U10';plan=json.loads((parent/'plan.json').read_text())
assert plan['split']=='development' and plan['trained_horizon']==10
receipt=json.loads((parent/'training-receipt.json').read_text())
assert receipt['actual_phase_updates']==dict(grounding=0,H1=100,H5=10,H10=10)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
bind=lambda p:dict(path=str(p),sha256=sha(p))
for name in ['checkpoint.pt','training-receipt.json','export-source.json']:shutil.copy2(parent/name,D/name)
seeds=[2026112401,2026112402,2026112403,2026112404]
contract=json.loads((S/'CAMPAIGN_CONTRACT.json').read_text());protected=set(contract['development_seeds']+contract['test_seeds'])
assert not protected.intersection(seeds)
contract.update(schema='qawm-fixed10-frozen-checkpoint-pilot4-v1',development_seeds=seeds,
    scope='Preliminary independent pilot, not the32episode final test',model_updates_frozen=receipt['actual_phase_updates'])
save(D/'CAMPAIGN_CONTRACT.json',contract)
entries=[]
for seed in seeds:
    rng=np.random.Generator(np.random.PCG64(seed));xy=rng.uniform(-15e-6,15e-6,2);hand=rng.uniform(-10e-6,10e-6,2)
    z=rng.uniform(250e-6,350e-6);ap=rng.uniform(120e-6,180e-6)
    entries.append(dict(split='development',episode_seed=seed,reset_kwargs=dict(object_offset_xy_m=xy.tolist(),hand_offset_m=[*hand.tolist(),float(z)],aperture_m=float(ap))))
save(D/'reset-catalogue.json',dict(schema='qawm-fixed10-independent-nominal-pilot4-v1',entries=entries))
reset=json.loads((S/'development-reset-contract.json').read_text())
reset.update(schema='qawm-fixed10-pilot4-reset-contract-v1',catalogue_file='reset-catalogue.json',catalogue_sha256=sha(D/'reset-catalogue.json'),counts=dict(development=4),outcomes_seen_before_freeze=False)
save(D/'reset-contract.json',reset)
for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json'),
                 ('fixed10_campaign_contract','CAMPAIGN_CONTRACT.json'),('reset_catalogue','reset-catalogue.json'),('reset_contract','reset-contract.json')]:plan[key]=bind(D/name)
plan.update(episode_seeds=seeds,executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
    execution_scope='Frozen four-episode preliminary success-rate estimate, unchanged complete task',
    checkpoint_frozen_for_all_pilot_episodes=True)
assert plan['decisions']==300 and plan['endpoint_protocol']['decisions']==300
assert plan['budget']['candidates']==16 and plan['budget']['horizon']==5
assert plan['checkpoint']['sha256']==receipt['checkpoint_sha256']
save(D/'plan.json',plan)
protocol=dict(schema='qawm-fixed10-fastest-first-SR-pilot-v1',training_episodes=10,checkpoint=plan['checkpoint'],
    actual_new_data_updates=receipt['actual_phase_updates'],fresh_reset_seeds=seeds,episode_count=4,
    controls_per_episode=300,control_hz=10,endpoint_protocol=plan['endpoint_protocol'],search_budget=plan['budget'],
    full_world_model_architecture_retained=True,weights_and_search_and_success_criteria_frozen=True,
    all_task_failures_in_denominator=True,interrupted_or_infrastructure_records_separate=True,
    repeated_checkpoint_switching_within_pilot=False,earlier_old_checkpoint_results_not_pooled=True,
    existing_active_episode_not_interrupted=True,formal32_test_seeds_preserved=True,
    selection='Latest completed H10-progress10training substage, selected before these outcomes',
    estimate='successes/completed episodes, with first four result and Wilson95CI; may be0/4',epoch=time.time())
save(D/'PILOT_PROTOCOL.json',protocol)
P=Path('/opt/data/private/qawm_assembly')
command='\n'.join(['cd '+str(P),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
 'export LD_LIBRARY_PATH="'+str(P)+'/Mini/training/graphics:$LD_LIBRARY_PATH"',
 'export PYTHONPATH="'+str(P)+':'+str(P)+'/Mini:'+str(P)+'/src"',
 'export QAWM_NATIVE_PYTHON="'+str(P)+'/envs/isaac-glibc235/bin/python"',
 'export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES',
 'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1',
 'exec "'+str(P)+'/envs/isaac-glibc235/bin/python" -u "'+str(D/'pilot4_fixed_checkpoint_owner.py')+'"'])
p=subprocess.Popen(['bash','-lc',command],stdout=(D/'pilot-owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
deploy=dict(pid=p.pid,root=str(D),checkpoint=plan['checkpoint'],assigned_seeds=seeds,
    status='Queued behind current native GPU lease; no active process interrupted',epoch=time.time())
save(D/'PILOT_DEPLOY.json',deploy)
doc=P/'Mini/doc';save(doc/'fixed10_frozen_four_pilot_protocol_20261102.json',protocol)
with (doc/'past_experiment.md').open('a') as f:
    f.write('\n\n### 2026-11-02: Frozen four-episode pilot for the first independent SR estimate\n\n'
        'A four-episode nominal pilot is preregistered for the already-frozen100H1/10H5/10H10checkpoint. Seeds2026112401-2026112404are separate from the training trajectories, inspected developer resets and protected final32seeds. It uses the same complete300-control task, fixed H5/K16/I1budget,600Hzscene and unchanged lift/place/release/stable-tail criteria. No model architecture, success threshold or reset difficulty is reduced. One checkpoint is retained for all four attempts; old/interrupted checkpoint results are not pooled. The first SR may be0/4and is a preliminary estimate, not a precise final result. An exclusive pilot owner waits for the currently running native episode to release its lease, then runs the four attempts sequentially. A100training continues. This reduces time to an interpretable estimate by reducing the initial episode count and avoiding checkpoint switching; it does not promise a positive SR or a specific wall-clock completion time.\n')
print(json.dumps(deploy))
'''.replace('__ROOT__',repr(R)).replace('__DEST__',repr(D))
    v=json.loads(execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=20).strip().splitlines()[-1])
    (H/'FIXED10_PILOT4_DEPLOY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
