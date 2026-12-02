"""Prepare immutable variant-aware learned-MPPI evaluation for the fixed10 study."""
from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
from registered_variant_native_source_v2 import policy_source
H=Path(__file__).resolve().parent
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v1'

receipt='''def diagnostic_execution_receipt(plan):
    if plan.get('budget')!=FIXED_BUDGET:raise RuntimeError('Fixed10 search budget changed')
    contract=json.loads(verify_file(plan['fixed10_campaign_contract']).read_text())
    r=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    variant=plan['variant'];stage=plan['trained_horizon']
    if variant not in contract['variants'] or r['variant_id']!=variant:raise RuntimeError('Wrong actual trained variant')
    if r['training_episodes']!=10 or r['snapshot_sha256']!=contract['snapshot_sha256']:raise RuntimeError('Training snapshot differs')
    actual=r['actual_phase_updates']
    expected={str('H'+str(k)):100 if k<=stage else 0 for k in [1,5,10]}
    if plan.get('interim_training_progress'):
        if not r.get('interim_training_progress') or stage!=1 or plan['split']!='development':raise RuntimeError('Training-progress exports are development only')
        if actual['H1']<10 or actual['grounding'] or actual['H5'] or actual['H10']:raise RuntimeError('Insufficient actual progress updates')
    elif actual!=dict(grounding=0,**expected):raise RuntimeError('Incomplete declared new-data stage')
    if r['checkpoint_sha256']!=plan['checkpoint']['sha256']:raise RuntimeError('Checkpoint receipt differs')
    if plan['split']=='final_test':
        if stage!=10 or plan['episode_seeds']!=contract['test_seeds']:raise RuntimeError('Only frozen final H10 on prespecified32 resets')
    elif plan['split']=='development':
        if stage!=1 or plan['episode_seeds']!=contract['development_seeds']:raise RuntimeError('Only frozen H1 interim paired development')
    else:raise RuntimeError('Invalid independent evaluation split')
    if r['world_optimizer_steps']<sum(actual.values()):raise RuntimeError('Actual optimizer buffer/counter differs')
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=r['logical_parameters'],actual_phase_updates=actual,
        actual_model_counters={'world_optimizer_steps':r['world_optimizer_steps']},
        global_qualification_flags=r['global_qualification_flags'],known_development_accuracy=None,
        completed_training_budget=stage==10,formal_qualification=False,formal_SR=None,
        variant_id=variant,prediction_mode='hybrid',fixed10_small_data_study=True)

'''
policy=policy_source((H/'fixed10-reference-current-policy.py').read_text(encoding='utf-8'))
start=policy.index('def diagnostic_execution_receipt(plan):');end=policy.index('class DiagnosticPolicy:',start)
policy=policy[:start]+receipt+policy[end:]
policy=policy.replace("if int(seed) not in DEVELOPMENT_SEEDS:raise RuntimeError('Developer seed outside registered pair')",
 "if int(seed) not in self.plan['episode_seeds']:raise RuntimeError('Unregistered fixed10 independent reset')")
old='        self._static_residual_cache=reuse_static_residual(self.model,reference_physics=self._reference_physics)'
assert policy.count(old)==1
policy=policy.replace(old,"        self._static_residual_cache=reuse_static_residual(self.model,reference_physics=self._reference_physics) if hasattr(self.model,'residual_head') else dict(active=False,reason='A3_has_no_residual_module')")
compile(policy,'fixed10-policy.py','exec')

runner=(H/'fixed10-native-runner.py').read_text(encoding='utf-8')
old="""        from buffered_native_geometry_qa import install as buffered_full_rate_QA
        bridge._buffered_full_rate_QA=buffered_full_rate_QA(bridge)
        real_step=bridge.step"""
new="""        # Native600Hz dynamics are unchanged; private geometry is sampled at
        # control boundaries exactly as in the frozen training acquisition.
        # This mode never claims full-rate mesh/penetration certification.
        bridge.env._physics_tick=bridge._tick
        bridge.env.cfg=dataclasses.replace(bridge.env.cfg,physics_rate_contact_audit=False)
        def real_step(action):
            value=action.detach().cpu().numpy()
            if value.shape!=(5,) or not bridge.np.isfinite(value).all() or bridge.np.abs(value).max()>1:
                raise RuntimeError('Normalized learned MPPI action required')
            before=bridge.env.physics_ticks
            diagnostic=bridge.env.step(value)
            actual_substeps=bridge.env.physics_ticks-before
            if actual_substeps!=60:raise RuntimeError('Native600Hz condition changed')
            bridge.control+=1
            snapshot=bridge.geometry.snapshot('fixed10_evaluation_control_boundary_only')
            bridge.last_phase=snapshot
            row=dict(diagnostic)
            row['tool_minimum_surface_gap_m']=min(snapshot['actual_outer_CAD_gap_m'])
            row['finger_contact_counts']=[v['count'] for v in snapshot['native_contact_samples']]
            forces=row['adhesion_audit']['pair_magnitudes_n']
            row['finger_adhesion_forces_n']=[forces['left_finger'],forces['right_finger']]
            gap=min(snapshot['actual_outer_CAD_gap_m']);support=snapshot['support_plane_gap_m']
            qa=dict(sample_hz=10,physics_hz=600,actual_physics_substeps=actual_substeps,full_rate_QA_claimed=False,
                minimum_outer_CAD_gap_m=gap,minimum_support_gap_m=support,
                original_mesh_crossing=any(not v['clear'] for v in snapshot['original_mesh_surface_intersection']),
                passed=bool(gap>=-1e-7 and support>=-1e-7))
            row['independent_mesh_geometry_QA']=qa
            bridge.last_diagnostic=row;bridge.last_qa=qa
            atomic(bridge.episode_dir/('private-control-%03d.json'%bridge.control),row)
            return bridge.adapter.observe(bridge.env)"""
assert runner.count(old)==1;runner=runner.replace(old,new,1)
runner=runner.replace('physics_hz=4000,full_rate_QA=True','physics_hz=600,full_rate_QA=False,geometry_diagnostic_sample_hz=10')
runner=runner.replace("scope='development_diagnostic_execution',phase='plan_check'", "scope='fixed10_paired_'+plan['split'],phase='plan_check'")
runner=runner.replace("scope='Developer native integration; synchronized full learned observation+MPPI, excludes bridge/physics/storage'", "scope='Fixed10 paired'+plan['split']+'; synchronized full learned observation+MPPI, excludes bridge/physics/storage'")
runner=runner.replace("        call_log=(out/'public-policy-calls.jsonl').open('w')", "        torch.cuda.reset_peak_memory_stats()\n        call_log=(out/'public-policy-calls.jsonl').open('w')")
runner=runner.replace("            standalone_deployment_latency_claim=False))", "            peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(),peak_reserved_GPU_bytes=torch.cuda.max_memory_reserved(),\n            standalone_deployment_latency_claim=True,worker_PID=os.getpid(),physics_hz=600,geometry_diagnostic_hz=10))")
compile(runner,'fixed10-evaluation-runner.py','exec')
(H/'fixed10-evaluation-policy.py').write_text(policy,encoding='utf-8')
(H/'fixed10-evaluation-runner.py').write_text(runner,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 mkdir(s,N)
 for local,name in [('fixed10-evaluation-policy.py','diagnostic_policy.py'),('fixed10-evaluation-runner.py','run_diagnostic_native.py')]:s.put(str(H/local),N+'/'+name)
 code=r'''from pathlib import Path
import hashlib,json,shutil,time
R=Path(ROOT);D=Path(DEST);S=R/'M0-H5-success-priority-native-v1/package';C=R/'full-task-60substep-cohort-v3-io-recovery/worker0'
assert not (D/'PACKAGE_READY.json').exists()
pkg=D/'package';shutil.copytree(S,pkg)
for name in ['diagnostic_policy.py','run_diagnostic_native.py']:shutil.copy2(D/name,pkg/name)
shutil.copy2(R/'registered-variant-native-factory-v2/package/variant_inference_factory_v2.py',pkg/'variant_inference_factory_v2.py')
shutil.copy2(C/'static_native_properties_v1.py',pkg/'static_native_properties_v1.py')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','run_diagnostic_native.py','variant_inference_factory_v2.py','static_native_properties_v1.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((C/'plan.json').read_text())
plan.update(package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json')),development_source=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json')),
 policy=dict(path=str(pkg/'diagnostic_policy.py'),sha256=sha(pkg/'diagnostic_policy.py')),
 diagnostic_policy=dict(path=str(pkg/'diagnostic_policy.py'),sha256=sha(pkg/'diagnostic_policy.py')),
 executor_agreement_receipt=None,execution_scope='Fixed10 complete-task small-data learned-MPPI comparison',
 native_QA_execution=dict(physics_hz=600,control_rate_hz=10,geometry_diagnostic_hz=10,full_rate_QA_claimed=False),
 declared_robot_command_domain=dict(limits=dict(aperture_min_m=0.,aperture_max_m=.00095,
  command_height_above_support_min_m=0.,float32_command_guard_m=2e-8),
  scope='Declared real actuator0..950um domain; previous50.5um collection diagnostic lower bound is not a hardware limit'))
save(D/'BASE_PLAN.json',plan)
# Preserve the already frozen nominal literal resets; change only declared600Hz/camera bindings.
original=R/'formal-nominal-final-reset-catalogue-v1';catalogue=json.loads((original/'reset-catalogue.json').read_text())
catalogue['entries']=catalogue['entries'][:32]
save(D/'final-reset-catalogue.json',catalogue)
contract=json.loads((original/'reset-contract.json').read_text())
contract.update(schema='qawm-fixed10-nominal-final600Hz-reset-contract-v1',catalogue_file='final-reset-catalogue.json',
 catalogue_sha256=sha(D/'final-reset-catalogue.json'),camera_condition_sha256=plan['sensor_contract']['sha256'],
 physical_parent_full_condition_sha256=plan['full_native_condition_sha256'],physics_hz=600,
 counts=dict(final_closed_loop=32),checkpoint_fitting_seeds=[0],original_literal_catalogue_sha256=sha(original/'reset-catalogue.json'),
 outcomes_seen_before_freeze=False,task_endpoint_changed=False)
save(D/'final-reset-contract.json',contract)
import numpy as np
development=[]
for seed in [2026112101,2026112102]:
 rng=np.random.Generator(np.random.PCG64(seed));xy=rng.uniform(-15e-6,15e-6,2);hand=rng.uniform(-10e-6,10e-6,2);z=rng.uniform(250e-6,350e-6);ap=rng.uniform(120e-6,180e-6)
 development.append(dict(split='development',episode_seed=seed,reset_kwargs=dict(object_offset_xy_m=xy.tolist(),hand_offset_m=[*hand.tolist(),float(z)],aperture_m=float(ap))))
save(D/'development-reset-catalogue.json',dict(schema='qawm-fixed10-fresh-nominal-development-v1',entries=development))
dev=dict(contract,schema='qawm-fixed10-development600Hz-reset-contract-v1',catalogue_file='development-reset-catalogue.json',
 catalogue_sha256=sha(D/'development-reset-catalogue.json'),counts=dict(development=2))
save(D/'development-reset-contract.json',dev)
value=dict(root=str(D),package_sha256=sha(pkg/'source-manifest.json'),fixed_native600Hz=True,
 search=dict(H=5,K=16,I=1),paired_final_resets=32,paired_development_resets=2,
 learned_model_only_no_teacher_actions=True,full_M0_architecture_unchanged=True,epoch=time.time())
save(D/'PACKAGE_READY.json',value);print(json.dumps(value))
'''.replace('Path(ROOT)','Path('+repr(str(Path(N).parent).replace('\\','/'))+')').replace('Path(DEST)','Path('+repr(N)+')')
 v=json.loads(execute(c,'/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c '+shlex.quote(code),timeout=30))
 (H/'FIXED10_NATIVE_PACKAGE_READY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
finally:s.close();c.close()
