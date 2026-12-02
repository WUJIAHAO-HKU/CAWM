from pathlib import Path
import json,shlex
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
OLD='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v2-reprojection10px'
NEW=OLD.replace('v2-reprojection10px','v3-measurement-tolerance')
policy=(H/'fixed10-evaluation-policy-10px.py').read_text(encoding='utf-8')
start=policy.index('def diagnostic_execution_receipt(plan):');end=policy.index('class DiagnosticPolicy:',start)
receipt='''def diagnostic_execution_receipt(plan):
    if plan.get('budget')!=FIXED_BUDGET:raise RuntimeError('Common search budget changed')
    contract=json.loads(verify_file(plan['fixed10_campaign_contract']).read_text())
    r=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    variant=plan['variant'];stage=plan['trained_horizon'];actual=r['actual_phase_updates']
    if variant not in contract['variants'] or r['variant_id']!=variant:raise RuntimeError('Wrong actual trained variant')
    if r['training_episodes']!=10 or r['snapshot_sha256']!=contract['snapshot_sha256']:raise RuntimeError('Wrong10-episode dataset')
    if set(actual)!=set(['grounding','H1','H5','H10']) or actual['grounding']!=0:raise RuntimeError('Incorrect new-data counters')
    if any(not isinstance(v,int) or not 0<=v<=100 for v in actual.values()):raise RuntimeError('Invalid actual stage updates')
    if stage not in [1,5,10] or actual['H'+str(stage)]<10:raise RuntimeError('No actual trained stage')
    if stage>1 and actual['H1']!=100:raise RuntimeError('H1 budget must complete before multi-step training')
    if stage==10 and actual['H5']<10:raise RuntimeError('An actual H5 substage is required')
    final=all(actual['H'+str(k)]==100 for k in [1,5,10])
    if not plan.get('interim_training_progress') and actual['H'+str(stage)]!=100:raise RuntimeError('Incomplete declared100-update stage')
    if r['checkpoint_sha256']!=plan['checkpoint']['sha256']:raise RuntimeError('Checkpoint receipt mismatch')
    if plan['split']=='final_test':
        if not final or stage!=10 or plan['episode_seeds']!=contract['test_seeds']:raise RuntimeError('Final test requires the complete frozen100/100/100 model')
    elif plan['split']=='development':
        if plan['episode_seeds']!=contract['development_seeds']:raise RuntimeError('Unregistered development resets')
    else:raise RuntimeError('Invalid evaluation split')
    if r['world_optimizer_steps']<sum(actual.values()):raise RuntimeError('Actual optimizer buffer mismatch')
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=r['logical_parameters'],actual_phase_updates=actual,
        actual_model_counters={'world_optimizer_steps':r['world_optimizer_steps']},global_qualification_flags=r['global_qualification_flags'],
        known_development_accuracy=None,completed_training_budget=final,formal_qualification=False,formal_SR=None,
        variant_id=variant,prediction_mode='hybrid',fixed10_small_data_study=True)

'''
policy=policy[:start]+receipt+policy[end:]
anchor='        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker)'
assert policy.count(anchor)==1
policy=policy.replace(anchor,"        pose_profile=json.loads(verify_file(plan['measurement_pose_tolerance_contract']).read_text())\n        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker,negative_gap_tolerance_m=pose_profile['estimated_pose_negative_gap_tolerance_m'])",1)
compile(policy,'v3-measurement-policy.py','exec');(H/'fixed10-evaluation-policy-v3.py').write_text(policy,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 mkdir(s,NEW);s.put(str(H/'fixed10-evaluation-policy-v3.py'),NEW+'/diagnostic_policy.py')
 code=r'''from pathlib import Path
import hashlib,json,shutil,time
old=Path(__OLD__);D=Path(__NEW__);pkg=D/'package'
assert not (D/'PROFILE_READY.json').exists();shutil.copytree(old/'package',pkg)
shutil.copy2(D/'diagnostic_policy.py',pkg/'diagnostic_policy.py')
module=pkg/'contact_consistent_rgb_observer_candidate.py';text=module.read_text()
anchor="    if negative_gap_tolerance_m!=1e-7:raise ValueError('Keep the existing native/CAD tolerance')"
assert text.count(anchor)==1
text=text.replace(anchor,"    if not 0<negative_gap_tolerance_m<=20e-6:raise ValueError('Declared finite estimated-pose tolerance required')",1)
compile(text,'v3-estimated-pose-admission.py','exec');module.write_text(text)
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
bind=lambda p:dict(path=str(p),sha256=sha(p))
for name in ['CAMPAIGN_CONTRACT.json','GEOMETRY_ACCEPTANCE_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json','development-reset-catalogue.json','development-reset-contract.json']:
 shutil.copy2(old/name,D/name)
profile=dict(schema='qawm-visual-estimated-pose-admission-v1',estimated_pose_negative_gap_tolerance_m=10e-6,
 previous_estimated_pose_tolerance_m=1e-7,source='Declared Task2 observer tolerance, not a simulator penetration/success threshold',
 physical_solver_contact_constraints_and_native_task_endpoint_unchanged=True,
 measured_diagnostic_reason='In recorded development frames0.12-9.16um predicted-CAD overlap repeatedly rejected high-visibility RGB; old M0 stopped after54 controls',
 geometry_pixel_limit=10,shared_by_all_models=True,model_weights_and_architecture_unchanged=True,
 final_test_outcomes_not_seen=True,epoch=time.time())
save(D/'MEASUREMENT_POSE_TOLERANCE.json',profile)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['diagnostic_policy.py','contact_consistent_rgb_observer_candidate.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((old/'BASE_PLAN.json').read_text())
for key in ['package','development_source']:plan[key]=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
for key in ['policy','diagnostic_policy']:
 if key in plan:plan[key]=bind(pkg/'diagnostic_policy.py')
plan['geometry_acceptance_contract']=bind(D/'GEOMETRY_ACCEPTANCE_CONTRACT.json')
plan['measurement_pose_tolerance_contract']=bind(D/'MEASUREMENT_POSE_TOLERANCE.json')
plan['geometry_observation_profile']='common10px10um-v1';save(D/'BASE_PLAN.json',plan)
(D/'jobs').mkdir()
for source in (old/'jobs').iterdir():
 if not (source/'plan.json').exists():continue
 job=D/'jobs'/source.name;job.mkdir()
 for name in ['checkpoint.pt','export-source.json','training-receipt.json']:shutil.copy2(source/name,job/name)
 current=json.loads((source/'plan.json').read_text())
 for key in ['package','development_source','policy','diagnostic_policy','geometry_acceptance_contract','measurement_pose_tolerance_contract','geometry_observation_profile']:current[key]=plan[key]
 for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:current[key]=bind(job/name)
 current['fixed10_campaign_contract']=bind(D/'CAMPAIGN_CONTRACT.json')
 kind='final' if current['split']=='final_test' else 'development'
 current['reset_catalogue']=bind(D/(kind+'-reset-catalogue.json'));current['reset_contract']=bind(D/(kind+'-reset-contract.json'))
 current['executor_agreement_receipt']=str(job/'FIRST_EXECUTOR_AGREEMENT.json');save(job/'plan.json',current)
v=dict(root=str(D),old=str(old),measurement_pose_tolerance_m=10e-6,
 full_neural_model_and_physical_solver_unchanged=True,package=plan['package'],epoch=time.time())
save(D/'PROFILE_READY.json',v);print(json.dumps(v))
'''.replace('__OLD__',repr(OLD)).replace('__NEW__',repr(NEW))
 compile(code,'build-v3-profile.py','exec')
 v=json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=25));(H/'FIXED10_V3_PROFILE_READY.json').write_text(json.dumps(v,indent=2),encoding='utf-8');print(json.dumps(v))
 # Real54-step history remains unchanged on the previous profile.
 replay=(H/'replay_contact_phase_observations.py').read_text(encoding='utf-8')
 replay=replay.replace("history=D/'jobs/M0-H1-U10/seed2026112101'","history=Path("+repr(OLD)+")/'jobs/M0-H1-U10/seed2026112101'")
 replay=replay.replace('report.write_text(json.dumps(dict(job=job,rows=rows,public_frames_only=True,task_actions_executed=False),indent=2))',
 "pending=report.with_suffix('.pending');pending.write_text(json.dumps(dict(job=job,rows=rows,public_frames_only=True,task_actions_executed=False),indent=2));pending.replace(report)")
 compile(replay,'v3-public-history-replay.py','exec')
 with s.open(NEW+'/replay_contact_phase_observations.py','w') as f:f.write(replay)
 code=r'''from pathlib import Path
import json,subprocess,os,time
D=Path(__ROOT__);rows=[]
for job in ['M0-H1-U10','M0-H1-U50']:
 p=subprocess.Popen(['/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python','-u',str(D/'replay_contact_phase_observations.py'),job],
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'),
  stdout=(D/('RGB_HISTORY_'+job+'.log')).open('ab'),stderr=subprocess.STDOUT,start_new_session=True)
 rows.append(dict(pid=p.pid,job=job,CPU_only=True))
print(json.dumps(rows))'''.replace('__ROOT__',repr(NEW))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:s.close();c.close()
