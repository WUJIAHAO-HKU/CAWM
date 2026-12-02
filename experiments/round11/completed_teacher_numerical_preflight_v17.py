"""Calibrate predictor integration on the actual complete teacher under a lease.

All constraints/iterations are retained; failed coarse controls retry the full
fine solver. This freezes development settings before its first native action.
It does not qualify formal SR, change training, or reuse intermediate weights.
"""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,signal,subprocess,time
HERE=Path(__file__).resolve().parent;R=HERE.parent
OUT=R/'matched-M0-native-v17';D=R/'complete-teacher-numerical-v17'
TEMPLATE=R/'adaptive-predictor-H5-complete-v3-extended'
PY=os.environ['QAWM_NATIVE_PYTHON']
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,v):
    p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)
state=dict(phase='prepare_actual_teacher_numeric_inputs',pid=os.getpid(),formal_SR=None)
def status(**v):state.update(v,epoch=time.time());save(OUT/'NUMERICAL_PREFLIGHT.json',state)
child=None
def interrupted(*_):raise KeyboardInterrupt('Owned complete-teacher numeric preflight interrupted')
signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGALRM,interrupted);signal.alarm(6*3600)
status()
try:
    plan=read(OUT/'plan.json');receipt=read(plan['frozen_training_receipt']['path'])
    assert receipt['training_complete'] and receipt['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=100)
    assert sha(plan['checkpoint']['path'])==receipt['checkpoint_sha256']
    if D.exists():raise RuntimeError('Preserve existing actual-teacher calibration')
    D.mkdir();manifest=read(TEMPLATE/'SOURCE_MANIFEST.json')
    for name,digest in manifest['files'].items():
        assert Path(name).name==name and sha(TEMPLATE/name)==digest,name
        shutil.copy2(TEMPLATE/name,D/name)
    shutil.copy2(TEMPLATE/'SOURCE_MANIFEST.json',D/'SOURCE_MANIFEST.json')
    # Numerical resolution uses the same support-consistent neural RGB and
    # known-plane image fit. The calibration batch has3 TRAIN windows; native
    # sequential RGB tracking remains an explicit deployment-only amendment.
    for name in ['support_consistent_rgb_geometry_v1.py', 'pixel_likelihood_goal_plane_candidate.py', 'temporal_rgb_keypoint_candidate.py', 'batched_temporal_rgb_keypoint_candidate.py', 'contact_consistent_rgb_observer_v5.py', 'matched_contact_observer_install.py', 'visual_task_potential_v1.py']:
        shutil.copy2(HERE/name,D/name)
    worker=D/'evaluate_predictor_substep_candidates.py'
    from native_implementation_patch_v17 import calibration_source
    text=calibration_source(worker.read_text())
    compile(text,str(worker),'exec');worker.write_text(text)
    manifest['parent_original_template_manifest_sha256']=sha(TEMPLATE/'SOURCE_MANIFEST.json')
    for name in ['support_consistent_rgb_geometry_v1.py', 'pixel_likelihood_goal_plane_candidate.py', 'temporal_rgb_keypoint_candidate.py', 'batched_temporal_rgb_keypoint_candidate.py', 'contact_consistent_rgb_observer_v5.py', 'matched_contact_observer_install.py', 'visual_task_potential_v1.py',worker.name]:manifest['files'][name]=sha(D/name)
    manifest['calibration_observer']='Matched batched temporal RGB, pixel-space goal fit, known-support consistency and tool-CAD rejection, with full executed-action physical prior'
    save(D/'SOURCE_MANIFEST.json',manifest)

    for name in ['dataset-manifest.json','labels-manifest.json']:shutil.copy2(TEMPLATE/name,D/name)
    (D/'data').symlink_to(TEMPLATE/'data',target_is_directory=True)
    os.link(plan['checkpoint']['path'],D/'checkpoint.pt')
    save(D/'calibration-plan.json',plan)
    binding=read(TEMPLATE/'BINDINGS.json')
    for key,value in binding['inputs'].items():
        path=value['path']
        if path.startswith(str(TEMPLATE)+'/'):path=str(D)+path[len(str(TEMPLATE)):]
        if key=='plan':path=str(D/'calibration-plan.json')
        if key=='model_source':path=str(Path(plan['model_source']['path'])/'source-manifest.json')
        if key=='runtime':path=str(Path(plan['runtime']['path'])/'source-manifest.json')
        if key=='framework':path=str(Path(plan['framework']['path'])/'source-manifest.json')
        if key=='normal_graph_source':path=plan['normal_projection_graph_source']['manifest']['path']
        value.update(path=path,sha256=sha(path))
        if key=='checkpoint.pt':value['source']='Actual completed teacher; world optimizer updates=300'
    binding['normal_graph_source']=plan['normal_projection_graph_source']['path']
    binding['actual_complete_teacher_counts']=receipt['phase_updates']
    binding['scope']='Actual complete teacher fixed TRAIN-only numerical calibration; no native actions'
    save(D/'BINDINGS.json',binding)
    # The same script/helpers and fixed three TRAIN windows are reused, while
    # the checkpoint and full source/runtime bindings name this actual teacher.
    from quiesce_native_CPU_training import quiesce
    save(OUT/'CPU_QUIESCENCE.json',quiesce(R))
    with Path(plan['native_queue_lock']).open('a+') as lease:
        deadline=time.time()+4*3600
        while time.time()<deadline:
            try:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
                if not apps.strip():break
                fcntl.flock(lease,fcntl.LOCK_UN)
            except BlockingIOError:pass
            status(phase='awaiting_actual_native_GPU_idle_for_complete_teacher_calibration');time.sleep(10)
        else:raise TimeoutError('Native calibration GPU wait expired')
        child=subprocess.Popen([PY,'-u',str(D/'evaluate_predictor_substep_candidates.py')],
            env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'),stdout=(D/'evaluation.log').open('ab'),stderr=subprocess.STDOUT)
        status(phase='actual_complete_teacher_numerical_calibration_running',worker_pid=child.pid,
            checkpoint=plan['checkpoint'],actual_teacher_updates=receipt['phase_updates'])
        try:rc=child.wait(timeout=1800)
        except BaseException:
            child.terminate()
            try:child.wait(timeout=30)
            except subprocess.TimeoutExpired:child.kill();child.wait()
            raise
        deadline=time.time()+120
        while time.time()<deadline:
            if not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():break
            time.sleep(2)
        else:raise RuntimeError('Numerical calibration CUDA teardown pending')
    result=read(D/'status.json') if (D/'status.json').exists() else {}
    eligible=[]
    if not rc and result.get('phase')=='complete' and result['results'][0].get('all_fifteen_predicted_steps_valid'):
        eligible=[row for row in result['results'][1:] if row.get('prediction_resolution_criteria_passed')]
    if eligible:
        selected=min(eligible,key=lambda row:row['forecast_wall_s_including_shape_checks'])
        package=Path(plan['package']['path']);policy=package/'diagnostic_policy.py'
        for name in ['predictor_substep_candidate.py','adaptive_predictor_substep_candidate.py']:shutil.copy2(D/name,package/name)
        text=policy.read_text();anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)';assert text.count(anchor)==1
        text=text.replace(anchor,'        from adaptive_predictor_substep_candidate import install as adaptive_numerics\n'
            "        self._adaptive_integration=adaptive_numerics(self.model.physics,plan['numerical_development']['selected_coarse_substep_s'])\n"+anchor,1)
        anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
        text=text.replace(anchor,"        record['adaptive_integration']=__import__('copy').deepcopy(self._adaptive_integration)\n"+anchor,1)
        compile(text,str(policy),'exec');policy.write_text(text)
        m=read(package/'source-manifest.json')
        for name in [policy.name,'predictor_substep_candidate.py','adaptive_predictor_substep_candidate.py']:m['files'][name]=sha(package/name)
        save(package/'source-manifest.json',m)
        for key in ['package','development_source']:plan[key]=dict(path=str(package),sha256=sha(package/'source-manifest.json'))
        plan['diagnostic_execution_receipt']=bind(policy)
        plan['numerical_development']=dict(selected_coarse_substep_s=selected['near_substep_s'],fine_fallback_s=.0005,
            actual_complete_teacher_calibration=bind(D/'status.json'),candidate=selected,training_or_QAT_backend_changed=False,
            scope='Actual completed teacher DEVELOPMENT numeric integration; independent matched tests remain separate')
        decision='actual_complete_teacher_coarse_predictor_qualified'
    else:
        decision='original_fine_predictor_retained_no_actual_teacher_coarse_candidate_qualified'
        plan['numerical_development_calibration_failure_retained']=dict(returncode=rc,status=result,
            original_predictor_unchanged=True,no_coarse_validity_or_result_fabricated=True)
    plan['numerical_preflight_required']=False;plan['numerical_preflight_completed']=True
    save(OUT/'pre-numerical-plan.json',read(D/'calibration-plan.json'));save(OUT/'plan.json',plan)
    save(OUT/'READY.json',dict(phase='actual_complete_teacher_native_ready_after_numerical_calibration',plan_sha256=sha(OUT/'plan.json'),
        actual_training_required=receipt['phase_updates'],full_architecture=True,decision=decision,formal_SR=None))
    status(phase=decision,formal_SR=None,actual_teacher_updates=receipt['phase_updates'],plan_sha256=sha(OUT/'plan.json'))
finally:
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=30)
        except subprocess.TimeoutExpired:child.kill();child.wait()
