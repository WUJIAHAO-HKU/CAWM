"""Two placement tolerances on the same immutable Task2 execution.

Private diagnostics are read only after a committed episode. This evaluator
never supplies observations, rewards, actions, stopping or recovery decisions.
"""
from pathlib import Path
from dataclasses import asdict,replace
import hashlib,importlib.util,json,sys,time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def bind(path):
    return dict(path=str(path),sha256=sha(path))


def save(path,value):
    path=Path(path);temp=path.with_suffix('.pending')
    temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def endpoint_module(binding):
    path=Path(binding['path'])
    if sha(path)!=binding['sha256']:
        raise RuntimeError('Frozen endpoint implementation changed')
    name='_qawm_isolated_dual_xy_'+binding['sha256'][:16]
    if name not in sys.modules:
        if str(path.parent) not in sys.path:sys.path.insert(0,str(path.parent))
        spec=importlib.util.spec_from_file_location(name,path)
        module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module)
    return sys.modules[name]


def evaluate_attempt(job,seed,metric_contract):
    job=Path(job);directory=job/('seed'+str(seed));attempt_path=directory/'PAIRED_ATTEMPT.json'
    if not attempt_path.exists():
        return None
    plan_path=job/'plan.json';plan=read(plan_path);attempt=read(attempt_path)
    original_attempt=bind(attempt_path);plan_binding=bind(plan_path)
    target=directory/'ENDPOINT_XY5_XY10_PUBLIC_STOP_V126.json'
    if target.exists():
        cached=read(target)
        if cached['original_attempt']!=original_attempt or cached['original_plan']!=plan_binding or cached['metric_contract']!=metric_contract:
            raise RuntimeError('Immutable dual-threshold evaluation binding changed')
        return cached
    root=directory/'native'/str(seed)
    count=int(attempt.get('executed_controls',0))
    if count<0 or count>plan['endpoint_protocol']['decisions']:
        raise RuntimeError('Invalid actual executed control count')
    rows=[];files=[]
    for index in range(1,count+1):
        path=root/('private-control-%03d.json'%index)
        row=read(path)
        if int(row['step'])!=index:
            raise RuntimeError('Noncontiguous private endpoint rows')
        rows.append(row);files.append(bind(path))
    initial_path=root/'private-initial-diagnostic.json'
    initial=read(initial_path) if initial_path.exists() else None
    cfg_path=Path(plan['native_scene']['path'])/'scene-config.json'
    cfg=read(cfg_path)
    if cfg['object_shape']!='cube':
        raise RuntimeError('This amendment is for the cube task only')
    module=endpoint_module(plan['endpoint_evaluator'])
    original_protocol=module.CubeEndpointProtocol(**plan['endpoint_protocol'])
    p5=replace(original_protocol,xy_tolerance_m=5e-6,metric_version='cube-lift-place-v2-xy5um-secondary-v124')
    p10=replace(original_protocol,xy_tolerance_m=10e-6,metric_version='cube-lift-place-v2-xy10um-primary-v124')
    if initial is None:
        if count:
            raise RuntimeError('Missing private reset context')
        r5=dict(success=False,complete=False,reason='no_reset_or_control_rows',protocol=asdict(p5))
        r10=dict(success=False,complete=False,reason='no_reset_or_control_rows',protocol=asdict(p10))
        context=None
    else:
        # Exactly NativeBridge.reset/endpoint_context: goal is the declared
        # source plus task offset; lift source is the actual initial center.
        source=initial['reset_history']['declared_source_m']
        goal=[float(source[i])+float(cfg['target_offset_m'][i]) for i in range(3)]
        context=dict(goal_center_m=goal,source_center_m=initial['object_position_m'],cube_half_side_m=cfg['ball_radius_m'])
        termination=read(directory/'termination_record.json') if plan.get('public_completion_contract') else None
        extra=dict(termination=termination) if termination is not None else {}
        r5=module.evaluate_cube_episode(rows,protocol=p5,**extra,**context)
        r10=module.evaluate_cube_episode(rows,protocol=p10,**extra,**context)
    original_tolerance=float(original_protocol.xy_tolerance_m)
    if original_tolerance not in [5e-6,10e-6]:
        raise RuntimeError('Unexpected original endpoint tolerance')
    original_recomputed=r5 if original_tolerance==5e-6 else r10
    if bool(original_recomputed['success'])!=bool(attempt.get('success')):
        raise RuntimeError('Recomputed original endpoint does not match committed outcome')
    value=dict(schema='qawm-public-completion-dual-xy-endpoint-v126',epoch=time.time(),episode_seed=int(seed),
        original_attempt=original_attempt,original_plan=plan_binding,metric_contract=metric_contract,
        original_success=bool(attempt.get('success')),original_xy_tolerance_m=original_tolerance,
        original_outcome=attempt.get('outcome'),executed_controls=count,
        primary_xy10um=r10,secondary_xy5um=r5,
        same_trajectory_and_all_other_thresholds=True,original_files_or_outcomes_overwritten=False,
        reanalysis_after_user_authorized_tolerance_change=True,
        original_information_condition_and_checkpoint_retained=True,
        private_diagnostics_used_only_by_offline_evaluator=True,
        endpoint_implementation=plan['endpoint_evaluator'],context=context,
        source_config=bind(cfg_path),diagnostic_rows=files,
        scientific_execution_package=plan['package'],checkpoint=plan['checkpoint'],split=plan['split'])
    save(target,value)
    return value


def cpu_check(endpoint_binding,output):
    """Check the actual evaluator at the changed boundary and failure modes."""
    m=endpoint_module(endpoint_binding)
    def rows(xy):
        result=[]
        for step in range(300):
            lifted=step==0
            result.append(dict(object_position_m=[xy,0.,30e-6 if lifted else 0.],
                object_velocity_m_s=[0.,0.,0.],object_angular_velocity_rad_s=[0.,0.,0.],
                support_gap_m=30e-6 if lifted else 0.,tool_minimum_surface_gap_m=30e-6,
                finger_contact_counts=[0,0],finger_adhesion_forces_n=[0.,0.]))
        return result
    context=dict(goal_center_m=[0.,0.,0.],source_center_m=[0.,0.,0.],cube_half_side_m=25e-6)
    p5=m.CubeEndpointProtocol();p10=replace(p5,xy_tolerance_m=10e-6)
    run=lambda r,p:m.evaluate_cube_episode(r,protocol=p,**context)['success']
    checks=dict(eight_um_fails5_passes10=not run(rows(8e-6),p5) and run(rows(8e-6),p10),
        eleven_um_fails_both=not run(rows(11e-6),p5) and not run(rows(11e-6),p10),
        exact_ten_um_passes10=run(rows(10e-6),p10),
        incomplete_stays_failed=not run(rows(8e-6)[:-1],p10))
    r=rows(8e-6);r[-1]['finger_adhesion_forces_n']=[1e-9,0.]
    checks['persistent_attachment_stays_failed']=not run(r,p10)
    r=rows(8e-6);r[0]['object_position_m'][2]=0.
    checks['no_lift_stays_failed']=not run(r,p10)
    r=rows(8e-6);r[-1]['object_velocity_m_s']=[3e-6,0.,0.]
    checks['moving_object_stays_failed']=not run(r,p10)
    r=rows(8e-6);r[-1]['tool_minimum_surface_gap_m']=10e-6
    checks['insufficient_withdrawal_stays_failed']=not run(r,p10)
    r=rows(8e-6);r[-1]['object_position_m'][0]=4e-6
    checks['excessive_drift_stays_failed']=not run(r,p10)
    if not all(checks.values()):
        raise RuntimeError('Endpoint amendment check failed:'+repr(checks))
    value=dict(epoch=time.time(),checks=checks,endpoint_implementation=endpoint_binding,
        changed_only_xy_tolerance=True,all_other_protocol_fields_equal=replace(p10,xy_tolerance_m=p5.xy_tolerance_m)==p5,
        synthetic_evaluator_checks_only_not_task_results=True,SDK_or_GPU_started=False)
    save(output,value)
    return value
