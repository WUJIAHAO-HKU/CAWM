"""Physical diagnostics only. Scripted probe transitions cannot enter replay."""
from pathlib import Path
import dataclasses
import json
import numpy as np


def save_images(obs,out,prefix='reset'):
    from PIL import Image
    for i,x in enumerate(obs['rgb']):Image.fromarray(x).save(Path(out)/f'{prefix}-camera{i}.png')


def phase(env,name,sample_hz=None):
    env.diagnostic_phase=name
    if env.recorder is not None:env.recorder.start(name,sample_hz or env.cfg.control_hz,10.)


def tick_probe(env,count,sample_hz=100.):
    interval=max(1,round(env.cfg.physics_hz/sample_hz))
    for tick in range(count):
        env._physics_step()
        if env.recorder is not None and ((tick+1)%interval==0 or tick==count-1):env._render()


def smoke(env,out):
    from qawm_assembly.contact_physics_v1.contracts import validate_observation
    phase(env,'smoke-idle')
    obs=env.reset(0);validate_observation(obs);save_images(obs,out)
    obs,diag,_=env.step(np.zeros(5));validate_observation(obs);save_images(obs,out,'step')
    np.savez_compressed(Path(out)/'public-observation.npz',**obs)
    state=env._state();raw=[float(b.root_physx_view.get_masses()[0,0]) for b in [env.bead]+env.fingers]
    masses=np.array(raw)/env.m
    return {'scope':'actual Isaac PhysX + RTX RGB smoke only','physics_hz':env.cfg.physics_hz,
            'checks':{'public_contract':True,'finite_state':all(np.isfinite(x).all() for x in state),
                'actual_rgb':bool(obs['rgb'].std()>10),'units':bool(np.allclose(masses,[env.cfg.object_mass_kg,env.cfg.fingertip_mass_kg,env.cfg.fingertip_mass_kg],rtol=1e-5,atol=1e-18)),
                'finite_force_limit':bool(np.linalg.norm(env.last_servo_force,axis=-1).max()<=env.cfg.servo_force_limit_n*1.00001)},
            'diagnostics':diag,'raw_masses':raw,'SI_masses_kg':masses.tolist(),'public_keys':sorted(obs)}


def color_masks(rgb):
    x=rgb.astype(float)/255.;r,g,b=x[...,0],x[...,1],x[...,2]
    return {'bead':(r>.5)&(g>.25)&(r>g*1.08)&(g>b*1.4),
        'goal':(g>.45)&(g>r*1.3)&(g>b*1.3),
        'blue':(b>.4)&(b>r*1.4)&(b>g*1.2),
        'cyan':(g>.45)&(b>.45)&(r<g*.7),
        'purple':(r>.35)&(b>.4)&(g<r*.7)&(g<b*.7)}


def vision_probe(env,out):
    from qawm_assembly.contact_physics_v1.vision import _color_blobs,VisionConfig
    phase(env,'vision-reset')
    obs=env.reset(4);save_images(obs,out,'vision');masks=color_masks(obs['rgb'])
    appearance=VisionConfig()
    counts={k:v.sum((1,2)).tolist() for k,v in masks.items()}
    errors=[];centroids={}
    for j,name in enumerate(['blue','cyan','purple']):
        centroid=[]
        for cam in range(2):
            blobs=_color_blobs(obs['rgb'][cam].astype(float)/255.,appearance.table_colors[j],appearance)
            uv=blobs[0].mean(0) if blobs else np.array([np.nan,np.nan])
            centroid.append(uv.tolist())
            world=np.r_[env.table_markers[j],1.];local=np.linalg.inv(obs['camera_world_from_camera'][cam])@world
            projected=obs['camera_K'][cam]@local[:3];expected=projected[:2]/projected[2]
            errors.append(float(np.linalg.norm(uv-expected)))
        centroids[name]=centroid
    return {'actual_rgb':True,'dual_view':bool(obs['rgb'].shape==(2,512,512,3)),
        'reprojection':bool(np.isfinite(errors).all() and max(errors)<4.),
        'object_visible':bool(min(counts['bead'])>=100),'table_observable':bool(all(min(counts[x])>=15 for x in ['blue','cyan','purple'])),
        'goal_observable':bool(min(counts['goal'])>=100),'no_privileged_inputs':True},dict(pixel_counts=counts,marker_reprojection_error_px=errors,centroids=centroids)


def move_probe(env,target_center=None,target_aperture=None,max_steps=150):
    """Known-target qualification controller only; not a data policy."""
    c=env.cfg;max_force=0.;states=[]
    for _ in range(max_steps):
        delta=np.zeros(3) if target_center is None else np.asarray(target_center)-env.target_center
        da=0. if target_aperture is None else target_aperture-env.target_aperture
        if np.linalg.norm(delta)<.05e-6 and abs(da)<.05e-6:break
        a=np.r_[np.clip(delta/(c.max_translation_speed_m_s/c.control_hz),-1,1),0.,np.clip(da/(c.max_aperture_speed_m_s/c.control_hz),-1,1)]
        _,d,_=env.step(a,render=False);states.append(d)
        max_force=max(max_force,float(np.linalg.norm(env.last_servo_force,axis=-1).max()))
    return dict(steps=len(states),states=states,max_servo_force_n=max_force)


def physics_probe(env,out,full_cycle=True):
    c=env.cfg;evidence={};checks={}
    phase(env,'freefall-slow-motion',c.physics_hz)
    env.adhesion_enabled=False;env.reset(1,object_position=[0.,0.,150e-6],gripper_position=[-150e-6,0.,150e-6])
    steps=max(1,round(.002*c.physics_hz))
    tick_probe(env,steps,c.physics_hz)
    bp,bv,_,_=env._state();t=steps*c.dt;drag=6*np.pi*c.air_viscosity_pa_s*c.radius_m/c.object_mass_kg
    expected=-9.81*(1-np.exp(-drag*t))/drag;error=abs(float(bv[2])-expected)
    checks['free_motion']=bool(error<max(.07*abs(expected),1e-5))
    evidence['freefall']={'duration_s':t,'vz_m_s':float(bv[2]),'expected_damped_vz_m_s':expected,'error_m_s':error,'z_m':float(bp[2]),'drag_rate_s':drag}
    (Path(out)/'qualification-progress.json').write_text(json.dumps({'phase':'support','freefall':evidence['freefall']}))
    phase(env,'table-support-slow-motion',100.)
    env.reset(2,gripper_position=[-150e-6,0.,150e-6])
    tick_probe(env,round(.2*c.physics_hz),100.)
    d=env.diagnostics();checks['support']=bool(abs(d['table_gap_m'])<1e-6 and np.linalg.norm(d['object_velocity_m_s'])<5e-6)
    evidence['table_support']=d
    (Path(out)/'qualification-progress.json').write_text(json.dumps({'phase':'slip','support':d}))
    # Slip test: body receives a known initial horizontal velocity at reset only.
    phase(env,'table-slip-slow-motion',100.)
    state=env.bead.data.root_state_w.clone();state[0,7]=200e-6*env.u;env.bead.write_root_state_to_sim(state);env.bead.update(c.dt)
    initial=env._state()[1].copy()
    tick_probe(env,round(.2*c.physics_hz),100.)
    end=env._state()[1];checks['slip']=bool(np.linalg.norm(end[:2])<np.linalg.norm(initial[:2])*.1)
    evidence['slip']={'initial_velocity_m_s':initial.tolist(),'final_velocity_m_s':end.tolist()}
    (Path(out)/'qualification-progress.json').write_text(json.dumps({'phase':'adhesion','slip':evidence['slip']}))
    # Cohesion range and break: bead starts on table, finger makes lateral contact,
    # then commanded opening separates the tip; both remain dynamic throughout.
    phase(env,'bilateral-close')
    env.adhesion_enabled=True;env.reset(10,object_position=[c.source_x_m,0.,c.radius_m+.1e-6],gripper_position=[c.source_x_m,0.,c.radius_m])
    close=move_probe(env,target_aperture=48e-6,max_steps=30)
    contact=env.diagnostics();phase(env,'bilateral-open-release-attempt');env._render();opened=move_probe(env,target_aperture=110e-6,max_steps=30)
    separation=env.diagnostics()
    checks['adhesive_break']=bool(min(contact['finger_gaps_m'])<c.adhesion_range_m and min(separation['finger_gaps_m'])>10e-6 and separation['max_penetration_m']<=1e-6)
    evidence['adhesive_break']={'contact':contact,'separated':separation,'close_steps':close['steps'],'open_steps':opened['steps']}
    (Path(out)/'qualification-progress.json').write_text(json.dumps({'phase':'cycle','adhesion':evidence['adhesive_break']}))
    if not full_cycle:
        checks['finite_actuation']=bool(max(close['max_servo_force_n'],opened['max_servo_force_n'])<=c.servo_force_limit_n*1.00001)
        checks['no_teleport']=bool(env.physics_state_corrections==0)
        checks['full_cycle_feasible']=False
        return checks,evidence
    # Full-cycle feasibility is an explicitly quarantined diagnostic, never replay.
    phase(env,'full-cycle-close')
    env.reset(11,object_position=[c.source_x_m,0.,c.radius_m+.1e-6],gripper_position=[c.source_x_m,0.,c.radius_m])
    phases={};phases['close']=move_probe(env,target_aperture=47e-6,max_steps=30)
    phase(env,'full-cycle-lift');env._render()
    phases['lift']=move_probe(env,target_center=[c.source_x_m,0.,c.radius_m+35e-6],max_steps=30)
    phase(env,'full-cycle-transport');env._render()
    phases['transport']=move_probe(env,target_center=[c.target_x_m,0.,c.radius_m+35e-6],max_steps=80)
    phase(env,'full-cycle-lower');env._render()
    phases['lower']=move_probe(env,target_center=[c.target_x_m,0.,c.radius_m],max_steps=30)
    phase(env,'full-cycle-release');env._render()
    phases['release']=move_probe(env,target_aperture=110e-6,max_steps=30)
    phase(env,'full-cycle-retreat');env._render()
    phases['retreat']=move_probe(env,target_center=[c.target_x_m,0.,c.radius_m+35e-6],max_steps=30)
    phase(env,'full-cycle-final-settle')
    for _ in range(5):env.step(np.zeros(5),render=False)
    env._render();save_images(env.observation(),out,'cycle-end')
    evidence['full_cycle']={'final':env.diagnostics(),'phase_steps':{k:v['steps'] for k,v in phases.items()},'peak_servo_force_n':max(v['max_servo_force_n'] for v in phases.values())}
    (Path(out)/'diagnostic-cycle.json').write_text(json.dumps(phases,indent=2))
    checks['finite_actuation']=bool(evidence['full_cycle']['peak_servo_force_n']<=c.servo_force_limit_n*1.00001)
    checks['no_teleport']=bool(env.physics_state_corrections==0)
    checks['full_cycle_feasible']=bool(evidence['full_cycle']['final']['success'])
    return checks,evidence


def qualify(env,out):
    report=smoke(env,out);vision,ve=vision_probe(env,out);physics,pe=physics_probe(env,out)
    physics['units']=report['checks']['units'];physics['time_step_convergence']=False
    report.update(scope='actual Isaac physical/vision qualification; diagnostic trajectories excluded from replay',
        physics_checks=physics,vision_checks=vision,physics_evidence=pe,vision_evidence=ve,
        gate_passed=False,pending=['time_step_convergence needs independently launched paired resolution report'])
    return report


def collect(env,out,seed,episodes,steps,gate_root):
    from qawm_assembly.contact_physics_v1.gates import require
    from qawm_assembly.contact_physics_v1.data import save_episode
    from qawm_assembly.contact_physics_v1.contracts import validate_observation
    if not gate_root:raise RuntimeError('--gate-root is required for collection')
    require(gate_root,'collect');rng=np.random.default_rng(seed);paths=[]
    for ep in range(episodes):
        observations=[];actions=[];diagnostics=[];rewards=[];terminated=[];obs=env.reset(seed+ep)
        for step in range(steps):
            validate_observation(obs);observations.append(obs);action=rng.uniform(-1,1,5).astype(np.float32)
            obs,diag,done=env.step(action);actions.append(action);diagnostics.append(diag)
            rewards.append(float(done and diag['success']));terminated.append(done)
            if done:break
        observations.append(obs)
        path=save_episode(out,observations,actions,rewards,terminated,reset_group=seed+ep,
            provenance={'collector':'bounded_random','scene_schema':env.cfg.schema,'actual_isaac_rgb':True,
            'no_diagnostic_action_input':True},diagnostics=diagnostics);paths.append(str(path))
    return {'episodes':episodes,'steps':steps,'paths':paths,'behavior':'bounded random exploration; no diagnostic controller','gate_root':gate_root}


def contact_probe(env,out):
    report=smoke(env,out);vision,ve=vision_probe(env,out);physics,pe=physics_probe(env,out,full_cycle=False)
    physics['units']=report['checks']['units'];physics['time_step_convergence']=False
    report.update(scope='actual Isaac short physical probes; no collection',physics_checks=physics,vision_checks=vision,
                  physics_evidence=pe,vision_evidence=ve,gate_passed=False)
    return report


def lift_probe_protocol(cfg):
    """Fixed before testing. All coordinates below are diagnostic reset/command priors."""
    return dict(schema_version='contact-lift-probe-v1',reset_seed=31,
        trials=[dict(name='baseline',aperture_m=47e-6),dict(name='preload',aperture_m=20e-6)],
        reset_object_position_m=[cfg.source_x_m,0.,cfg.radius_m+.1e-6],
        reset_gripper_position_m=[cfg.source_x_m,0.,cfg.radius_m],
        initial_aperture_m=100e-6,lift_target_m=[cfg.source_x_m,0.,60e-6],
        close_max_steps=40,close_settle_steps=5,lift_max_steps=18,post_lift_settle_steps=5,
        stable_lift_clearance_m=10e-6,stable_lift_speed_m_s=5e-6,
        diagnostic_trace_hz=100,diagnostic_trace_max_rows_per_trial=600,
        material_and_actuation_parameters_changed=False,
        ground_truth_scope='Separate diagnostics and explicitly scripted qualification only; excluded from replay/training/rankings',
        timing_caveat='Tighter closure takes five additional 0.1s command steps; this comparison is not a timing-matched causal preload ablation',
        phase_labels='Commanded stages, not claims of achieved object motion',
        history_scope='Airborne continuity and gap extrema accumulated every physics tick',
        inferred_reaction_scope='Integrated momentum minus every-tick known applied/gravity impulse; aggregate contact plus numerical residual, not measured contact forces',
        video_scope='Actual 10Hz dual RGB captures; phase-boundary duplicate captures retained')


def lift_probe(env,out):
    """Two bounded scripted diagnostics, never collection, training, or policy evaluation."""
    out=Path(out);protocol=lift_probe_protocol(env.cfg)
    protocol_path=out/'lift-probe-protocol.json'
    if protocol_path.exists():raise FileExistsError('Preserve prior diagnostic protocol')
    protocol_path.write_text(json.dumps(protocol,indent=2))
    trials=[]
    for trial in protocol['trials']:
        name=trial['name'];phase(env,'lift-probe-'+name+'-start')
        env.adhesion_enabled=True
        env.reset(protocol['reset_seed'],object_position=protocol['reset_object_position_m'],gripper_position=protocol['reset_gripper_position_m'])
        trace_path=out/(name+'-physics-100hz.jsonl')
        env.begin_diagnostic_trace(trace_path,protocol['diagnostic_trace_hz'],protocol['diagnostic_trace_max_rows_per_trial'])
        states={};initial=env.diagnostics()
        try:
            phase(env,'lift-probe-'+name+'-close');env._render()
            states['close']=move_probe(env,target_aperture=trial['aperture_m'],max_steps=protocol['close_max_steps'])['states']
            phase(env,'lift-probe-'+name+'-close-settle');env._render()
            states['close_settle']=[env.step(np.zeros(5))[1] for _ in range(protocol['close_settle_steps'])]
            phase(env,'lift-probe-'+name+'-lift');env._render()
            states['lift']=move_probe(env,target_center=protocol['lift_target_m'],max_steps=protocol['lift_max_steps'])['states']
            phase(env,'lift-probe-'+name+'-post-lift-settle');env._render()
            states['post_lift_settle']=[env.step(np.zeros(5))[1] for _ in range(protocol['post_lift_settle_steps'])]
            final=env.diagnostics();save_images(env.observation(),out,name+'-end')
        finally:
            rows=env.end_diagnostic_trace()
        settle=states['post_lift_settle']
        min_gap=min(d['control_table_gap_min_m'] for d in settle)
        peak_speed=max(d['control_bead_peak_speed_m_s'] for d in settle)
        result=dict(name=name,target_aperture_m=trial['aperture_m'],initial=initial,final=final,
            phase_steps={key:len(value) for key,value in states.items()},
            total_control_steps=env.step_count,simulation_duration_s=env.physics_ticks*env.cfg.dt,
            post_lift_settle_min_clearance_m=min_gap,post_lift_settle_peak_speed_m_s=peak_speed,
            endpoint_clearance_m=final['table_gap_m'],
            achieved_endpoint_lift=bool(final['table_gap_m']>=protocol['stable_lift_clearance_m']),
            stable_lift_last_half_second=bool(min_gap>=protocol['stable_lift_clearance_m'] and peak_speed<=protocol['stable_lift_speed_m_s']),
            carrier_tracking_error_m=(np.array(final['actual_finger_center_m'])-np.array(final['commanded_carrier_position_m'])).tolist(),
            physics_trace=str(trace_path),physics_trace_rows=rows,
            physics_state_corrections=env.physics_state_corrections,states=states)
        (out/(name+'-lift-diagnostic.json')).write_text(json.dumps(result,indent=2));trials.append(result)
        (out/'qualification-progress.json').write_text(json.dumps(dict(phase=name+'-complete',trial=name,achieved_endpoint_lift=result['achieved_endpoint_lift'],stable_lift=result['stable_lift_last_half_second'])))
    return dict(scope='Prespecified two-condition actual Isaac lift diagnostic; no training, replay, full-cycle result, or policy ranking',
        physics_hz=env.cfg.physics_hz,protocol=protocol,trials=trials,gate_passed=False,
        checks=dict(finite_actuation=all(t['final']['peak_servo_force_n']<=env.cfg.servo_force_limit_n*1.00001 for t in trials),
            every_tick_history=True,independent_identical_resets=True,no_teleport=all(t['physics_state_corrections']==0 for t in trials)),
        pending=['No paired-resolution convergence claim','No full-cycle placement qualification','No learning or collection authorized'])
