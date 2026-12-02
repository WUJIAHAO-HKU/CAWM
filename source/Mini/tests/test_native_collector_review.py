"""CPU-only collector boundary regressions; no Isaac launch, truth labels or GPU."""
import ast
from dataclasses import fields
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from contact_physics_v1 import exploration_curricula as ec
from contact_physics_v1 import operating_envelope as oe
from contact_physics_v1 import collection_io as io
from contact_physics_v1.native_model.contracts import PublicObservation
from contact_physics_v1.effective_physics import effective_settings_sha256


@pytest.mark.parametrize('raw,expected',[(None,[]),([],[]),([[None],[1e-7],[-2e-8]],[1e-7,-2e-8]),([1e-7,None],[1e-7])])
def test_native_separation_shapes(raw,expected):
    assert ec.finite_separations(raw)==expected


@pytest.mark.parametrize('value',[float('nan'),float('inf'),-float('inf')])
def test_native_nonfinite_rejected(value):
    with pytest.raises(ValueError):ec.finite_separations([[value]])


def test_wide_reset_preserves_legacy_rng():
    rng=np.random.default_rng(723);actual=ec.sample_reset(rng)
    legacy=np.random.default_rng(723)
    expected=np.r_[legacy.uniform(-15e-6,15e-6,2),legacy.uniform(10e-6,70e-6)]
    np.testing.assert_array_equal(actual['hand_offset_m'],expected)
    assert actual['aperture_m']==legacy.uniform(80e-6,140e-6)
    np.testing.assert_array_equal(actual['object_offset_xy_m'],legacy.uniform(-25e-6,25e-6,2))
    assert rng.random()==legacy.random()


def test_near_reset_is_ungrasped_declared_interval():
    rng=np.random.default_rng(153)
    for _ in range(200):
        r=ec.sample_reset(rng,'near-contact-v1');x,y,z=r['hand_offset_m']*1e6
        assert -2<=x<=2 and -.2<=y<=.2 and 0<=z<=2
        assert 54.5e-6<=r['aperture_m']<=58e-6
        assert np.abs(r['object_offset_xy_m']).max()<=5e-6
        # Empirical declared touch aperture 52.508729um; Y is the pinch direction.
        assert (r['aperture_m']-oe.APERTURE_FLOOR_M)/2-abs(r['hand_offset_m'][1])>0


def test_initial_triangle_box_clear_and_intersection():
    vertices=np.array([[-1,-1,-1],[-1,-1,1],[-1,1,-1],[-1,1,1],[1,-1,-1],[1,-1,1],[1,1,-1],[1,1,1]],dtype=float)
    faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    triangles=vertices[faces]*.5+np.array([3,0,0])
    assert ec.triangle_box_audit(triangles,1.)['clear']
    assert not ec.triangle_box_audit(triangles-np.array([2,0,0]),1.)['clear']
    assert not ec.triangle_box_audit(vertices[faces]*2,1.)['clear']


def test_projection_uses_public_command_only():
    cfg=SimpleNamespace(max_translation_speed_m_s=30e-6,max_aperture_speed_m_s=100e-6,control_hz=10)
    plane=330e-6;z=oe.metadata(plane)['command_z_min_m'];requested=np.array([.2,-.3,-1.,.7,-1.])
    result=oe.project_action(requested,[0.,0.,z],oe.APERTURE_FLOOR_M,cfg,plane)
    np.testing.assert_array_equal(result[[0,1,3]],requested[[0,1,3]])
    np.testing.assert_array_equal(result[[2,4]],[0.,0.])
    assert oe.metadata(plane)==oe.metadata(plane)
    assert 'object' not in oe.project_action.__code__.co_varnames
    with pytest.raises(RuntimeError):oe.project_action(requested,[0,0,z-1e-6],oe.APERTURE_FLOOR_M,cfg,plane)


def test_projection_bounds_both_aperture_limits():
    cfg=SimpleNamespace(max_translation_speed_m_s=30e-6,max_aperture_speed_m_s=100e-6,control_hz=10)
    plane=330e-6;z=oe.metadata(plane)['command_z_min_m']+2e-6
    for opening in [oe.APERTURE_FLOOR_M,55e-6,oe.APERTURE_CEILING_M]:
        for direction in [-1.,1.]:
            a=oe.project_action([0,0,0,0,direction],[0,0,z],opening,cfg,plane)
            final=opening+a[4]*cfg.max_aperture_speed_m_s/cfg.control_hz
            assert oe.APERTURE_FLOOR_M-1e-15<=final<=oe.APERTURE_CEILING_M+1e-15


def native_summary(minimum):
    return dict(physics_ticks=200,minimum_separation_m=minimum,contact_tick_counts=[0 if value is None else 1 for value in minimum])


@pytest.mark.parametrize('raw,reason',[(None,'missing_physics_rate_contact_audit'),(native_summary([float('nan'),None]),'invalid_physics_rate_contact_audit'),(native_summary([-.100001e-6,None]),'finger_native_penetration')])
def test_fixed_guard_missing_invalid_or_beyond_threshold(raw,reason):
    assert oe.physics_violation({'physics_rate_contact_summary':raw})['reason']==reason


def test_fixed_guard_does_not_relax_three_nm_violation():
    assert oe.physics_violation({'physics_rate_contact_summary':native_summary([None,-.103080645e-6])})['reason']=='finger_native_penetration'
    assert oe.physics_violation({'physics_rate_contact_summary':native_summary([None,None])}) is None
    assert oe.physics_violation({'physics_rate_contact_summary':native_summary([-.1e-6,None])}) is None


def test_no_contact_null_minimum_is_legal():
    assert oe.physics_violation({'physics_rate_contact_summary':native_summary([None,None])}) is None


def test_contact_tick_requires_finite_minimum():
    summary=native_summary([None,None]);summary['contact_tick_counts'][0]=1
    assert oe.physics_violation({'physics_rate_contact_summary':summary})['reason']=='invalid_physics_rate_contact_audit'


def test_missing_or_invalid_counts_ticks_are_rejected():
    for update in [{'contact_tick_counts':None},{'contact_tick_counts':[0,201]},{'contact_tick_counts':[0,-1]},{'contact_tick_counts':[True,0]},{'physics_ticks':None},{'physics_ticks':0},{'physics_ticks':2.5}]:
        summary=native_summary([None,None]);summary.update(update)
        assert oe.physics_violation({'physics_rate_contact_summary':summary})['reason']=='invalid_physics_rate_contact_audit'
    summary=native_summary([None,None]);del summary['contact_tick_counts']
    assert oe.physics_violation({'physics_rate_contact_summary':summary})['reason']=='invalid_physics_rate_contact_audit'


def test_safe_stop_runs_before_wallclock_and_without_isaac(tmp_path):
    source=Path(oe.__file__).with_name('arm_review.py');tree=ast.parse(source.read_text())
    fn=next(node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef) and node.name=='check_cancel')
    module=ast.Module(body=[fn],type_ignores=[])
    class ReviewPaused(RuntimeError):pass
    namespace={'out':tmp_path,'ReviewPaused':ReviewPaused,'args':SimpleNamespace(stop_at_epoch=None),'cancel_requested':SimpleNamespace(is_set=lambda:False)}
    exec(compile(ast.fix_missing_locations(module),str(source),'exec'),namespace)
    namespace['check_cancel']()
    (tmp_path/'STOP_REQUESTED.json').write_text('{}')
    with pytest.raises(ReviewPaused,match='safe control boundary'):namespace['check_cancel']()


def test_nominal_defaults_and_named_diagnostic_gate():
    text=Path(oe.__file__).with_name('arm_review.py').read_text()
    tree=ast.parse(text);calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument']
    options={n.args[0].value:{k.arg:ast.literal_eval(k.value) for k in n.keywords if k.arg in ['default','choices']} for n in calls if n.args and isinstance(n.args[0],ast.Constant)}
    assert options['--collection-curriculum']['default']=='wide-v1'
    assert 'default' not in options['--collection-operating-envelope']
    assert "args.collection_operating_envelope and args.mode!='collect-exploration'" in text


def buffers(frames=2):
    # Synthetic public-only persistence fixture; no simulator hidden state.
    observations={f.name:[torch.zeros(1) for _ in range(frames)] for f in fields(PublicObservation)}
    actions=[torch.zeros(5) for _ in range(frames-1)]
    observations['previous_action']=[torch.zeros(5) for _ in range(frames)]
    return observations,actions,[[0.] for _ in actions],[torch.zeros(2,2,2) for _ in range(frames)],[torch.ones(2,2,dtype=torch.bool) for _ in range(frames)]


def test_public_capture_forbids_truth_and_misalignment():
    obs,a,r,k,v=buffers();obs['object_position_m']=[torch.zeros(3)]*2
    with pytest.raises(ValueError,match='exactly'):io.public_shard(obs,a,r,k,v)
    obs,a,r,k,v=buffers()
    with pytest.raises(ValueError,match='aligned'):io.public_shard(obs,a,r,[],v)
    obs['previous_action'][1]=torch.ones(5)
    with pytest.raises(ValueError,match='effective action'):io.public_shard(obs,a,r,k,v)


def test_failed_capture_is_atomic_idempotent_and_not_train_episode(tmp_path):
    manifest={'episodes':[]};args=buffers()
    record=io.preserve_failed_public_capture(tmp_path,manifest,305,'train',*args,'fixed_guard_violation')
    assert not manifest['episodes'] and not manifest['world_fit_allowed']
    assert record['actions']==1 and record['observations']==2 and not record['world_fit_allowed']
    assert io.preserve_failed_public_capture(tmp_path,manifest,305,'train',*args,'second')==record
    assert len(manifest['failed_shards'])==1
    assert not list(tmp_path.glob('*.tmp'))
    shard=torch.load(tmp_path/record['shard'],map_location='cpu',weights_only=False)
    assert set(shard)=={'observations','actions','rewards','labels'}
    assert set(shard['observations'])=={f.name for f in fields(PublicObservation)}
    assert torch.equal(shard['actions'],shard['observations']['previous_action'][1:])


def test_empty_prefix_still_valid_and_no_silent_truncation():
    shard=io.public_shard(*buffers(1));assert shard['actions'].shape==(0,5)
    obs,a,r,k,v=buffers(2);a.append(torch.zeros(5))
    with pytest.raises(ValueError,match='aligned'):io.public_shard(obs,a,r,k,v)


def audit_fixture():
    return {'schema':'qawm-effective-physics-audit-v1','captured_epoch':1.,'physics_dt_s':.0005,'physics_hz':2000,'configured_scene':{'solver_type':1,'max_velocity_iteration_count':1},'usd_scene':[],'usd_rigid_bodies':[],'usd_articulations':[],'tensor_view_readback':{}}


def test_actual_physics_missing_is_null_not_configuration_guess(tmp_path):
    p=io.physics_provenance(tmp_path,{'passed':True});assert not p['actual_audit_available']
    assert p['actual_effective_physics'] is None and p['effective_settings_sha256'] is None
    assert set(p['captured_physics_code_sha256'].values())=={None}
    assert not p['scene_physics_qualified']


def test_actual_physics_fingerprint_and_formal_qualification(tmp_path):
    audit=audit_fixture();audit['effective_settings_sha256']=effective_settings_sha256(audit)
    io.atomic_json(tmp_path/'effective-physics.json',audit)
    assert not io.physics_provenance(tmp_path,{'passed':True})['scene_physics_qualified']
    q={'schema':'qawm-native-arm-physics-qualification-v1','physical_qualification_passed':True,'effective_settings_sha256':audit['effective_settings_sha256']}
    assert io.physics_provenance(tmp_path,q)['scene_physics_qualified']
    q['effective_settings_sha256']='other';assert not io.physics_provenance(tmp_path,q)['scene_physics_qualified']
    audit['configured_scene']['solver_type']=0;io.atomic_json(tmp_path/'effective-physics.json',audit)
    with pytest.raises(ValueError,match='fingerprint'):io.physics_provenance(tmp_path)


def test_fingerprint_excludes_capture_time_but_includes_solver():
    a=audit_fixture();b=audit_fixture();b['captured_epoch']=500
    assert effective_settings_sha256(a)==effective_settings_sha256(b)
    b['configured_scene']['solver_type']=0
    assert effective_settings_sha256(a)!=effective_settings_sha256(b)


def test_real_native_contact_and_tick_summary_replay():
    # Truth stays external in isolated QA. No such rows are distributed as training labels.
    root=os.environ.get('QAWM_COLLECTOR_REAL_QA')
    if not root:pytest.skip('Set isolated actual QA fixture root for schema replay')
    path=Path(root)/'real-TGS1-finger-contacts.jsonl';records=[json.loads(x) for x in path.read_text().splitlines()]
    seen=[]
    def visit(value):
        if isinstance(value,dict):
            if 'separation_m' in value:seen.append(value['separation_m']);ec.finite_separations(value['separation_m'])
            for child in value.values():visit(child)
        elif isinstance(value,list):
            for child in value:visit(child)
    visit(records);assert len(records)==22 and seen
    assert any(x==[] for x in seen) and any(x and isinstance(x[0],list) for x in seen)
    ticks=Path(root)/'tgs-default1-diagnostics.jsonl'
    rows=[json.loads(x) for x in ticks.read_text().splitlines()]
    checked=0
    for row in rows:
        if row.get('physics_rate_contact_summary') is not None:
            assert oe.physics_violation(row) is None;checked+=1
    assert checked>=20


def test_declared_robot_cad_extent():
    path=os.environ.get('QAWM_COLLECTOR_ROBOT_CAD')
    if not path:pytest.skip('Set robot-only CAD fixture path')
    cad=json.loads(Path(path).read_text());values=[oe.declared_lowest(cad,x) for x in [0,25e-6,50e-6]]
    assert np.ptp(values)<1e-9
    np.testing.assert_allclose(values,[50.000051502e-6]*3,atol=1e-12,rtol=0)


def test_actual_unsafe_prefix_keeps_effective_action_memory():
    path=os.environ.get('QAWM_COLLECTOR_UNSAFE_PUBLIC')
    if not path:pytest.skip('Set original quarantined public prefix path')
    shard=torch.load(path,map_location='cpu',weights_only=False)
    assert len(shard['actions'])==1 and len(shard['observations']['previous_action'])==2
    assert torch.equal(shard['actions'],shard['observations']['previous_action'][1:])
    assert set(shard['observations'])=={f.name for f in fields(PublicObservation)}
