"""CPU-only solver metadata identity and reference-config checks."""
import ast,copy,importlib.util,json,sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/'Mini/contact_physics_v1'
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec);sys.modules[name]=module;spec.loader.exec_module(module);return module
AUDIT=load('effective_physics_cpu_test',PKG/'effective_physics.py')
CONFIG=load('arm_config_cpu_test',PKG/'arm_config.py')
def fixture():
    return {'schema':'qawm-effective-physics-audit-v1','captured_epoch':10.,'physics_dt_s':.0005,'physics_hz':2000,'configured_scene':{'solver_type':1,'max_velocity_iteration_count':1},'usd_scene':[{'path':'/physicsScene','attributes':{'physxScene:solverType':'TGS','physxScene:maxVelocityIterationCount':1}}],'usd_rigid_bodies':[{'path':'/World/B','attributes':{'physxRigidBody:solverPositionIterationCount':192,'physxRigidBody:solverVelocityIterationCount':1}},{'path':'/World/A','attributes':{'physxRigidBody:solverPositionIterationCount':32,'physxRigidBody:solverVelocityIterationCount':1}}],'usd_articulations':[{'path':'/World/Robot/root_joint','attributes':{'physxArticulation:solverPositionIterationCount':192,'physxArticulation:solverVelocityIterationCount':1}}],'tensor_view_readback':{'cube':{'view_type':'RigidBodyView','available_iteration_methods':[],'readbacks':{}}}}
def test_capture_time_and_diagnostics_do_not_change_identity():
    a=fixture();b=copy.deepcopy(a);b['captured_epoch']=200.;b['wall_time']=300.;b['tensor_view_readback']['cube']['unavailable_reasons']={'x':'other error'}
    assert AUDIT.effective_settings_sha256(a)==AUDIT.effective_settings_sha256(b)
def test_usd_order_does_not_change_identity():
    a=fixture();b=copy.deepcopy(a);b['usd_rigid_bodies'].reverse()
    assert AUDIT.effective_settings_sha256(a)==AUDIT.effective_settings_sha256(b)
@pytest.mark.parametrize('which',['cfg_solver','usd_solver','scene_velocity','cube_position','articulation_position','tensor_iteration'])
def test_solver_or_iteration_changes_are_identified(which):
    a=fixture();b=copy.deepcopy(a)
    if which=='cfg_solver':b['configured_scene']['solver_type']=0
    elif which=='usd_solver':b['usd_scene'][0]['attributes']['physxScene:solverType']='PGS'
    elif which=='scene_velocity':b['usd_scene'][0]['attributes']['physxScene:maxVelocityIterationCount']=32
    elif which=='cube_position':b['usd_rigid_bodies'][1]['attributes']['physxRigidBody:solverPositionIterationCount']=33
    elif which=='articulation_position':b['usd_articulations'][0]['attributes']['physxArticulation:solverPositionIterationCount']=191
    else:b['tensor_view_readback']['cube']['readbacks']['get_solver_velocity_iteration_counts']=[32]
    assert AUDIT.effective_settings_sha256(a)!=AUDIT.effective_settings_sha256(b)
def test_unavailable_tensor_is_null_without_fabricating_cfg_values():
    a=fixture();identity=AUDIT.effective_settings_sha256(a);b=AUDIT.explicit_unavailable_readbacks(a)
    assert all(v is None for v in b['tensor_view_readback']['cube']['readbacks'].values())
    assert AUDIT.effective_settings_sha256(b)==identity
def test_defaults_and_reference_keep_fidelity_conditions_explicit():
    cfg=CONFIG.ArmSceneConfig().validate();assert cfg.physics_hz==1000 and cfg.solver_velocity_iterations==1
    profile=json.loads((PKG/'reference_contact_default1.json').read_text());ref=CONFIG.ArmSceneConfig(**profile['scene_config']).validate()
    assert ref.physics_hz==2000 and ref.solver_velocity_iterations==1 and ref.adhesion_mode=='synthetic-finite-range'
    assert ref.manifest()['training_authorized'] is False and profile['qualification_flags_promoted'] is False
    assert profile['resolved_iteration_requests']['articulation_position']==192
    tree=ast.parse((PKG/'arm_review.py').read_text());defaults={}
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='add_argument' and node.args and isinstance(node.args[0],ast.Constant):
            for keyword in node.keywords:
                if keyword.arg=='default':
                    try:defaults[node.args[0].value]=ast.literal_eval(keyword.value)
                    except (ValueError,TypeError):pass
    assert defaults['--physics-hz']==1000 and defaults['--velocity-iterations']==1
