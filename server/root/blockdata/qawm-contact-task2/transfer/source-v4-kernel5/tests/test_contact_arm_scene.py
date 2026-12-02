"""CPU checks only; the native scene still needs actual Isaac inspection."""
import ast
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).parents[1]/'Mini/contact_physics_v1'

def test_cube_mass_inertia_and_support_bounds():
    import importlib.util
    spec=importlib.util.spec_from_file_location('arm_scene_config_test',ROOT/'arm_config.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=module.ArmSceneConfig().validate()
    assert cfg.object_shape=='cube'
    assert cfg.manifest()['microphysics']['adhesion_enabled'] is False
    assert np.isclose(cfg.manifest()['microphysics']['object_weight_n'],9.56475e-9,rtol=1e-12,atol=0)
    assert np.isclose(cfg.ball_mass_kg,7800*(50e-6)**3,rtol=1e-12,atol=0)
    assert np.isclose(cfg.object_inertia_kg_m2,cfg.ball_mass_kg*(50e-6)**2/6,rtol=1e-12,atol=0)
    import pytest
    with pytest.raises(ValueError,match='fit on support'):
        module.ArmSceneConfig(support_cube_size_m=350e-6,target_offset_m=(400e-6,0.,0.)).validate()
    module.ArmSceneConfig(support_cube_size_m=350e-6,target_offset_m=(150e-6,0.,0.)).validate()

def functions():
    tree=ast.parse((ROOT/'arm_environment.py').read_text());names={'bounded_action','quaternion_down'}
    code=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[])
    space={'np':np};exec(compile(code,'arm_environment.py','exec'),space);return space

def test_bounded_native_five_channel_commands():
    c=SimpleNamespace(control_hz=10,max_translation_speed_m_s=200e-6,max_yaw_speed_rad_s=.1,max_aperture_speed_m_s=200e-6)
    f=functions()['bounded_action'];a=f(np.zeros(3),np.array([1e-3,-1e-3,10e-6]),300e-6,290e-6,0.,.1,c)
    assert np.allclose(a,[1,-1,.5,1,-.5])
    assert np.array_equal(f(np.zeros(3),None,100e-6,None,0.,None,c),np.zeros(5))

def test_native_downward_quaternion_and_yaw():
    q=functions()['quaternion_down']
    assert np.allclose(q(0),[0,1,0,0])
    assert np.isclose(np.linalg.norm(q(1.4)),1)

def test_post_reset_writes_are_disclosed_arm_joints_only():
    tree=ast.parse((ROOT/'arm_environment.py').read_text())
    tick=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_physics_tick')
    calls=[n for n in ast.walk(tick) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and 'write_' in n.func.attr]
    state=[n for n in calls if n.func.attr=='write_joint_state_to_sim']
    assert len(state)==1 and ast.unparse(state[0].func.value)=='self.robot'
    assert any(x.arg=='joint_ids' and ast.unparse(x.value)=='self.arm_ids' for x in state[0].keywords)
    assert not any(n.func.attr=='write_root_state_to_sim' for n in calls)

def test_native_assets_are_referenced_not_rebuilt():
    text=(ROOT/'arm_environment.py').read_text()
    assert "assets/runtime/franka_mini.usd" in text and "assets/runtime/table/table.usd" in text
    assert 'add_needles' not in text
    assert "self.robot=Articulation(robot_cfg)" in text
    assert 'self.ball=RigidObject' in text and 'FixedJoint' not in text
    assert "self.object_prim_path='/World/Cube'" in text

def test_table_ray_chooses_visible_top_above_underside():
    tree=ast.parse((ROOT/'arm_environment.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='mesh_vertical_top')
    namespace={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'ray','exec'),namespace)
    points=np.array([[0,0,-.1],[1,0,-.1],[1,1,-.1],[0,1,-.1],[0,0,-.02],[1,0,-.02],[1,1,-.02],[0,1,-.02]])
    top=namespace['mesh_vertical_top'](points,np.arange(8),[4,4],[.4,.6])
    assert np.isclose(top,-.02)

def test_triangle_box_is_closed_outward_and_preserves_bounds():
    from collections import Counter
    tree=ast.parse((ROOT/'arm_environment.py').read_text())
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='subdivided_box_surface')
    namespace={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'mesh','exec'),namespace)
    lo=np.array([-8.,-5.,-12.]);hi=np.array([8.,5.,0.])
    points,faces=namespace['subdivided_box_surface'](lo,hi,16);points=np.asarray(points)
    assert len(faces)==3072
    assert np.allclose(points.min(0),lo) and np.allclose(points.max(0),hi)
    edges=Counter(tuple(sorted((face[i],face[(i+1)%3]))) for face in faces for i in range(3))
    assert set(edges.values())=={2}
    center=(lo+hi)/2
    for face in faces:
        triangle=points[list(face)]
        normal=np.cross(triangle[1]-triangle[0],triangle[2]-triangle[0])
        assert np.dot(normal,triangle.mean(0)-center)>0


def test_frozen_schedule_is_dt_independent_and_reaches_declared_targets():
    import importlib.util
    from collections import Counter
    spec=importlib.util.spec_from_file_location('review_schedule_test',ROOT/'review_schedule.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    cfg=SimpleNamespace(control_hz=10,max_translation_speed_m_s=200e-6,max_aperture_speed_m_s=200e-6,physics_hz=1000)
    stages=[('approach',[0.,0.,0.],150e-6,5),('close',[0.,0.,0.],48e-6,50),('lift',[0.,0.,300e-6],48e-6,5),('release',[0.,0.,300e-6],150e-6,50)]
    a=module.build_schedule(stages,[0.,0.,300e-6],150e-6,cfg,50e-6)
    cfg.physics_hz=2000
    assert a==module.build_schedule(stages,[0.,0.,300e-6],150e-6,cfg,50e-6)
    counts=Counter(x['phase'] for x in a)
    assert counts['approach']==15 and counts['lift']==15 and counts['close']==6 and counts['release']==21
    actions=np.array([x['action'] for x in a])
    assert np.max(np.abs(actions))<=1
    assert np.allclose(actions.sum(axis=0),0,atol=1e-12)
    assert all(abs(x['action'][4])<=.25 for x in a if x['phase']=='release')


def test_dynamic_servo_retains_physics_state_between_ticks():
    tree=ast.parse((ROOT/'arm_environment.py').read_text())
    tick=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_physics_tick')
    branch=next(n for n in ast.walk(tick) if isinstance(n,ast.If) and 'arm_servo_mode' in ast.unparse(n.test))
    assert ast.unparse(branch.test)=="c.arm_servo_mode == 'ideal-reference'"
    assert 'write_joint_state_to_sim' in ast.unparse(branch)
    assert not branch.orelse

def test_physics_rate_contact_audit_retains_transient_peak():
    tree=ast.parse((ROOT/'arm_environment.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ArmBallEnv')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    space={'np':np};exec(compile(ast.Module(body=[node],type_ignores=[]),'step','exec'),space)
    class ScalarArray:
        def __init__(self,a):self.a=np.asarray(a)
        def __getitem__(self,key):return ScalarArray(self.a[key])
        def item(self):return self.a.item()
        def min(self):return ScalarArray(self.a.min())
    env=SimpleNamespace(cfg=SimpleNamespace(physics_hz=40,control_hz=10,dt=.025,physics_rate_contact_audit=True),u=1000.,physics_ticks=0,step_count=0)
    def tick(action):env.physics_ticks+=1
    def contacts(dt):
        gap=[0.,-.003,-.001,0.][env.physics_ticks-1]
        return None,None,None,ScalarArray([[gap]]),ScalarArray([[1,0]]),ScalarArray([[0,1]])
    env._physics_tick=tick;env.ball_finger_contacts=SimpleNamespace(get_contact_data=contacts)
    env.diagnostics=lambda:env.control_contact_summary
    result=space['step'](env,np.zeros(5))
    assert np.isclose(result['minimum_separation_m'][0],-3e-6)
    assert result['minimum_separation_m'][1] is None
    assert result['peak_tick']==[2,None] and result['contact_tick_counts']==[4,0]
