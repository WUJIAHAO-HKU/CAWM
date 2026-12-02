import importlib.util
from pathlib import Path
import sys
import numpy as np
p=Path(__file__).parents[1]/'Mini/contact_physics_v1/config.py'
spec=importlib.util.spec_from_file_location('scene_config',p)
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)

def test_declared_mass_is_material_density_not_solver_mass():
 c=m.SceneConfig().validate()
 assert 1.6e-10<c.object_mass_kg<1.7e-10
 assert c.physics_hz%c.control_hz==0

def test_force_saturation_and_rotated_aperture():
 c=m.SceneConfig()
 f=m.finite_servo_forces(np.zeros((2,3)),np.zeros((2,3)),np.ones((2,3)),c)
 assert np.allclose(np.linalg.norm(f,axis=-1),c.servo_force_limit_n,rtol=1e-8,atol=1e-20)
 p=m.commanded_fingertips(np.zeros(3),np.pi/2,50e-6,15e-6)
 assert np.allclose(p[:,0],0,atol=1e-15)
 assert abs(np.linalg.norm(p[1]-p[0])-80e-6)<1e-12

def test_cohesive_force_cutoff_and_direction():
 assert np.array_equal(m.cohesive_pair_force(3e-6,[0,0,1],2e-9,2e-6),np.zeros(3))
 a=m.cohesive_pair_force(1e-6,[0,0,1],2e-9,2e-6)
 assert np.allclose(a,[0,0,-.5e-9],rtol=1e-8,atol=1e-20)
 assert np.linalg.norm(m.cohesive_pair_force(-1e-6,[0,0,1],2e-9,2e-6))<=2e-9

def test_no_physics_tick_state_teleport():
 import ast
 path=Path(__file__).parents[1]/'Mini/contact_physics_v1/environment.py'
 tree=ast.parse(path.read_text())
 for node in ast.walk(tree):
  if isinstance(node,ast.FunctionDef) and node.name in {'_physics_step','step'}:
   for call in ast.walk(node):
    if isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute):
     assert not call.func.attr.startswith('write_root_')
     assert call.func.attr!='write_joint_state_to_sim'

def test_environment_has_no_prediction_model_dependency():
 text=(Path(__file__).parents[1]/'Mini/contact_physics_v1/environment.py').read_text()
 assert 'from qawm_assembly.contact_physics_v1.solver' not in text
 assert 'from qawm_assembly.contact_physics_v1.model' not in text

def test_video_recorder_real_frames_timestamps_and_failure(tmp_path):
 import importlib.util
 spec=importlib.util.spec_from_file_location('scene_recorder',Path(__file__).parents[1]/'Mini/contact_physics_v1/recorder.py')
 rec=importlib.util.module_from_spec(spec);spec.loader.exec_module(rec)
 recorder=rec.TestVideoRecorder(tmp_path,'recorder-unit-test',{'scene':'test'}, {'units':'SI'})
 recorder.start('explicit-test-frames',sample_hz=100,playback_fps=10)
 rgb=np.zeros((2,64,64,3),dtype=np.uint8);rgb[0,:]=[255,128,0];rgb[1,:]=[0,100,255]
 for i in range(3):recorder.capture(rgb,episode_id=1,step=0,physics_tick=i,sim_time_s=i/100)
 recorder.close('intentional test interruption')
 assert recorder.records[0]['frames']==3
 assert recorder.records[0]['status']=='partial_failure'
 assert recorder.records[0]['declared_slowdown']==10
 assert (tmp_path/recorder.records[0]['name']).with_suffix('.mp4').stat().st_size>0
 import json
 lines=Path(recorder.records[0]['frames_metadata']).read_text().splitlines()
 assert len(lines)==3 and json.loads(lines[-1])['sim_time_s']==.02
 assert (tmp_path/'INDEX.md').exists()

def load_diagnostic_history_without_simulator():
 import ast
 path=Path(__file__).parents[1]/'Mini/contact_physics_v1/environment.py'
 tree=ast.parse(path.read_text())
 node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DiagnosticHistory')
 namespace={'np':np}
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
 return namespace['DiagnosticHistory']

def test_tick_history_cannot_bridge_a_between_camera_frame_landing():
 history=load_diagnostic_history_without_simulator();c=m.SceneConfig()
 h=history(c,[c.source_x_m,0.,c.radius_m])
 h.update([c.source_x_m,0.,c.radius_m+11e-6])
 h.update([c.source_x_m+20e-6,0.,c.radius_m+11e-6])
 # A landing between control/camera observations must end the segment.
 h.update([c.source_x_m+20e-6,0.,c.radius_m])
 h.update([c.source_x_m+30e-6,0.,c.radius_m+11e-6])
 h.update([c.source_x_m+80e-6,0.,c.radius_m+11e-6])
 assert h.segments==2 and h.max_airborne_ticks==2
 assert np.isclose(h.max_airborne_travel,20e-6)
 assert h.max_lateral_travel>75e-6 and h.lifted
 fresh=history(c,[c.source_x_m,0.,c.radius_m])
 assert not fresh.lifted and fresh.max_airborne_ticks==0

def test_diagnostic_reads_cannot_advance_airborne_history():
 import ast
 tree=ast.parse((Path(__file__).parents[1]/'Mini/contact_physics_v1/environment.py').read_text())
 methods={n.name:n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
 def calls(node,name):
  return [n for n in ast.walk(node) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr==name]
 assert calls(methods['_physics_step'],'update')
 assert not calls(methods['diagnostics'],'update')
 assert not calls(methods['observation'],'diagnostics')

def test_lift_probe_prespecifies_independent_equal_settle_trials():
 spec=importlib.util.spec_from_file_location('scene_qualification',Path(__file__).parents[1]/'Mini/contact_physics_v1/qualification.py')
 q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
 protocol=q.lift_probe_protocol(m.SceneConfig())
 assert [x['aperture_m'] for x in protocol['trials']]==[47e-6,20e-6]
 assert protocol['reset_seed']==31
 assert protocol['close_settle_steps']==protocol['post_lift_settle_steps']==5
 assert protocol['lift_max_steps']==18
 assert protocol['lift_target_m'][2]==60e-6
 assert not protocol['material_and_actuation_parameters_changed']
 assert protocol['diagnostic_trace_max_rows_per_trial']==600
