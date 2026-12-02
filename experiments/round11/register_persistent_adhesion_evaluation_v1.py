"""Register a test-only dynamics-shift study; do not alter active experiments."""
from pathlib import Path
import hashlib,json
from transfer_public_targets import connection,mkdir,read

H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/fixed10-grasp-repaired-v2'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
S=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
DEST=R+'/task2-persistent-adhesion-evaluation-v1'
L=H/'task2-persistent-adhesion-evaluation-v1';L.mkdir(exist_ok=True)

def blob(s,path):
 with s.open(path,'rb') as f:return f.read()

def upload_immutable(s,path,data):
 try:old=blob(s,path)
 except OSError:old=None
 if old is not None and old!=data:raise RuntimeError('Versioned registration already differs: '+path)
 if old is None:
  mkdir(s,str(Path(path).parent).replace('\\','/'))
  with s.open(path,'wb') as f:f.write(data)

def serialize(value):return (json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode('utf-8')

a=connection('10.103.9.37',50791);n=connection('219.223.181.7',25118);sa=a.open_sftp();sn=n.open_sftp()
try:
 snapshot_raw=blob(sa,A+'/SNAPSHOT10.json');snapshot=json.loads(snapshot_raw)
 assert len(snapshot['episodes'])==10 and all(e['split']=='train' for e in snapshot['episodes'])
 base=read(sn,S+'/jobs/M0-grasp-repaired-v22r2-U10/plan.json')
 scene=read(sn,base['native_scene']['path']+'/scene-config.json')
 source_path='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/source/full_model.py'
 source=blob(sa,source_path).decode()
 required=["state=replace(state,contact_probability=",'def predict_control_residual','def imagine']
 assert all(anchor in source for anchor in required)
 audit=dict(schema='qawm-persistent-adhesion-capability-audit-v1',client_date='2026-11-02',timezone='Asia/Shanghai',
  full_model_source=dict(path=source_path,sha256=hashlib.sha256(source.encode()).hexdigest()),
  observed_state='Dual-view visual history, geometry, GRU memory and estimated contact graph',
  current_prediction='Fixed configured adhesion peak/range, contact-belief-gated finite-range forces, bounded residual',
  dedicated_online_adhesion_parameter_identification_implemented=False,
  attachment_formation_persistence_and_rupture_belief_implemented=False,
  persistent_native_test_dynamics_implemented=False,
  actual_test_results=None,
  current_native_adhesion_config={k:scene[k] for k in ['adhesion_mode','adhesion_range_m','finger_adhesion_peak_n','table_adhesion_peak_n','physics_hz','control_hz']})
 protocol=dict(schema='qawm-task2-nominal-training-persistent-adhesion-evaluation-v1',
  client_date='2026-11-02',timezone='Asia/Shanghai',status='registered_design_and_source_audit; no stress-test result',
  hypothesis='Visual history and action-conditioned contact prediction may support release recovery under unseen persistent attachment; compare against learned and model-based controls.',
  conclusion_prespecified=False,
  training=dict(snapshot_sha256=hashlib.sha256(snapshot_raw).hexdigest(),snapshot_source=A+'/SNAPSHOT10.json',
   episode_ids=[e['episode_id'] for e in snapshot['episodes']],episodes=10,new_collection=0,
   persistent_adhesion_episodes_added=0,test_observations_actions_or_labels_used_for_training=False,
   active_training_stopped_or_changed=False),
  task=dict(cube_side_m=50e-6,support_side_m=350e-6,allowed_actions=['translation_x','translation_y','translation_z','yaw','symmetric_aperture_rate'],
   independent_finger_commands=False,tool_pitch_or_roll_command=False),
  environment_design=dict(implementation_status='Not yet integrated or qualified in Isaac',
   intended_model='Contact-formed, mechanically maintained, breakable adhesive interfaces with memory',
   required_behavior=['Object can remain on a finger after ordinary opening and follow subsequent finger motion',
    'Adhesive bonds can break under declared normal/tangential displacement, load or work conditions within the allowed action space',
    'Formation and rupture depend on physical state/history rather than policy identity, task success or named action templates',
    'Adhesive forces have bounded strengths, finite rupture conditions and paired forces/torques'],
   parameter_selection='Use mass, actuator limits and method-independent mechanical qualification; do not tune for success of M0 or failure of a baseline',
   material_calibrated=False,rupture_parameters=None,final_intensity_grid=None,
   mechanical_development_checks=['Contact formation and sustained following after ordinary opening',
    'Feasible detachment under at least one admissible diagnostic motion',
    'No adhesion before contact formation; reset bond memory each episode; finite forces and balanced wrenches'],
   diagnostic_script_episodes_are_training_or_learned_policy_results=False),
  tracks=[dict(id='A',name='Frozen current-model OOD evaluation',
   trained_predictor_or_policy_changed=False,actual_test_adhesion_parameters_given_to_policy=False,
   interpretation='Tests the actual generalization of the existing method; success or failure is an outcome'),
   dict(id='B',name='Declared physical-prior method extension',implementation_status='Design only',
    proposed_change='Add an estimated persistent-attachment state and a declared breakable-adhesion prior, then update that belief from permitted visual history',
    same_existing10_training_episodes=True,exact_test_parameters_or_bond_truth_as_model_inputs=False,
    comparison_requirement='Equivalent model-based controls and graph/history/residual ablations receive the same public physical-prior family and parameter bounds',
    interpretation='Generalization under a disclosed prior, reported separately from frozen-current-model zero-shot results')],
  comparisons=dict(required=['Full M0','A1 no learned history carry','A2 pooled relation model','A3 learned residual removed',
    'Model-based control with the same public physical prior','Task2 policy baselines trained on the same10episodes'],
   task1_baseline_numbers_reused_for_task2=False,
   same_images_robot_state_action_limits_scene_reset_seeds=True,
   budget_rule='Match or explicitly profile computation; do not grant exact test physics or a privileged recovery controller to M0',
   all_other_baselines_assumed_without_dynamics_awareness=False),
  evaluation=dict(development_seeds=[3100001,3100002,3100003,3100004],
   reserved_blind_test_seeds=list(range(3200001,3200033)),blind_test_exposed=False,
   current_nominal_resets_and_results_preserved=True,
   endpoint_protocol=base['endpoint_protocol'],
   primary='Complete lift/place/release/withdrawal with final stable placement under the same frozen endpoint',
   additional=['Persistent-sticking incidence','Release recovery rate with explicit denominators',
    'Time/control steps to release','Post-release target error and object carry-away distance',
    'Contact/attachment prediction from RGB history','Actual inference latency and quantization candidate-order agreement'],
   simulator_bond_contact_and_force_truth_scope='Environment physics and isolated offline evaluation only',
   diagnostic_prefix_completions_separate_from_fixed_horizon_SR=True,
   no_test_outcome_driven_checkpoint_selection=True),
  deployment=dict(registered_only=True,GPU_job_launched=False,active_native_episode_interrupted=False,
   original_scene_predictor_dataset_and_training_recipe_modified=False),
  writing_claim='Train with the existing demonstrations and evaluate release recovery under held-out attachment dynamics; report which methods succeed and why.')
 for name,value in [('PROTOCOL.json',protocol),('SOURCE_AUDIT.json',audit)]:
  raw=serialize(value);(L/name).write_bytes(raw);upload_immutable(sn,DEST+'/'+name,raw)
 upload_immutable(sn,'/opt/data/private/qawm_assembly/Mini/doc/task2_persistent_adhesion_evaluation_protocol_20261102.json',serialize(protocol))
 upload_immutable(sa,'/opt/qawm-contact/source-v4-kernel5/Mini/doc/task2_persistent_adhesion_evaluation_protocol_20261102.json',serialize(protocol))
 upload_immutable(sa,A+'/PERSISTENT_ADHESION_EVALUATION_EXTENSION_V1.json',serialize(protocol))
 assert blob(sa,A+'/SNAPSHOT10.json')==snapshot_raw
 print(json.dumps(dict(local_protocol=str(L/'PROTOCOL.json'),remote_protocol=DEST+'/PROTOCOL.json',
  training_episode_count=10,training_snapshot_unchanged=True,active_jobs_unmodified=True,
  new_persistent_dynamics_implemented=False,actual_new_test_results=None)))
finally:sa.close();sn.close();a.close();n.close()
