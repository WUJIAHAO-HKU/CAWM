"""Write the proposed recording contract. Templates are not recorded episodes."""
from pathlib import Path
import json
R=Path(__file__).resolve().parents[1]
def save(rel,value):
    p=R/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

fields={
 'observation/time_s':(['T'],'float64','s','monotonic simulation clock'),
 'observation/rgb':(['T',2,512,512,3],'uint8','0..255','lossless RGB; fixed then wrist'),
 'observation/intrinsics':(['T',2,3,3],'float64','pixels','per-view pinhole intrinsics'),
 'observation/T_world_camera':(['T',2,4,4],'float64','m','camera-to-world, optical axes x right y down z forward'),
 'observation/valid':(['T',2],'bool','boolean','observation validity'),
 'robot/joint_position':(['T','J'],'float32','rad','joint order in manifest'),
 'robot/joint_velocity':(['T','J'],'float32','rad/s','joint order in manifest'),
 'robot/T_world_tool':(['T',4,4],'float64','m','tool-to-world transform'),
 'robot/aperture_m':(['T'],'float64','m','full jaw gap'),
 'action/requested':(['T',5],'float32','normalized','dx dy dz yaw aperture-rate policy outputs'),
 'action/commanded':(['T',5],'float32','normalized','after clipping and actuator constraints'),
 'action/executed_tool_delta':(['T',5],'float64','mixed SI','actual dx dy dz d_yaw d_aperture; not action normalization'),
 'belief/state':(['T',13],'float64','mixed SI','position xyz, quaternion xyzw, linear velocity xyz, angular velocity xyz'),
 'belief/gru':(['T',128],'float32','activation','posterior hidden state'),
 'belief/nodes':(['T',4,64],'float32','activation','left jaw,right jaw,cube,platform'),
 'belief/edges':(['T',3,32],'float32','activation','left-cube,right-cube,platform-cube'),
 'belief/events':(['T',3,3],'float32','score 0..1','contact,slip,separation scores; calibration not presumed'),
 'belief/valid':(['T'],'bool','boolean','posterior geometry valid'),
 'physics/time_s':(['Q'],'float64','s','every physics substep, same simulation clock'),
 'physics/cube_state':(['Q',13],'float64','mixed SI','same rigid state layout as belief/state; simulator truth'),
 'physics/gap_m':(['Q',3],'float64','m','signed surface gap, negative overlap'),
 'physics/contact_force_N':(['Q',3,3],'float64','N','net contact force on cube in world frame'),
 'physics/adhesion_force_N':(['Q',3,3],'float64','N','adhesive component, force on cube in world frame'),
 'physics/friction_force_N':(['Q',3,3],'float64','N','tangential component, force on cube'),
 'physics/torque_Nm':(['Q',3,3],'float64','N m','torque about cube center in world frame'),
}
plan={
 'actions':(['I','K','H',5],'float32','normalized','all MPPI sampled action sequences'),
 'predicted_state':(['I','K','H+1',13],'float64','mixed SI','includes state at rollout start'),
 'predicted_events':(['I','K','H',3,3],'float32','score 0..1','model predictions, not simulator truth'),
 'reward_terms':(['I','K','H','R'],'float32','reward','named terms declared in manifest'),
 'score':(['I','K'],'float32','return','actual optimizer scores'),
 'feasible':(['I','K'],'bool','boolean','candidate constraint outcome'),
 'weights':(['I','K'],'float32','normalized','MPPI weights after masking'),
 'returned_sequence':(['H',5],'float32','normalized','final MPPI output, may differ from best sample'),
 'best_sample_index':(['I'],'int64','index','highest-scoring feasible sample, -1 if none'),
}
contract=dict(schema_version='1.0',status='recording_contract_for_future_runs',storage='HDF5 with gzip/chunking; one file per episode and one per planning call',
 time_basis='simulation time, perf_counter wall time separately; no frame repetition as measurements',
 quaternion_order='xyzw; unit norm',frames='world SI, explicit camera-to-world and tool-to-world matrices',
 dimensions=dict(T='real control observations',Q='physics substeps',J='robot joints',I='MPPI iterations',K='candidates',H='horizon',R='reward components'),
 streams={k:dict(shape=v[0],dtype=v[1],unit=v[2],meaning=v[3]) for k,v in fields.items()},
 planning_streams={k:dict(shape=v[0],dtype=v[1],unit=v[2],meaning=v[3]) for k,v in plan.items()},
 variable_budget='Store each plan separately; never pad K/H with fake predictions. step JSONL identifies plan file and actual precision.',
 invalid_values='Invalid estimates use valid=false and NaN; finite values required where valid=true. Feasible=false marks invalid candidate paths.',
 information_boundary='physics/ is simulator diagnostic truth and must never be loaded as policy input',
 conditional_diagnostics=dict(quantization='same QAT master hash; paired input/action IDs; exact backend; per-module FP32/reference/student outputs and masks',
   training='dataset manifest, split hashes, optimizer/scheduler/RNG state, successful update counter, losses, skips, checkpoints',
   paired_release='full scene/contact-memory snapshots, matching IDs and residuals, four branch recordings, randomized scoring before execution',
   calibration='reliability/calibration data required before scores are called calibrated probabilities'))
save('specifications/recording_contract.json',contract)
save('specifications/episode_manifest.schema.json',{
 '$schema':'https://json-schema.org/draft/2020-12/schema','type':'object',
 'required':['schema_version','data_origin','execution_source','episode_id','seed','checkpoint_sha256','code_sha256','config_sha256','dataset_manifest_sha256','dimensions','joint_names','reward_term_names','action_scaling','criteria','files'],
 'properties':{'schema_version':{'const':'1.0'},'data_origin':{'enum':['simulation','hardware']},
 'execution_source':{'enum':['model_closed_loop','scripted_control','offline_replay']},'episode_id':{'type':'string','minLength':1},
 'seed':{'type':'integer'},**{k:{'type':'string','pattern':'^[0-9a-f]{64}$'} for k in ['checkpoint_sha256','code_sha256','config_sha256','dataset_manifest_sha256']},
 'dimensions':{'type':'object','required':['T','Q','J'],'additionalProperties':{'type':'integer','minimum':1}},
 'joint_names':{'type':'array','minItems':1,'items':{'type':'string'}},'reward_term_names':{'type':'array','minItems':1,'items':{'type':'string'}},
 'action_scaling':{'type':'object'},'criteria':{'type':'object'},'files':{'type':'array','minItems':1,'items':{'type':'object','required':['path','sha256'],'properties':{'path':{'type':'string'},'sha256':{'type':'string','pattern':'^[0-9a-f]{64}$'}}}}}})
save('templates/episode_manifest.NOT_A_RECORD.json',dict(schema_version='1.0',template_only=True,
 data_origin=None,execution_source=None,episode_id=None,seed=None,checkpoint_sha256=None,code_sha256=None,config_sha256=None,dataset_manifest_sha256=None,
 dimensions=dict(T=None,Q=None,J=None),joint_names=[],reward_term_names=[],action_scaling={},
 criteria=dict(timeout_controls=300,stable_observation_s=1,target_tolerance_m=1e-5),files=[]))
save('templates/control_step.NOT_A_RECORD.json',dict(template_only=True,control_index=None,simulation_time_s=None,
 observation_index=None,plan_file=None,plan_origin='current_or_cached_explicitly',H=None,K=None,I=None,
 requested_precision=None,actual_backend_precision=None,allocator_logits=None,allocator_probabilities=None,
 allocator_checkpoint_sha256=None,execution_wall_time_s=None,component_wall_time_s={},peak_gpu_memory_bytes=None,
 monitor=dict(placement_confirmed=None,withdrawal_confirmed=None,stability_window_start_s=None)))
save('templates/outcome.NOT_A_RECORD.json',dict(template_only=True,data_origin=None,success_10um=None,success_5um=None,
 reason=None,scoring_rule_sha256=None,placement_trigger_s=None,withdrawal_trigger_s=None,stable_window_start_s=None,
 stable_window_end_s=None,max_target_error_m=None,final_target_error_m=None,completed_control_steps=None))
print('Wrote recording contract, manifest JSON schema and intentionally incomplete templates')
