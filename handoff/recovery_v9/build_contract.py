"""Summarize measured recovery coverage without changing any saved run."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
    training=json.loads((ROOT/'training/TRAINING_RECOVERY.json').read_text());allocator=json.loads((ROOT/'training/ALLOCATOR_RECOVERY.json').read_text())
    native=json.loads((ROOT/'NATIVE_RECOVERY_VALIDATION.json').read_text());fresh=json.loads((ROOT/'FRESH_TRAINING_REPLAY.json').read_text());backend=json.loads((ROOT/'BACKEND_STATE_VALIDATION.json').read_text())
    assert all(x['status']=='PASS' for x in (training,allocator,fresh,backend))
    assert native['status']=='PASS_STATE_RESTORE'
    fields=[]
    def add(label,count,unit):
        start=sum(x['count'] for x in fields);fields.append(dict(name=label,offset=start,count=count,unit=unit))
    for item in [('twist_history',2,'rad'),('patch_radius',1,'um'),('cube_position',3,'um'),('cube_velocity',3,'um/s'),('cube_angular_velocity',3,'rad/s'),
      ('cube_quaternion_wxyz',4,'unitless'),('ten_contact_slip_histories',30,'um'),('tracked_surface_point_local',3,'um'),('point_tracked',1,'bool'),
      ('two_compliant_pad_positions',6,'um'),('two_compliant_pad_velocities',6,'um/s'),('sim_initialized',1,'bool'),('peak_attraction',1,'nN'),('vdw_offset',1,'um'),
      ('previous_jaw_targets',6,'um'),('scene_tick',1,'integer'),('live_initialized',1,'bool'),('previous_attraction_active',1,'bool'),('last_release_time',1,'s')]:add(*item)
    assert sum(x['count'] for x in fields)==75
    contract=dict(schema='qawm-synthetic-recovery-v9',data_origin='synthetic',formal=False,
      training=dict(branches=['M0','A1','A2','A3','ordinary','contact','allocator'],checkpoints=21,new_updates=14,fresh_process_replayed_updates=fresh['updates_replayed'],
        fields=['state_dict','AdamW state and parameter groups','committed step and sampler cursor','Python/NumPy/Torch/CUDA RNG where used','GradScaler where used','pending gradients (empty at commit boundary)','constant LR scheduler declaration'],
        format='native torch state dictionaries with explicit v9 resume metadata; original v7 inference exports remain separate',
        original_historical_missing_optimizer_states_reconstructed=False),
      simulation=dict(baseline='baseline-r2',restored_runs=['restore-1200-r2','restore-3000-r2','restore-3480-r2'],
        snapshots=[0,1200,3000,3480],native_sample_rate_Hz=120,solver_substeps_per_sample=32000,backend_fields=fields,
        native_arrays=['robot_root','joint_pos','joint_vel','body_state','cube_root'],native_read_api='Isaac Lab Articulation.data and RigidObject.data',
        snapshot_fields=['native root and joint states','joint target buffers','controller q and command progress','environment counters and bond state','complete external backend','camera intrinsics and ROS optical poses','RNG','source/config/asset bindings'],
        complete_continuation_scope='original v225 hybrid Isaac scene',arbitrary_physx_internal_solver_cache_export=False,
        render_cache_serialized=False,renderer_validation=native['renderer_tolerance']),
      verified=dict(native_frames=native['baseline_frames'],fresh_simulator_processes=native['fresh_process_restarts'],continued_frames=native['continued_frames'],
        native_and_contact_trace_exact=native['all_native_and_solver_states_exact'],negative_contact_history_test=backend['status'],
        rgb_mae_limit_passed=native['rgb_check_passed'],max_rgb_mae_255=native['max_rgb_mae_255']),
      resolved_issues=[dict(attempt='baseline',issue='SurfaceBond is a regular class, serialized via its attribute dictionary'),
        dict(attempt='restore-1200/3000/3480',issue='Writing fixed-base pose readback introduced float transform drift',fix='Verify reconstructed fixed anchor exactly; restore movable state only'),
        dict(attempt='smoke',issue='GPU occupancy guard counted its own import-time context',fix='Ignore only own PID; retain checks for other processes')])
    (ROOT/'STATE_CONTRACT.json').write_text(json.dumps(contract,indent=2))
    print(json.dumps(contract['verified'],indent=2))
if __name__=='__main__':main()
