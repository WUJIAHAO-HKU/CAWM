"""Buffer every actual physics state, then perform the same independent QA.

Native simulation/adhesion/controller steps are unchanged. Private tensors
are retained per physics tick and never enter the policy or training data.
The reference geometry/contact snapshots are checked on actual live inputs.
"""
from pathlib import Path
import hashlib,json,time
import numpy as np
import torch
from batched_phase_geometry import evaluate

def install(bridge):
    from contact_physics_v1.native_tip_proxy import check_contact_buffers
    from contact_physics_v1.operating_envelope import _rotation
    from contact_physics_v1.exploration_curricula import triangle_box_audit
    env=bridge.env;geometry=bridge.geometry
    assert env.cfg.physics_hz==4000 and env.cfg.control_hz==10
    original_step=env.step;reference_snapshot=geometry.snapshot
    pending=[]
    state=dict(physics_hz=4000,expected_physics_ticks_per_control=400,controls=0,
        actual_shadow_snapshots=0,shadow_contact_cases=0,passed_shadow_snapshots=0,
        physical_simulation_or_action_changed=False,QA_subsampling=False,
        private_diagnostics_to_policy_or_training=False,
        authoritative_contact_reference_frames=0,captured_contact_summaries_equal=0,captured_contact_summary_differences_retained=0,
        contact_frame_audit='Original live reference snapshot for every contact-positive frame',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    receipt=bridge.output/'BUFFERED_FULL_RATE_QA.json'
    def save():
        p=receipt.with_suffix('.pending');p.write_text(json.dumps(state,indent=2));p.replace(receipt)
    save()

    def capture(action,buffers):
        # Clone current GPU views before the next actual physics update.
        values=dict(object_position_m=env.ball.data.root_pos_w[0]/env.u,
            object_quaternion_wxyz=env.ball.data.root_quat_w[0],
            object_velocity_m_s=env.ball.data.root_lin_vel_w[0]/env.u,
            object_omega_rad_s=env.ball.data.root_ang_vel_w[0],
            finger_body_positions_m=env.robot.data.body_pos_w[0,env.finger_body_ids]/env.u,
            finger_body_quaternions_wxyz=env.robot.data.body_quat_w[0,env.finger_body_ids],
            finger_joint_position_m=env.robot.data.joint_pos[0,env.finger_ids]/env.u,
            finger_joint_velocity_m_s=env.robot.data.joint_vel[0,env.finger_ids]/env.u)
        force,point,normal,separation,count,start=env.ball_finger_contacts.get_contact_data(env.cfg.dt)
        values.update(contact_force_N=force*normal/env.force_units,contact_point_m=point/env.u,
            contact_normal=normal,contact_separation_m=separation/env.u,contact_count=count,contact_start=start)
        # Own the current contact views before requesting another backend view.
        values={k:v.detach().clone() for k,v in values.items()}
        friction,friction_point,friction_count,friction_start=env.ball_finger_contacts.get_friction_data(env.cfg.dt)
        values.update({k:v.detach().clone() for k,v in dict(friction_force_N=friction/env.force_units,
            friction_point_m=friction_point/env.u,friction_count=friction_count,friction_start=friction_start).items()})
        meta=dict(phase='after_formal_evaluation_physics_call',episode_id=env.episode_id,
            completed_physics_calls=env.physics_ticks,time_since_reset_s=env.physics_ticks*env.cfg.dt,
            servo_command=dict(position_m=env.commanded_position_m.tolist(),aperture_m=env.commanded_aperture_m,yaw_rad=env.commanded_yaw),
            effective_action=np.asarray(action).tolist(),contact_buffers=buffers)
        shadow=None
        index=len(pending)+1
        contact=bool(buffers[0]['reported_contacts']>0 or int(values['contact_count'].sum().item())>0)
        if contact or (bridge.control==1 and index in [1,100,400]):
            shadow=reference_snapshot('after_formal_evaluation_physics_call')
            if contact:state['authoritative_contact_reference_frames']+=1
            else:state['actual_shadow_snapshots']+=1
        pending.append(dict(tensors=values,metadata=meta,reference_shadow=shadow,
            use_original_contact_reference=contact))

    def tick(action):
        bridge._tick(action)
        buffers=check_contact_buffers(env)
        if bridge.active:capture(action,buffers)

    def unpack():
        # One transfer per field; variable-capacity contact buffers retain
        # their original shapes and per-frame counts/starts.
        arrays={};shapes={}
        for name in pending[0]['tensors']:
            tensors=[row['tensors'][name] for row in pending]
            shapes[name]=[tuple(t.shape) for t in tensors]
            flat=torch.cat([t.reshape(-1) for t in tensors]).cpu()
            cursor=0;parts=[]
            for shape in shapes[name]:
                length=int(np.prod(shape));parts.append(flat[cursor:cursor+length].reshape(shape).numpy());cursor+=length
            arrays[name]=parts
        return arrays

    def contacts(arrays,index):
        position=arrays['object_position_m'][index];result=[]
        for edge in range(2):
            count=int(arrays['contact_count'][index][0,edge]);begin=int(arrays['contact_start'][index][0,edge])
            force=arrays['contact_force_N'][index][begin:begin+count]
            point=arrays['contact_point_m'][index][begin:begin+count]
            normal=arrays['contact_normal'][index][begin:begin+count]
            gap=arrays['contact_separation_m'][index][begin:begin+count]
            nf=int(arrays['friction_count'][index][0,edge]);sf=int(arrays['friction_start'][index][0,edge])
            friction=arrays['friction_force_N'][index][sf:sf+nf]
            fp=arrays['friction_point_m'][index][sf:sf+nf]
            torque=np.cross(point-position,force).sum(axis=0)+np.cross(fp-position,friction).sum(axis=0)
            sep=np.asarray(gap,dtype=float).reshape(-1);minimum=int(sep.argmin()) if len(sep) else None
            result.append(dict(count=count,minimum_separation_m=None if minimum is None else float(sep[minimum]),
                minimum_point_m=None if minimum is None else point[minimum].tolist(),
                minimum_normal=None if minimum is None else normal[minimum].tolist(),
                summed_force_n=(force.sum(axis=0)+friction.sum(axis=0)).tolist(),torque_about_object_com_nm=torque.tolist()))
        return result

    def check_shadow(actual,expected):
        gap=float(np.max(np.abs(np.asarray(actual['actual_outer_CAD_gap_m'])-expected['actual_outer_CAD_gap_m'])))
        same_mesh=actual['original_mesh_surface_intersection']==expected['original_mesh_surface_intersection']
        same_support=(abs(actual['support_plane_gap_m']-expected['support_plane_gap_m'])<=1e-10
            and (actual['support_plane_gap_m']>=-1e-7)==(expected['support_plane_gap_m']>=-1e-7)
            and actual['object_fully_inside_support_footprint']==expected['object_fully_inside_support_footprint'])
        same_state=actual['actual_post_state_for_completed_calls']==expected['actual_post_state_for_completed_calls']
        same_contact=actual['native_contact_samples']==expected['native_contact_samples']
        proof=dict(physics_call=actual['completed_physics_calls'],maximum_gap_error_m=gap,mesh_identical=same_mesh,
            support_identical=same_support,raw_state_identical=same_state,native_contact_summary_identical=same_contact)
        with (bridge.episode_dir/'private-buffered-shadow-comparisons.jsonl').open('a') as f:f.write(json.dumps(proof)+'\n')
        if not (gap<=1e-10 and same_mesh and same_support and same_state and same_contact):
            raise RuntimeError('Buffered full-rate QA live reference mismatch:'+json.dumps(proof))
        state['passed_shadow_snapshots']+=1

    def step(action):
        pending.clear();start=time.perf_counter()
        diagnostic=original_step(action)
        simulation_s=time.perf_counter()-start
        if not bridge.active:return diagnostic
        assert len(pending)==400,'Every actual physics tick must be retained'
        start=time.perf_counter();arrays=unpack();frames=[]
        raw_names=['object_position_m','object_quaternion_wxyz','object_velocity_m_s','object_omega_rad_s',
            'finger_body_positions_m','finger_body_quaternions_wxyz','finger_joint_position_m','finger_joint_velocity_m_s']
        for i,row in enumerate(pending):
            m=row['metadata']
            frames.append(dict(phase=m['phase'],episode_id=m['episode_id'],completed_physics_calls=m['completed_physics_calls'],
                time_since_reset_s=m['time_since_reset_s'],actual_post_state_for_completed_calls={k:arrays[k][i].tolist() for k in raw_names},
                servo_command=m['servo_command'],native_contact_samples=contacts(arrays,i),
                native_generation_phase='Backend contact-generation phase is not exposed; label records whether sampled before or after this exact _physics_tick call, not asserted contemporaneous narrowphase pose'))
        copies_s=time.perf_counter()-start
        # Retain all raw private fields, including variable-capacity contacts.
        torch.save(dict(arrays={k:[torch.from_numpy(a.copy()) for a in v] for k,v in arrays.items()},
            metadata=[row['metadata'] for row in pending],
            original_contact_snapshots=[row['reference_shadow'] if row['use_original_contact_reference'] else None for row in pending],
            captured_contact_buffers_not_authoritative_on_reference_fallback_frames=True),bridge.episode_dir/('private-full-rate-raw-control-%03d.pt'%bridge.control))
        start=time.perf_counter()
        snapshots=evaluate(geometry.model,geometry.cad,frames,env.cfg.ball_radius_m,env.support_manifest,
            env.support_top_z_m,_rotation,triangle_box_audit)
        geometry_s=time.perf_counter()-start
        for i,(snapshot,row) in enumerate(zip(snapshots,pending)):
            expected=row['reference_shadow']
            if row['use_original_contact_reference']:
                equal=snapshot['native_contact_samples']==expected['native_contact_samples']
                field='captured_contact_summaries_equal' if equal else 'captured_contact_summary_differences_retained'
                state[field]+=1
                comparison=dict(physics_call=expected['completed_physics_calls'],captured_native_contact_summary_equal=equal,
                    authoritative_QA='original_actual_live_reference_snapshot',full_physics_rate_retained=True)
                if state['captured_contact_summaries_equal']+state['captured_contact_summary_differences_retained']<=8:
                    comparison.update(captured_native_contact_samples=snapshot['native_contact_samples'],
                        original_native_contact_samples=expected['native_contact_samples'])
                with (bridge.episode_dir/'private-contact-reference-fallback.jsonl').open('a') as f:f.write(json.dumps(comparison)+'\n')
                # Use the original measured snapshot itself. No contact field,
                # geometry flag or task-success value is constructed as true.
                snapshots[i]=dict(expected,QA_execution='original_reference_contact_frame')
            elif expected is not None:check_shadow(snapshot,expected)
        q=bridge.last_qa;q['ticks']=len(snapshots)
        q['minimum_outer_CAD_gap_m']=min(min(s['actual_outer_CAD_gap_m']) for s in snapshots)
        q['minimum_support_gap_m']=min(s['support_plane_gap_m'] for s in snapshots)
        q['original_mesh_crossing_ticks']=sum(any(not x['clear'] for x in s['original_mesh_surface_intersection']) for s in snapshots)
        bridge.last_phase=snapshots[-1]
        bridge.trace.write(''.join(json.dumps(dict(episode_id=env.episode_id,control=bridge.control,
            effective_action=row['metadata']['effective_action'],after=snapshot,contact_buffers=row['metadata']['contact_buffers']))+'\n'
            for snapshot,row in zip(snapshots,pending)))
        state.update(controls=state['controls']+1,last_control=bridge.control,last_simulation_and_capture_wall_s=simulation_s,
            last_buffer_copy_and_contact_reconstruction_wall_s=copies_s,last_batch_geometry_wall_s=geometry_s,
            actual_retained_physics_ticks_in_control=len(snapshots))
        save();pending.clear()
        return diagnostic

    env._physics_tick=tick;env.step=step
    return state
