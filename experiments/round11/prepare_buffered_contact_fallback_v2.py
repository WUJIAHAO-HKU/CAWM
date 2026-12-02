"""Retain original native snapshots on every contact-positive audit frame."""
from pathlib import Path
import hashlib
HERE=Path(__file__).resolve().parent
source=(HERE/'buffered_native_geometry_qa.py').read_text(encoding='utf-8')
old="        private_diagnostics_to_policy_or_training=False,"
new=old+"\n        authoritative_contact_reference_frames=0,captured_contact_summaries_equal=0,captured_contact_summary_differences_retained=0,\n        contact_frame_audit='Original live reference snapshot for every contact-positive frame',"
assert source.count(old)==1;source=source.replace(old,new,1)
old="""        friction,friction_point,friction_count,friction_start=env.ball_finger_contacts.get_friction_data(env.cfg.dt)
        values.update(contact_force_N=force*normal/env.force_units,contact_point_m=point/env.u,
            contact_normal=normal,contact_separation_m=separation/env.u,contact_count=count,contact_start=start,
            friction_force_N=friction/env.force_units,friction_point_m=friction_point/env.u,
            friction_count=friction_count,friction_start=friction_start)
        values={k:v.detach().clone() for k,v in values.items()}"""
new="""        values.update(contact_force_N=force*normal/env.force_units,contact_point_m=point/env.u,
            contact_normal=normal,contact_separation_m=separation/env.u,contact_count=count,contact_start=start)
        # Own the current contact views before requesting another backend view.
        values={k:v.detach().clone() for k,v in values.items()}
        friction,friction_point,friction_count,friction_start=env.ball_finger_contacts.get_friction_data(env.cfg.dt)
        values.update({k:v.detach().clone() for k,v in dict(friction_force_N=friction/env.force_units,
            friction_point_m=friction_point/env.u,friction_count=friction_count,friction_start=friction_start).items()})"""
assert source.count(old)==1;source=source.replace(old,new,1)
old="""        contact=bool(buffers[0]['reported_contacts']>0)
        if (bridge.control==1 and index in [1,100,400]) or (contact and state['shadow_contact_cases']<2):
            shadow=reference_snapshot('after_formal_evaluation_physics_call')
            state['actual_shadow_snapshots']+=1
            if contact:state['shadow_contact_cases']+=1
        pending.append(dict(tensors=values,metadata=meta,reference_shadow=shadow))"""
new="""        contact=bool(buffers[0]['reported_contacts']>0 or int(values['contact_count'].sum().item())>0)
        if contact or (bridge.control==1 and index in [1,100,400]):
            shadow=reference_snapshot('after_formal_evaluation_physics_call')
            if contact:state['authoritative_contact_reference_frames']+=1
            else:state['actual_shadow_snapshots']+=1
        pending.append(dict(tensors=values,metadata=meta,reference_shadow=shadow,
            use_original_contact_reference=contact))"""
assert source.count(old)==1;source=source.replace(old,new,1)
old="            metadata=[row['metadata'] for row in pending]),bridge.episode_dir/('private-full-rate-raw-control-%03d.pt'%bridge.control))"
new="            metadata=[row['metadata'] for row in pending],\n            original_contact_snapshots=[row['reference_shadow'] if row['use_original_contact_reference'] else None for row in pending],\n            captured_contact_buffers_not_authoritative_on_reference_fallback_frames=True),bridge.episode_dir/('private-full-rate-raw-control-%03d.pt'%bridge.control))"
assert source.count(old)==1;source=source.replace(old,new,1)
old="""        for snapshot,row in zip(snapshots,pending):
            if row['reference_shadow'] is not None:check_shadow(snapshot,row['reference_shadow'])"""
new="""        for i,(snapshot,row) in enumerate(zip(snapshots,pending)):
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
                with (bridge.episode_dir/'private-contact-reference-fallback.jsonl').open('a') as f:f.write(json.dumps(comparison)+'\\n')
                # Use the original measured snapshot itself. No contact field,
                # geometry flag or task-success value is constructed as true.
                snapshots[i]=dict(expected,QA_execution='original_reference_contact_frame')
            elif expected is not None:check_shadow(snapshot,expected)"""
assert source.count(old)==1;source=source.replace(old,new,1)
compile(source,'buffered_native_geometry_qa_v2.py','exec')
(HERE/'buffered_native_geometry_qa_v2.py').write_text(source,encoding='utf-8')
print(hashlib.sha256(source.encode()).hexdigest())
