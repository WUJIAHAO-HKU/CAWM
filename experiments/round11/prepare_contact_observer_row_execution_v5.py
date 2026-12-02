"""Execute each posterior row identically to deployed B1 observations."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'contact_consistent_rgb_observer_v4.py').read_text(encoding='utf-8')
start=text.index('    def posterior_observe(*args,**kwargs):')
end=text.index('    receipt=dict(',start)
body='''    def posterior_observe(observation,previous=None,*,initial_velocity_is_known_zero=False):
        from world_prior_observer import _subset
        B=len(observation.rgb)
        def one(obs,old):
            planner_imagine=model.imagine
            model.imagine=posterior_imagine
            try:return original_observe(obs,old,initial_velocity_is_known_zero=initial_velocity_is_known_zero)
            finally:model.imagine=planner_imagine
        if B==1:return one(observation,previous)
        if tracker is None or not hasattr(tracker,'trackers'):
            raise RuntimeError('Batched posterior requires explicit independent tracker rows')
        if previous is None:row_trackers=[None]*B
        else:
            if len(tracker.trackers)!=B:raise RuntimeError('Posterior history/tracker batch differs')
            row_trackers=list(tracker.trackers)
        predictions=[];row_records=[];tracking_records=[];velocity_audits=[];prior_audits=[]
        for row in range(B):
            index=torch.tensor([row],device=observation.rgb.device,dtype=torch.long)
            tracker.trackers=[] if previous is None else [row_trackers[row]]
            predictions.append(one(_subset(observation,index),None if previous is None else _subset(previous,index)))
            row_trackers[row]=tracker.trackers[0]
            row_records.append(receipt['records'][-1])
            tracking_records.append(tracker.records[-1])
            velocity_audits.append(dict(model.last_object_velocity_audit))
            prior_audits.append(dict(model.last_world_prior_observation_audit))
        tracker.trackers=row_trackers
        tracker.records.append(dict(batch=B,independent_rows=True,posterior_microbatch=1,rows=tracking_records))
        receipt['records'].append(dict(rejected_current_RGB_pose=[r['rejected_current_RGB_pose'][0] for r in row_records],
            estimated_CAD_gaps_m=[r['estimated_CAD_gaps_m'][0] for r in row_records],
            posterior_microbatch=1,effective_training_batch_unchanged=True,rows=row_records))
        # Audit tensors follow the same row ordering as the full belief.
        for name,rows in [('last_object_velocity_audit',velocity_audits),('last_world_prior_observation_audit',prior_audits)]:
            merged={}
            for key in rows[0]:
                values=[v[key] for v in rows]
                if torch.is_tensor(values[0]):merged[key]=torch.cat(values,0) if values[0].ndim else torch.stack(values)
                elif key in ['extra_full_control_rollouts','wall_s']:merged[key]=sum(values)
                elif all(v==values[0] for v in values):merged[key]=values[0]
                else:merged[key]=values
            setattr(model,name,merged)
        return merge_predictions(predictions)
'''
text=text[:start]+body+text[end:]
text=text.replace('posterior_full_H1_physics_microbatch=1,effective_training_batch_unchanged=True,','posterior_full_H1_physics_microbatch=1,posterior_neural_microbatch=1,effective_training_batch_unchanged=True,')
compile(text,'contact_consistent_rgb_observer_v5.py','exec');(HERE/'contact_consistent_rgb_observer_v5.py').write_text(text,encoding='utf-8')
stage=(HERE/'stage_batched_observer_CPU_v3.py').read_text(encoding='utf-8')
stage=stage.replace('batched-contact-observer-CPU-v3','batched-contact-observer-CPU-v4').replace('contact_consistent_rgb_observer_v4','contact_consistent_rgb_observer_v5').replace('CPU_CHECK_V3_DEPLOY','CPU_CHECK_V4_DEPLOY')
compile(stage,'stage_batched_observer_CPU_v4.py','exec');(HERE/'stage_batched_observer_CPU_v4.py').write_text(stage,encoding='utf-8')
print('Prepared posterior microbatch1; all model modules, weights and effectiveB4 retained.')
