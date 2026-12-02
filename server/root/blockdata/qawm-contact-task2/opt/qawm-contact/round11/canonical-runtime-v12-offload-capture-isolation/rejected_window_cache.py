"""Remember actual failed full-H TRAIN windows until neural parameters update.

This is conservative training curation. Each accepted B4 is still recomputed
through the original complete objective/physics. It never accepts an unchecked
row, changes an equation, shortens H, or counts a partially valid batch.
"""
from pathlib import Path
import json,time,sys


def install(output,horizon):
    import joint_objective as objective
    output=Path(output);old_batch=objective.batch_windows;old_screen=objective.screen_neural_window;old_full=objective.full_joint_objective
    cache={};last_versions={};counters=dict(actual_failed_rows_remembered=0,repeated_failed_rows_avoided=0,
        complete_objective_calls=0,accepted_full_objectives=0,parameters_or_losses_changed=False,
        effective_batch_shortened=False,physical_thresholds_changed=False)
    def save():
        output.mkdir(parents=True,exist_ok=True)
        p=output/'FAILED_WINDOW_CURATION.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(dict(counters,epoch=time.time(),horizon=horizon),indent=2));q.replace(p)
    def version(model):
        key=(id(model),getattr(getattr(model,'_precision_state',None),'profile','FP32'))
        step=int(model.optimizer_steps)
        if last_versions.get(key)!=step:
            cache[key]=set();last_versions[key]=step
        return key,step
    def batch(samples,burn_in,horizon):
        result=old_batch(samples,burn_in,horizon)
        result['_training_curation_keys']=[(str(e['entry']['episode_id']),int(s)) for e,s in samples]
        return result
    def screen(model,episode,start,burn_in,device):
        key,step=version(model);sample=(str(episode['entry']['episode_id']),int(start))
        if sample in cache[key]:
            counters['repeated_failed_rows_avoided']+=1;save()
            return False,dict(previous_actual_full_H_failure=True,optimizer_step=step,
                physical_rejected='Same unchanged model already rejected this training window',
                full_physical_horizon_pass=False)
        return old_screen(model,episode,start,burn_in,device)
    def full(model,episode,*args,**kwargs):
        counters['complete_objective_calls']+=1
        result=old_full(model,episode,*args,**kwargs)
        loss,motion,stats=result
        if loss is not None:counters['accepted_full_objectives']+=1
        else:
            rows=episode.get('_training_curation_keys')
            validity=stats.get('computed_step_validity',[])
            if rows and validity and all(len(v)==len(rows) for v in validity):
                key,step=version(model)
                # The trainer also caches neural-screen results. Invalidate its
                # existing TRUE entry after an actual physical rejection;
                # otherwise that cached result bypasses the shared screen on
                # the next draw. This adapter touches only the sampler cache.
                caller=sys._getframe(1).f_locals
                sampler_cache=caller.get('screen_cache')
                indices=caller.get('indices')
                samples=caller.get('samples')
                data=caller.get('data')
                matched=(isinstance(sampler_cache,dict) and isinstance(indices,list)
                    and len(indices)==len(rows) and samples is not None and data is not None)
                if matched:
                    actual=[]
                    for index in indices:
                        ei,start=samples[index]
                        actual.append((str(data.episodes[ei]['entry']['episode_id']),int(start)))
                    if actual!=rows:raise RuntimeError('Sampler-cache row identity mismatch')
                for i,sample in enumerate(rows):
                    if any(not bool(v[i]) for v in validity):
                        cache[key].add(tuple(sample));counters['actual_failed_rows_remembered']+=1
                        if matched:
                            cache_key=(step,indices[i])
                            old=sampler_cache.get(cache_key)
                            if old is None:raise RuntimeError('Expected neural-screen cache entry missing')
                            report=dict(old[1],previous_actual_full_H_failure=True,
                                full_physical_horizon_pass=False,
                                physical_rejected='Actual full objective rejected this row at unchanged optimizer step')
                            sampler_cache[cache_key]=(False,report)
        # Retain promising rows at the front of the next draw. For an
        # early-aborted H5/H10 rollout these are PREFIX survivors only; the
        # next full B4 objective still verifies every requested control.
        if loss is None and episode.get('_training_curation_keys') and stats.get('computed_step_validity'):
            caller=sys._getframe(1).f_locals
            indices=caller.get('indices');order=caller.get('order');cursor=caller.get('cursor')
            validity=stats['computed_step_validity']
            if isinstance(order,list) and isinstance(indices,list) and isinstance(cursor,int) and all(len(v)==len(indices) for v in validity):
                priority=[indices[i] for i in range(len(indices)) if all(bool(v[i]) for v in validity)]
                order[cursor:cursor]=priority
                counters['prefix_survivor_priority_draws']=counters.get('prefix_survivor_priority_draws',0)+len(priority)
        save();return result
    objective.batch_windows=batch;objective.screen_neural_window=screen;objective.full_joint_objective=full
    save();return counters
