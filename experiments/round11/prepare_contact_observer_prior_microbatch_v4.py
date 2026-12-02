"""Use complete per-row H1 process priors without changing effective batch."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'contact_consistent_rgb_observer_v3.py').read_text(encoding='utf-8')
anchor='    def posterior_observe(*args,**kwargs):\n'
assert text.count(anchor)==1
insert='''    def merge_predictions(values):
        from dataclasses import fields,is_dataclass
        first=values[0]
        if torch.is_tensor(first):return torch.cat(values,0)
        if is_dataclass(first):
            return type(first)(**{f.name:merge_predictions([getattr(v,f.name) for v in values]) for f in fields(first)})
        if isinstance(first,list):return [merge_predictions([v[i] for v in values]) for i in range(len(first))]
        if first is None and all(v is None for v in values):return None
        raise TypeError('Undeclared world-prior output field')
    def posterior_imagine(belief,actions,*args,**kwargs):
        # Only the selected missing-measurement H1 priors use microbatch1.
        # Candidate planning and the declared effective training batch do not.
        if len(actions)==1:return full_world_imagine(belief,actions,*args,**kwargs)
        from world_prior_observer import _subset
        predictions=[]
        for row in range(len(actions)):
            index=torch.tensor([row],device=actions.device,dtype=torch.long)
            predictions.append(full_world_imagine(_subset(belief,index),actions[row:row+1],*args,**kwargs))
        return merge_predictions(predictions)
'''
text=text.replace(anchor,insert+anchor,1)
text=text.replace('        model.imagine=full_world_imagine','        model.imagine=posterior_imagine',1)
text=text.replace("        negative_gap_tolerance_m=negative_gap_tolerance_m,", "        posterior_full_H1_physics_microbatch=1,effective_training_batch_unchanged=True,\n        negative_gap_tolerance_m=negative_gap_tolerance_m,",1)
compile(text,'contact_consistent_rgb_observer_v4.py','exec');(HERE/'contact_consistent_rgb_observer_v4.py').write_text(text,encoding='utf-8')
stage=(HERE/'stage_batched_observer_CPU_v2.py').read_text(encoding='utf-8')
stage=stage.replace('batched-contact-observer-CPU-v2','batched-contact-observer-CPU-v3').replace('contact_consistent_rgb_observer_v3','contact_consistent_rgb_observer_v4').replace('CPU_CHECK_V2_DEPLOY','CPU_CHECK_V3_DEPLOY')
compile(stage,'stage_batched_observer_CPU_v3.py','exec');(HERE/'stage_batched_observer_CPU_v3.py').write_text(stage,encoding='utf-8')
print('Prepared complete H1 prior microbatch1; candidate bank and effective batch unchanged.')
