"""Read-only model receipts for development showcase; no RNG or extra rollout."""
from pathlib import Path
import dataclasses,time,json


def install(policy,output):
    import torch
    output=Path(output);output.mkdir(exist_ok=True)
    observe,imagine=policy.model.observe,policy.model.imagine
    current={};overhead=[]
    def tensor(value):
        return value.detach().cpu().clone() if torch.is_tensor(value) else None
    def physical(state):
        return {f.name:tensor(getattr(state,f.name)) for f in dataclasses.fields(state)
                if torch.is_tensor(getattr(state,f.name))}
    def measured_observe(*args,**kwargs):
        result=observe(*args,**kwargs);start=time.perf_counter()
        names=('hidden','graph_nodes','graph_edges','event_logits','object_confidence',
               'goal_confidence','goal_position_m','uncertainty','geometry_valid')
        current['belief']={k:tensor(getattr(result,k,None)) for k in names}
        current['belief']['physical']=physical(result.physical)
        overhead.append(time.perf_counter()-start)
        return result
    def measured_imagine(belief,actions,*args,**kwargs):
        result=imagine(belief,actions,*args,**kwargs);start=time.perf_counter()
        names=('object_position_m','object_quaternion_wxyz','contact_probability',
               'event_probability','reward','uncertainty','residual_impulse','step_validity')
        receipt={k:tensor(getattr(result,k,None)) for k in names}
        receipt.update(actions=tensor(actions),states=[physical(s) for s in result.states],
            requested_horizon=int(actions.shape[1]),
            truncated_after_invalid_prefix=bool(getattr(result,'pruned_all_prefix_invalid',False)))
        current.setdefault('rollouts',[]).append(receipt)
        overhead.append(time.perf_counter()-start)
        return result
    policy.model.observe=measured_observe;policy.model.imagine=measured_imagine
    def begin(control):
        current.clear();overhead.clear();current['control']=int(control)
    def finish(record=None,error=None):
        start=time.perf_counter()
        current.update(planner_record=record,error=error,scope='actual development model tensors; no extra forward pass',
            hidden_vector_is_not_semantic_attention=True,
            contact_events_are_probabilities_not_measured_contact=True,
            model_weights_and_rng_unchanged=True)
        torch.save(current,output/('model-%03d.pt'%current['control']))
        elapsed=sum(overhead)+time.perf_counter()-start
        with (output/'capture-overhead.jsonl').open('a') as f:
            f.write(json.dumps(dict(control=current['control'],wall_s=elapsed,
                inference_timing_includes_in_call_tensor_copy=True,
                standalone_paper_latency_claim=False))+'\n')
        current.clear()
    return dict(begin=begin,finish=finish,
        disclosure=dict(actual_tensors_only=True,extra_model_forward_passes=0,
            added_neural_parameters=0,policy_rng_calls=0,development_video_only=True,
            never_use_recording_trial_for_standalone_latency=True))
