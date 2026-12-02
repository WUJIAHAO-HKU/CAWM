"""Stop inference after every candidate has an invalid physical prefix.

No remaining future state is invented. The returned rollout can be shorter
than the requested horizon only when every trajectory is already rejected.
Valid trajectories and every training rollout retain the original computation.
"""
from pathlib import Path
import hashlib,inspect,sys,textwrap


def install_model(model):
    owner=next((cls for cls in type(model).__mro__ if 'imagine' in cls.__dict__ and
                'prefix=prefix&flag' in inspect.getsource(cls.__dict__['imagine'])),None)
    if owner is None:raise RuntimeError('Original full physical-prefix rollout not found')
    if getattr(owner,'_exact_infeasible_prefix_pruning',False):
        raise RuntimeError('Use a fresh model process')
    original=owner.__dict__['imagine'];source=textwrap.dedent(inspect.getsource(original))
    anchor='        states.append(state);beliefs.append(current)'
    assert source.count(anchor)==1
    source=source.replace(anchor,anchor+'\n        if not self.training and not bool(prefix.any()):break',1)
    anchor='    return VisualPrediction(*columns,states,beliefs,current)'
    assert source.count(anchor)==1
    source=source.replace(anchor,
        "    output=VisualPrediction(*columns,states,beliefs,current)\n"
        "    output.requested_horizon=int(actions.shape[1])\n"
        "    output.pruned_all_prefix_invalid=len(results)<actions.shape[1]\n"
        "    if output.pruned_all_prefix_invalid and bool(prefix.any()):raise RuntimeError('A valid trajectory was pruned')\n"
        "    return output",1)
    namespace=dict(original.__globals__)
    exec(compile(source,'<qawm-exact-infeasible-prefix-pruning>','exec'),namespace)
    owner.imagine=namespace['imagine'];owner._exact_infeasible_prefix_pruning=True
    return dict(schema='qawm-exact-infeasible-prefix-pruning-v1',
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                valid_and_training_trajectories_unchanged=True,
                remaining_states_for_rejected_trajectories_not_fabricated=True)


def install_scores(planner):
    module=next(sys.modules[cls.__module__] for cls in type(planner).__mro__
                if cls.__module__ in sys.modules and hasattr(sys.modules[cls.__module__],'trajectory_scores'))
    original=module.trajectory_scores
    def score(pred,budget):
        if not getattr(pred,'pruned_all_prefix_invalid',False):return original(pred,budget)
        import torch
        # Earlier feasible steps do not make a whole prefix feasible.
        # A candidate survives only if every evaluated step is feasible.
        surviving_prefix=pred.feasible.reshape(len(pred.reward),-1).bool().all(-1)
        if pred.requested_horizon!=budget.horizon or bool(surviving_prefix.any()):
            raise RuntimeError('Invalid prefix-pruning evidence')
        return pred.reward.new_full((len(pred.reward),),-float('inf')),torch.zeros(len(pred.reward),device=pred.reward.device,dtype=torch.bool)
    module.trajectory_scores=score
