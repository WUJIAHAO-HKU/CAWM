"""Short-circuit already-ineligible training rows before causal NN screening.

The scientific trainer already requires both static conditions after screening.
For their conjunction, a false static condition cannot become admissible through
any NN output. No target value enters the observer or prediction. Eligible rows
still run the original observed-history screen, followed by the full objective.
"""
import json
import time
from pathlib import Path


def install(output, horizon):
    import joint_objective
    original = joint_objective.screen_neural_window
    counts = dict(calls=0, statically_rejected=0, original_screen_calls=0,
                  original_screen_wall_s=0., joint_forward_calls=0,
                  joint_forward_wall_s=0.)
    output = Path(output)

    def screen(model, episode, start, burn_in, device):
        counts['calls'] += 1
        frame = start + burn_in
        qa_ok = bool(episode['qa'][frame:frame+horizon].all())
        fit = episode['fit']['fit_valid'][frame+1:frame+horizon+1].bool()
        visible = episode['fit']['com_projection_visible'][frame+1:frame+horizon+1].bool().any(-1)
        target_ok = bool((fit & visible).any())
        if not (qa_ok and target_ok):
            counts['statically_rejected'] += 1
            result = False, dict(neural_readiness_evaluated=False,
                skip_reason='unchanged_static_QA_or_future_target_admission_is_false',
                no_future_label_passed_to_model=True)
        else:
            counts['original_screen_calls'] += 1
            started = time.monotonic()
            result = original(model, episode, start, burn_in, device)
            counts['original_screen_wall_s'] += time.monotonic() - started
        if counts['calls'] == 1 or counts['calls'] % 20 == 0:
            output.mkdir(parents=True, exist_ok=True)
            p = output / 'STATIC_TARGET_PRUNE.json'
            q = p.with_suffix('.tmp')
            q.write_text(json.dumps(dict(**counts,
                admission='same static_QA AND future_target_available AND original_neural_readiness',
                optimization='boolean short-circuit only; original NN/physics run for every statically eligible row',
                sampling_order_changed=False, neural_architecture_changed=False,
                training_targets_are_not_model_inputs=True), indent=2))
            q.replace(p)
        return result

    joint_objective.screen_neural_window = screen
    objective = joint_objective.full_joint_objective

    def timed_objective(*args, **kwargs):
        started = time.monotonic()
        result = objective(*args, **kwargs)
        model = args[0] if args else kwargs['model']
        if result[0] is None:
            def public_audit(value):
                import torch
                if torch.is_tensor(value):
                    return value.detach().cpu().tolist()
                if isinstance(value, dict):
                    return {k:public_audit(v) for k,v in value.items() if not k.endswith('_live')}
                if value is None or isinstance(value, (str,int,float,bool)):
                    return value
                return type(value).__name__
            physics = model.physics
            record = dict(epoch=time.time(),stats=result[2],input_source='model-estimated states and analytic solver diagnostics only',
                integrated=public_audit(getattr(physics,'last_integrated_physics_audit',None)),
                position=public_audit(getattr(physics,'last_position_audit',None)),
                residual=public_audit(getattr(physics,'last_load_aware_residual_audit',None)),
                baseline=public_audit(getattr(physics,'last_pressure_audit',None)))
            with (output/'JOINT_REJECTION_AUDIT.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
        counts['joint_forward_calls'] += 1
        counts['joint_forward_wall_s'] += time.monotonic() - started
        return result

    joint_objective.full_joint_objective = timed_objective
    return counts
