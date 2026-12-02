"""Compare reference/accelerated MPPI once on the same real public belief.

No action is sent during this check. The generator and warm sequence are
restored before accelerated planning. A mismatch aborts execution.
"""
from pathlib import Path
import gc,json,time
import torch


def install(policy,reference_physics,receipt_path):
    planner=policy.planner;model=policy.model;original=planner.plan
    path=Path(receipt_path);done=False
    policy._executor_agreement_ran=False
    def save(record):
        path.parent.mkdir(parents=True,exist_ok=True)
        t=path.with_suffix('.tmp');t.write_text(json.dumps(record,indent=2)+'\n');t.replace(path)
    def sync():
        device=next(model.parameters()).device
        if device.type=='cuda':torch.cuda.synchronize(device)
    def checked(belief,*,budget=None,generator=None):
        nonlocal done,reference_physics
        policy._executor_agreement_ran=False
        if done:return original(belief,budget=budget,generator=generator)
        if generator is None:raise RuntimeError('Explicit MPPI generator required for matched execution check')
        policy._executor_agreement_ran=True
        initial_rng=generator.get_state().clone()
        warm=None if planner._warm_sequence is None else planner._warm_sequence.detach().clone()
        accelerated=model.physics;reference_record=None;reference_action=None;reference_error=None
        sync();started=time.perf_counter()
        try:
            model.physics=reference_physics
            reference_action,reference_record=original(belief,budget=budget,generator=generator)
        except Exception as error:
            reference_error=error;reference_record=getattr(error,'record',None)
        finally:
            sync();reference_s=time.perf_counter()-started
            model.physics=accelerated;generator.set_state(initial_rng);planner._warm_sequence=warm
        if reference_error is not None and reference_record is None:
            save(dict(phase='reference_failed',error=repr(reference_error),reference_wall_s=reference_s,
                executed_actions=0,model_architecture_changed=False))
            raise reference_error
        # The comparison needs only the returned small action tensor and CPU
        # record. The reference's private CUDA graph pools must not remain
        # resident while the deployed engine captures its own workspaces.
        reference_memory_before_release=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
        reference_physics=None;policy._reference_physics=None
        gc.collect();torch.cuda.empty_cache();sync()
        memory_after_reference_release=dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved())
        sync();started=time.perf_counter();accelerated_error=None;action=None;record=None
        try:action,record=original(belief,budget=budget,generator=generator)
        except Exception as error:accelerated_error=error;record=getattr(error,'record',None)
        sync();accelerated_s=time.perf_counter()-started
        equal=False;difference=None;flags_equal=False
        if record is not None and reference_record is not None:
            left=[x['feasible'] for x in reference_record.get('iterations',[])]
            right=[x['feasible'] for x in record.get('iterations',[])]
            flags_equal=left==right and reference_record.get('returned_feasible')==record.get('returned_feasible')
            if reference_error is None and accelerated_error is None:
                difference=float((reference_action-action).abs().max())
                equal=flags_equal and difference<=5e-6
            elif reference_error is not None and accelerated_error is not None:
                equal=flags_equal and reference_record.get('outcome')==record.get('outcome')
        receipt=dict(phase='accepted' if equal else 'rejected',reference_wall_s=reference_s,
            reference_workspace_released_before_accelerated=True,
            reference_memory_before_release=reference_memory_before_release,
            memory_after_reference_release=memory_after_reference_release,
            accelerated_wall_s=accelerated_s,max_action_difference=difference,candidate_and_mean_feasibility_equal=flags_equal,
            reference_error=None if reference_error is None else repr(reference_error),
            accelerated_error=None if accelerated_error is None else repr(accelerated_error),
            reference_record=reference_record,accelerated_record=record,
            exact_same_belief_generator_and_warm_sequence=True,executed_actions_during_check=0,
            scope='Completed teacher first native development planning input; first policy timing includes this calibration',
            formal_task_success_claimed=False)
        save(receipt)
        if not equal:raise RuntimeError('Accelerated/reference full MPPI agreement rejected; no action executed')
        done=True;reference_physics=None;policy._reference_physics=None
        if accelerated_error is not None:raise accelerated_error
        record['executor_agreement']=dict(accepted=True,receipt=str(path),reference_wall_s=reference_s,
            accelerated_wall_s=accelerated_s,first_policy_timing_includes_preflight=True)
        return action,record
    planner.plan=checked
    return checked
