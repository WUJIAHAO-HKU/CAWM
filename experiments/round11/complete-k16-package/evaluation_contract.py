"""Readiness and split rules; import never starts Torch, CUDA or an SDK."""
import hashlib
import json
import math
from pathlib import Path

FIXED_BUDGET = dict(horizon=10,candidates=128,iterations=2,noise_std=.35,
                    temperature=1.,discount=.99,profile='FP32')
PHASE_BUDGET = dict(grounding=1000,H1=100,H5=100,H10=100)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()


def verify_file(binding):
    if not isinstance(binding,dict) or not binding.get('path') or not binding.get('sha256'):
        raise ValueError('needs_bindings: explicit frozen path and SHA required')
    if sha(binding['path'])!=binding['sha256']:
        raise ValueError('Frozen binding changed:'+str(binding['path']))
    return Path(binding['path']).resolve()


def atomic_json(path,data):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data,indent=2));temp.replace(path)


def validate_plan(plan,training_contract):
    if plan['budget']!=FIXED_BUDGET:
        raise ValueError('Architecture comparison must use FP32 MPPI H10/K128/I2')
    if plan['decisions']!=300 or plan['stable_tail_controls']!=10:
        raise ValueError('Frozen Task2 endpoint horizon changed')
    if plan['variant'] not in ('M0','A1','A2','A3') or plan['fitting_seed'] not in (0,1,2):
        raise ValueError('Explicit trained variant/seed required')
    seeds=plan['episode_seeds']
    if len(set(seeds))!=len(seeds) or not seeds:
        raise ValueError('Attempt catalogue must have unique registered seeds')
    split=plan['split'];data=training_contract['data']
    if split=='final_test':
        if seeds!=data['final_closed_loop_seeds'] or len(seeds)!=128:
            raise ValueError('All128 preregistered fresh seeds required per checkpoint')
        if not plan.get('selection_receipt'):
            raise ValueError('Freeze selection/qualification before final-test access')
    elif split=='validation':
        if [str(x) for x in seeds]!=list(map(str,data['validation_reserved'])):
            raise ValueError('Only registered validation groups may qualify the package')
    else:
        raise ValueError('Evaluation split must be validation or final_test')
    forbidden=set(map(str,data['training']+data['development_only']+data['prediction_test_reserved']))
    if forbidden.intersection(map(str,seeds)):
        raise ValueError('Reset-group overlap with train/development/prediction-test')
    if plan.get('early_success_stop') is not False or plan.get('scripted_action_fallback') is not False:
        raise ValueError('No early-success stop or coded task-action fallback')
    return dict(split=split,registered_attempts=len(seeds),budget=FIXED_BUDGET)


def validate_complete_checkpoint(payload,plan):
    protocol=payload.get('training_protocol',{})
    if payload.get('architecture')!=plan.get('expected_architecture'):
        raise ValueError('Checkpoint architecture differs from explicitly frozen context model')
    if payload.get('quantization_architecture'):
        raise ValueError('This fixed architecture evaluator is the complete FP32 comparison')
    if protocol.get('formal') is not True or protocol.get('variant_id','M0')!=plan['variant']:
        raise ValueError('A complete formal checkpoint of the named variant is required')
    if protocol.get('seed')!=plan['fitting_seed'] or protocol.get('all_active_learned_modules_trainable') is not True:
        raise ValueError('Seed/trainability contract mismatch')
    if payload.get('resume',{}).get('phase_updates')!=PHASE_BUDGET:
        raise ValueError('Formal float model has not completed every fixed training budget')
    state=payload['state_dict']
    if int(state['world_optimizer_steps'])!=300 or int(state['perception_optimizer_steps'])!=1000:
        raise ValueError('Actual optimizer counters disagree with the complete phase budget')
    expected=dict(model_source_manifest_sha256=plan['model_source']['sha256'],
                  runtime_manifest_sha256=plan['runtime']['sha256'],
                  dataset_manifest_sha256=plan['train_dataset']['sha256'])
    for key,value in expected.items():
        if protocol.get(key)!=value:
            raise ValueError('Checkpoint binding mismatch:'+key)
    return dict(complete_phase_updates=PHASE_BUDGET,world_updates=300,grounding_updates=1000)


def wilson(successes,total,z=1.959963984540054):
    if total<=0:return None
    p=successes/total;d=1+z*z/total
    center=(p+z*z/(2*total))/d
    radius=z*math.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return [center-radius,center+radius]


def aggregate_attempts(records,registered_seeds):
    by={r['episode_seed']:r for r in records}
    if len(by)!=len(records) or any(seed not in registered_seeds for seed in by):
        raise ValueError('Duplicate or unregistered attempt')
    # Until all seeds finish this is a partial ledger, never a completed SR.
    outcomes={}
    for row in records:
        outcomes[row['outcome']]=outcomes.get(row['outcome'],0)+1
    success=sum(r.get('success') is True for r in records)
    return dict(registered_attempts=len(registered_seeds),actual_attempts=len(records),
                pending_attempts=len(registered_seeds)-len(records),successful_attempts=success,
                completed_catalogue=len(records)==len(registered_seeds),outcomes=outcomes,
                SR=success/len(registered_seeds) if len(records)==len(registered_seeds) else None,
                Wilson95CI=wilson(success,len(registered_seeds)) if len(records)==len(registered_seeds) else None,
                all_QA_planning_perception_infrastructure_failures_retained=True)
