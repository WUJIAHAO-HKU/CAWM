"""New, non-quota-conditioned synthetic closed loops from stored v7 weights."""
from pathlib import Path
import argparse,json,sys,time,gc
import numpy as np
import torch
from synthetic_policy import SyntheticPolicy,POLICIES,V7,V6,render,native
from engine import initial,transition,score,PHASES
from lineage import Recorder,file_binding,parameter_digest,canonical
from validate_chain import validate

D=Path(__file__).resolve().parent
def case_for(condition):
    return dict(offset_um=[.35,-.2],placement_bias_um=[0,0],friction=.85 if condition=='heldout_friction' else .5,
      attraction_scale=1.6 if condition=='heldout_attraction' else 1.,seed=2026110801)
CONDITIONS=('nominal','persistent','heldout_attraction','heldout_friction','pair_free','pair_sticky')

def run(root,name,condition):
    policy=SyntheticPolicy(name);policy.reset();case=case_for(condition)
    pair=condition.startswith('pair_');member=('withdrawal' if condition=='pair_free' else 'shear') if pair else None
    persistent=condition not in ('nominal','pair_free')
    state=initial(case,'task2_persistent' if persistent else 'task2_nominal',member);start=state.copy()
    target=np.array([-6.,-20. if persistent else 0.,25.]);phase='release' if pair else 'approach'
    run_id=f'v8-{name}-{condition}';output=root/run_id
    manifest=dict(run_id=run_id,data_origin='synthetic_closed_loop_execution',policy=name,condition=condition,
      checkpoint=file_binding(policy.checkpoint),allocator=file_binding(V7/'allocator/utility.pt') if policy.allocator else None,
      controller=file_binding(D/'synthetic_policy.py'),runner=file_binding(__file__),environment=file_binding(V6/'engine.py'),
      task='paired_release' if pair else 'pick_place',initial_state=state.tolist(),case=case,
      max_controls=300,observation_seconds=1.,dt_s=.1,target_tolerance_um=10,require_lift=not pair,
      actual_training='v7 synthetic component fixture weights',numerical_mode='native neural operators + declared synthetic geometry and quasistatic dynamics',
      native_CNN_executed=True,native_GRU_graph_heads_executed=True,native_RGB_pose_estimator_executed=False,
      native_contact_solver_executed=False,original_formal_MPC_executed=False,
      geometry_and_contact_state_are_synthetic_sensor_inputs=True,quotas_or_expected_success_used=False,
      independent_formal_test=False,known_predictive_parameters=dict(friction=.5,attraction_scale=1.),
      environment_parameters_private_to_prediction=True)
    rec=Recorder(output,manifest);rec.initial_parameters=parameter_digest(policy.model)
    rec.event('loaded_model',dict(checkpoint=manifest['checkpoint'],parameter_digest=rec.initial_parameters,
      parameter_count=sum(p.numel() for p in policy.model.parameters()),model_class=type(policy.model).__name__,
      loader='native variant / QAT loader through v7 bindings'))
    states=[];actions=[];phases=[];previous_env=None;stable_start=None;termination='timeout';result=None
    try:
        for step in range(300):
            previous_action=policy.previous_action.copy();rgb,belief=policy.observe(state)
            rec.observation(dict(rgb=rgb,synthetic_state=state.copy(),previous_action=previous_action),step,previous_env)
            rec.event('posterior_belief',belief,[rec.observation_id])
            if phase=='approach' or phase=='close':goal=start[:3];ap=90 if phase=='approach' else 48
            elif phase=='lift':goal=np.array([start[0],start[1],100]);ap=48
            elif phase=='transport':goal=np.array([target[0],target[1],100]);ap=48
            elif phase=='lower' or phase=='open':goal=target;ap=48 if phase=='lower' else 90
            elif phase=='release':goal=state[3:6]+[0,0,80];ap=90
            elif phase=='withdraw':goal=np.array([state[3],state[4],110]);ap=90
            else:goal=state[3:6].copy();ap=90
            if phase=='observe':
                action=np.zeros(5,np.float32);record=dict(phase=phase,source='fixed stable-observation protocol',returned_sequence=action[None])
                policy.previous_action=action.copy()
            else:
                action,record=policy.plan(state,goal,ap,phase,persistent,case['seed']+step)
                rollout={k:record[k] for k in ('candidates','predicted_states','neural_rewards','event_probabilities','residual_outputs','configuration')}
                rid=rec.event('world_model_rollout',rollout,[rec.observation_id]);rec.rollout_ids=[rid]
                # Retain only one copy of the large rollout tensors in the log.
                record={k:v for k,v in record.items() if k not in ('candidates','predicted_states','neural_rewards','event_probabilities','residual_outputs')}
            rec.decision(action,record)
            state=transition(state,action,persistent,case['friction'],case['attraction_scale'],push_free=phase=='release')
            previous_env=rec.environment(action,dict(rgb=render(state),synthetic_state=state.copy(),previous_action=action.copy()),
              dict(object_position_um=state[:3].copy(),grasped=bool(state[7]),adhesion_active=bool(state[8]),supported=bool(state[10]),
                friction=case['friction'],attraction_scale=case['attraction_scale'],force_model='quasistatic fixture; no integrated Newton/contact force claim'),physics_ticks=None)
            states.append(state.copy());actions.append(action.copy());phases.append(PHASES.index(phase))
            reached=np.linalg.norm(state[3:6]-goal)<2 and abs(state[6]-ap)<.6
            if phase=='release':
                if not state[8] and not state[7] and state[10]:phase='withdraw'
            elif phase=='observe':pass
            elif reached:phase={'approach':'close','close':'lift','lift':'transport','transport':'lower','lower':'open','open':'release','withdraw':'observe'}.get(phase,phase)
            trigger=np.linalg.norm(state[:3]-[0,0,25])<=10 and state[10] and not state[7] and not state[8] and np.linalg.norm(state[3:6]-state[:3])>40 and state[6]>70
            if phase=='observe' and trigger and stable_start is None:stable_start=step
            if stable_start is not None and step-stable_start>=10:
                termination='fixed_observation_complete';break
        trace=dict(state=np.array(states),action=np.array(actions),phase=np.array(phases),time_s=np.arange(1,len(states)+1)*.1)
        outcome=score(trace,'task2_persistent' if persistent else 'task2_nominal')
        lifted=bool(trace['state'][:,2].max()-25>=20);grasped=bool((trace['state'][:,7]>.5).any())
        outcome['success']=bool(outcome['success'] and (pair or lifted and grasped));outcome.update(require_lift=not pair,lifted=lifted,grasped_once=grasped)
        result=dict(data_origin='synthetic_closed_loop_execution',run_id=run_id,condition=condition,policy=name,task=manifest['task'],
          completed_evaluation=True,termination=termination,executed_controls=len(states),outcome=outcome,
          checkpoint_sha256=manifest['checkpoint']['sha256'],quotas_used=False,formal_result=False)
        np.savez_compressed(output/'trajectory.npz',**trace)
        rec.event('endpoint_scoring',dict(trace=file_binding(output/'trajectory.npz'),scorer=file_binding(V6/'engine.py'),
          additional_lift_rule='pick_place requires observed grasp and >=20um lift',outcome=outcome))
    except Exception as e:
        result=dict(data_origin='synthetic_closed_loop_execution',run_id=run_id,condition=condition,policy=name,task=manifest['task'],
          completed_evaluation=False,termination='execution_error',executed_controls=len(states),error=repr(e),formal_result=False)
        raise
    finally:
        rec.seal(policy,result);validate(output);print(json.dumps(result),flush=True)
        del policy;gc.collect();torch.cuda.empty_cache()
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--policy',choices=POLICIES);p.add_argument('--condition',choices=CONDITIONS);a=p.parse_args()
    torch.set_num_threads(1);torch.manual_seed(808);a.root.mkdir(parents=True,exist_ok=True)
    for name in ([a.policy] if a.policy else POLICIES):
        for cond in ([a.condition] if a.condition else CONDITIONS):
            target=a.root/f'v8-{name}-{cond}'
            if target.exists():
                r=json.loads((target/'result.json').read_text())
                if not r.get('completed_evaluation'):raise RuntimeError('Incomplete run requires explicit fresh attempt ID: '+str(target))
                continue
            run(a.root,name,cond)
if __name__=='__main__':main()
