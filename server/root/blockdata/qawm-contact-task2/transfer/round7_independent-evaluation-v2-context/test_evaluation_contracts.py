"""Small CPU semantic contracts. No model/SDK/performance evaluation."""
import copy
import json
from pathlib import Path
import pytest
from evaluation_contract import FIXED_BUDGET,aggregate_attempts,validate_plan
from episode_runner import run_catalogue,run_episode


def fixture():
    train=dict(data=dict(training=['601','602','603','604'],development_only=['501'],
                        prediction_test_reserved=['801'],validation_reserved=['701','702'],
                        final_closed_loop_seeds=list(range(1001,1129))))
    plan=dict(budget=FIXED_BUDGET.copy(),decisions=300,stable_tail_controls=10,variant='M0',fitting_seed=0,
              split='final_test',episode_seeds=list(range(1001,1129)),selection_receipt={'path':'frozen'},
              early_success_stop=False,scripted_action_fallback=False)
    return train,plan


def test_final_exact128_and_no_budget_or_seed_substitution():
    train,plan=fixture();assert validate_plan(plan,train)['registered_attempts']==128
    for key,value in [('episode_seeds',plan['episode_seeds'][:-1]),('budget',{**FIXED_BUDGET,'candidates':4}),('early_success_stop',True)]:
        altered=copy.deepcopy(plan);altered[key]=value
        with pytest.raises(ValueError):validate_plan(altered,train)


def test_all_failure_types_remain_in_registered_denominator():
    rows=[dict(episode_seed=1,success=True,outcome='success'),dict(episode_seed=2,success=False,outcome='native_QA_failure'),
          dict(episode_seed=3,success=False,outcome='planning_or_perception_failure'),dict(episode_seed=4,success=False,outcome='bridge_or_reset_failure')]
    assert aggregate_attempts(rows,[1,2,3,4])['SR']==.25
    assert aggregate_attempts(rows[:2],[1,2,3,4])['SR'] is None


class Policy:
    def reset(self,seed):self.seen=[]
    def act(self,observation):
        assert set(observation)=={'rgb','public_robot_state'}
        self.seen.append(observation)
        return [.1,0,0,0,0],dict(timing={'policy_ms':1})


class Bridge:
    def reset(self,seed):self.steps=0;return dict(rgb='public',public_robot_state='public')
    def endpoint_context(self):return dict(goal_center_m=[1,2,3],source_center_m=[0,0,0],cube_half_side_m=1)
    def step(self,action):self.steps+=1;return dict(rgb='public',public_robot_state='public')
    def endpoint_row(self):return dict(private='never sent to policy')
    def last_control_QA(self):return dict(passed=True)
    def verify_public_sensor(self,observation):return dict(passed=True,only_public_calibration=True)


def test_no_private_endpoint_to_policy_and_no_success_early_stop():
    bridge=Bridge();policy=Policy();calls=[]
    def endpoint(rows,**context):calls.append((rows,context));return dict(success=True)
    result=run_episode(bridge,policy,endpoint,seed=1,decisions=5)
    assert result['success'] is True and bridge.steps==5 and len(policy.seen)==5
    assert len(calls)==1 and len(calls[0][0])==5


def test_QA_failure_stops_and_never_scores_short_prefix_success():
    bridge=Bridge();bridge.last_control_QA=lambda:dict(passed=False,reason='original native guard')
    result=run_episode(bridge,Policy(),lambda *a,**k:pytest.fail('Incomplete endpoint must not pass'),seed=1,decisions=5)
    assert result['outcome']=='native_QA_failure' and result['success'] is False
    assert result['executed_controls']==1 and len(result['actions'])==1


def test_resumed_failed_attempt_is_not_replayed_or_dropped():
    bridge=Bridge();seen=[]
    result,summary=run_catalogue(bridge,Policy(),lambda *a,**k:dict(success=False),
        dict(episode_seeds=[1,2],decisions=2),
        resume_records=[dict(episode_seed=1,success=False,outcome='interrupted_registered_attempt')],
        start_attempt=seen.append)
    assert seen==[2] and summary['actual_attempts']==2 and summary['SR']==0


def test_real_frozen_catalogue_literal_reset_ABI_without_SDK():
    from native_bridge import NativeBridge
    catalogue=Path(__file__).resolve().parents[2]/'formal-evaluation-reset-v2/reset-catalogue.json'
    bridge=NativeBridge.__new__(NativeBridge)
    bridge.catalogue=json.loads(catalogue.read_text());bridge.plan={'split':'final_test'}
    expected=next(x for x in bridge.catalogue['entries'] if x['episode_seed']==202611001)
    assert bridge._reset_row(202611001)==expected['reset_kwargs']
    assert set(bridge._reset_row(202611001))=={'object_offset_xy_m','hand_offset_m','aperture_m'}
    with pytest.raises(ValueError):bridge._reset_row(202610701)
