"""Fixed horizon, complete failure denominators; isolated endpoint diagnostics.

Bridge ABI is explicit so this source imports/runs without starting an SDK.
Policy receives only bridge.reset/step PublicObservation. Private endpoint rows
never enter policy.act, planner history, or action postprocessing.
"""
from evaluation_contract import aggregate_attempts


def run_episode(bridge,policy,endpoint_evaluator,*,seed,decisions,record_callback=None):
    record=dict(episode_seed=int(seed),success=False,outcome='attempt_started',executed_controls=0,
                endpoint=None,actions=[],call_records=[],private_diagnostic_to_policy=False,
                native_QA_mode='diagnostic_only',native_QA_advisories=[])
    try:
        policy.reset(seed)
        observation=bridge.reset(seed)
        sensor=bridge.verify_public_sensor(observation)
        if not isinstance(sensor,dict) or sensor.get('passed') is not True:
            raise ValueError('Frozen public camera calibration check failed:'+repr(sensor))
        record['sensor_audits']=[sensor]
        # All endpoint-only geometry is kept outside the policy interface.
        context=bridge.endpoint_context()
        private_rows=[]
        for index in range(decisions):
            try:
                action,call=policy.act(observation)
            except Exception as error:
                record.update(outcome='planning_or_perception_failure',failure_step=index,
                              error=repr(error),failure_record=getattr(error,'record',None),
                              failed_policy_timing=getattr(error,'policy_timing',None))
                break
            # Serialize actual planner action; no threshold/stage/controller override.
            logged=action.detach().cpu().tolist() if hasattr(action,'detach') else list(action)
            record['actions'].append(logged);record['call_records'].append(call)
            observation=bridge.step(action)
            record['executed_controls']+=1
            private_rows.append(bridge.endpoint_row())
            qa=bridge.last_control_QA()
            if not isinstance(qa,dict) or qa.get('passed') is not True:
                # User-authorized endpoint-focused protocol amendment.
                # Preserve the actual failed QA fields; do not set them true.
                record['native_QA_advisories'].append(dict(control=index+1,QA=qa))
            sensor=bridge.verify_public_sensor(observation)
            record['sensor_audits'].append(sensor)
            if not isinstance(sensor,dict) or sensor.get('passed') is not True:
                record.update(outcome='sensor_calibration_failure',failure_step=index)
                break
        else:
            record['endpoint']=endpoint_evaluator(private_rows,**context)
            record['success']=record['endpoint'].get('success') is True
            record['outcome']='success' if record['success'] else 'fixed_horizon_task_failure'
        if record['outcome']!='success' and record['endpoint'] is None:
            # Incomplete trajectories remain failed. No early endpoint can pass.
            record['endpoint']=dict(success=False,complete=False,observed=len(private_rows),required=decisions)
    except Exception as error:
        record.update(outcome='native_QA_failure' if getattr(error,'qa_failure',False) else 'bridge_or_reset_failure',
                      error=repr(error),QA=getattr(error,'qa',None))
    finally:
        if record_callback is not None:record_callback(record)
    return record


def run_catalogue(bridge,policy,evaluator,plan,*,resume_records=(),write_attempt=None,start_attempt=None,maximum_new_attempts=None):
    records=list(resume_records);aggregate_attempts(records,plan['episode_seeds'])
    done={r['episode_seed'] for r in records}
    actual_new=0
    for seed in plan['episode_seeds']:
        if seed in done:continue
        if maximum_new_attempts is not None and actual_new>=maximum_new_attempts:break
        if start_attempt is not None:start_attempt(seed)
        result=run_episode(bridge,policy,evaluator,seed=seed,decisions=plan['decisions'])
        records.append(result)
        actual_new+=1
        if write_attempt is not None:write_attempt(result,aggregate_attempts(records,plan['episode_seeds']))
    return records,aggregate_attempts(records,plan['episode_seeds'])
