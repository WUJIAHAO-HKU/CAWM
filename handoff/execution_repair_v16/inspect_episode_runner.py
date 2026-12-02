"""Public completion, one fixed observation window, and independent final scoring."""


def run_episode(bridge,policy,endpoint_evaluator,*,seed,decisions,completion_monitor,
                observation_callback=None,completion_callback=None,record_callback=None):
    if decisions!=300:
        raise ValueError('The common maximum is300total control intervals')
    record=dict(episode_seed=int(seed),success=False,outcome='attempt_started',executed_controls=0,
        endpoint=None,actions=[],call_records=[],private_diagnostic_to_policy=False,
        native_QA_mode='diagnostic_only',native_QA_advisories=[],public_completion_records=[])
    phase='task';window=completion_monitor.settings.observation_controls
    termination=dict(protocol='public-completion-fixed1s-v126',maximum_controls=decisions,
        observation_required=window,observation_controls=0,task_controls=0,
        trigger_control=None,termination_reason=None,
        trigger_uses_only_public_RGB_and_robot_state=True,
        private_truth_changes_neither_trigger_nor_actions=True,
        observation_actions='Zero normalized command increments; standard robot servo, unchanged physics')
    private_rows=[]
    try:
        policy.reset(seed);observation=bridge.reset(seed)
        sensor=bridge.verify_public_sensor(observation)
        record['sensor_audits']=[sensor]
        if not isinstance(sensor,dict) or sensor.get('passed') is not True:
            raise ValueError('Frozen public camera calibration check failed:'+repr(sensor))
        context=bridge.endpoint_context()
        if observation_callback is not None:observation_callback(observation,0)
        for index in range(decisions):
            if phase=='task':
                evidence=completion_monitor.observe_public(observation,index)
                record['public_completion_records'].append(evidence)
                if completion_callback is not None:completion_callback(evidence)
                if evidence['trigger']:
                    phase='observation';termination['trigger_control']=index
                    termination['public_trigger_evidence']=evidence
            if phase=='task':
                try:action,call=policy.act(observation)
                except OSError:
                    raise
                except Exception as error:
                    record.update(outcome='planning_or_perception_failure',failure_step=index,error=repr(error),
                        failure_record=getattr(error,'record',None),failed_policy_timing=getattr(error,'policy_timing',None))
                    break
                call=dict(call,execution_phase='learned_task_control')
            else:
                # Authorized observation postlude only; never moves the part,
                # changes a grasp or executes a task/recovery trajectory.
                action=observation.previous_action[0].new_zeros(5) if hasattr(observation,'previous_action') else observation['previous_action'][0]*0
                call=dict(execution_phase='fixed1s_observation',policy_called=False,
                    action_semantics='retain current commanded pose/yaw/aperture using the existing servo')
            logged=action.detach().cpu().tolist() if hasattr(action,'detach') else list(action)
            record['actions'].append(logged);record['call_records'].append(call)
            observation=bridge.step(action);record['executed_controls']+=1
            if phase=='observation':termination['observation_controls']+=1
            else:termination['task_controls']+=1
            private_rows.append(bridge.endpoint_row())
            if observation_callback is not None:observation_callback(observation,record['executed_controls'])
            qa=bridge.last_control_QA()
            if not isinstance(qa,dict) or qa.get('passed') is not True:
                record['native_QA_advisories'].append(dict(control=index+1,QA=qa))
            sensor=bridge.verify_public_sensor(observation);record['sensor_audits'].append(sensor)
            if not isinstance(sensor,dict) or sensor.get('passed') is not True:
                record.update(outcome='sensor_calibration_failure',failure_step=index);break
            if phase=='observation':
                evidence=completion_monitor.observe_public(observation,index+1)
                record['public_completion_records'].append(dict(evidence,phase='fixed_observation_no_extension'))
                if completion_callback is not None:completion_callback(record['public_completion_records'][-1])
                if termination['observation_controls']==window:
                    termination['termination_reason']='public_completion_plus_fixed_observation'
                    record['endpoint']=endpoint_evaluator(private_rows,termination=termination,**context)
                    record['success']=record['endpoint'].get('success') is True
                    record['outcome']='success' if record['success'] else 'post_observation_task_failure'
                    break
        else:
            termination['termination_reason']='observation_window_timeout' if phase=='observation' else 'task_timeout'
            record['endpoint']=endpoint_evaluator(private_rows,termination=termination,**context)
            record.update(success=False,outcome=termination['termination_reason'])
        if record['endpoint'] is None:
            termination['termination_reason']=record['outcome']
            record['endpoint']=dict(success=False,complete=False,observed=len(private_rows),maximum=decisions,
                reason=record['outcome'])
    except OSError as error:
        record.update(outcome='infrastructure_IO_failure',error=repr(error),failure_traceback=__import__('traceback').format_exc())
        termination['termination_reason']='infrastructure_IO_failure'
        raise
    except Exception as error:
        record.update(outcome='native_QA_failure' if getattr(error,'qa_failure',False) else 'bridge_or_reset_failure',
            error=repr(error),QA=getattr(error,'qa',None))
        termination['termination_reason']=record['outcome']
        if record['endpoint'] is None:record['endpoint']=dict(success=False,complete=False,reason=record['outcome'])
    finally:
        record['termination']=termination
        if record_callback is not None:record_callback(record)
    return record
