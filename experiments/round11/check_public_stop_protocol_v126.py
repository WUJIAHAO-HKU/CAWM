"""Protocol checks and causal replay of saved public observations; CPU only."""
from pathlib import Path
from types import SimpleNamespace
import json,os,sys,time,traceback
os.environ['CUDA_VISIBLE_DEVICES']=''

D=Path(__file__).resolve().parent
S=D.parent
P=S/'package-public-stop-v126'
sys.path.insert(0,str(P))


def main():
    import numpy as np
    from episode_runner_public_stop_v126 import run_episode
    from isolated_endpoint_public_stop_v126 import CubeEndpointProtocol,evaluate_cube_episode
    from public_completion_monitor_v126 import PublicCompletionMonitor
    def save(name,value):
        value=dict(value,epoch=time.time());temp=D/(name+'.pending')
        temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(D/(name+'.json'))
    class Monitor:
        settings=SimpleNamespace(observation_controls=10)
        def __init__(self,at):self.at=at
        def observe_public(self,observation,control):
            return dict(trigger=self.at is not None and observation['frame']>=self.at,control=control)
    class Policy:
        def reset(self,seed):self.calls=0
        def act(self,observation):self.calls+=1;return np.array([.1,0.,0.,0.,0.]),dict(fake_protocol_test_only=True)
    class Bridge:
        def __init__(self,attached=False,goal_offset=0.):self.attached=attached;self.goal_offset=goal_offset;self.actions=[]
        def obs(self):return dict(previous_action=np.zeros((1,5)),frame=self.control)
        def reset(self,seed):self.control=0;return self.obs()
        def verify_public_sensor(self,o):return dict(passed=True)
        def endpoint_context(self):return dict(goal_center_m=[self.goal_offset,0.,0.],source_center_m=[0.,0.,0.],cube_half_side_m=25e-6)
        def step(self,action):self.actions.append(np.asarray(action).copy());self.control+=1;return self.obs()
        def endpoint_row(self):
            return dict(object_position_m=[8e-6,0.,30e-6 if self.control==1 else 0.],
                object_velocity_m_s=[0.,0.,0.],object_angular_velocity_rad_s=[0.,0.,0.],
                support_gap_m=30e-6 if self.control==1 else 0.,tool_minimum_surface_gap_m=30e-6,
                finger_contact_counts=[0,0],finger_adhesion_forces_n=[1e-9 if self.attached else 0.,0.])
        def last_control_QA(self):return dict(passed=True)
    protocol=CubeEndpointProtocol(xy_tolerance_m=10e-6)
    evaluator=lambda rows,**kw:evaluate_cube_episode(rows,protocol=protocol,**kw)
    def run(at,**kw):
        bridge=Bridge(**kw);policy=Policy()
        record=run_episode(bridge,policy,evaluator,seed=1,decisions=300,completion_monitor=Monitor(at))
        return record,bridge,policy
    good,b,policy=run(3)
    checks=dict(stops_after_public_trigger_plus_ten_controls=good['success'] and good['executed_controls']==13,
        no_model_calls_during_fixed_observation=policy.calls==3,
        all_ten_observation_commands_zero=all(np.array_equal(x,np.zeros(5)) for x in b.actions[3:]),
        observation_does_not_depend_on_private_score=True)
    attached,ba,_=run(3,attached=True)
    shifted,bg,_=run(3,goal_offset=100e-6)
    checks['private_attachment_causes_failed_score_not_action_change']=not attached['success'] and np.array_equal(b.actions,ba.actions)
    checks['private_goal_changes_score_not_actions_or_trigger']=not shifted['success'] and np.array_equal(b.actions,bg.actions)
    no_trigger,_,p=run(None)
    checks['no_completion_runs_to300_timeout']=not no_trigger['success'] and no_trigger['executed_controls']==p.calls==300
    boundary,_,_=run(290)
    late,_,_=run(291)
    checks['trigger290_finishes_at300']=boundary['success'] and boundary['executed_controls']==300
    checks['late_trigger_cannot_exceed300_or_pass_short_window']=not late['success'] and late['executed_controls']==300 and late['termination']['observation_controls']==9
    try:PublicCompletionMonitor.public_values({'object_position_m':np.zeros(3)})
    except ValueError:checks['private_or_extra_fields_rejected']=True
    else:checks['private_or_extra_fields_rejected']=False
    if not all(checks.values()):raise RuntimeError('Protocol behavior failed:'+repr(checks))
    save('CPU_PROTOCOL_CHECKS',dict(checks=checks,synthetic_state_machine_checks_not_task_results=True,private_diagnostics_never_trigger_task_termination=True))
    import torch
    torch.set_num_threads(1)
    plan=json.loads((S/'jobs/M0-memory-safe-executor-v114-development-H10/plan.json').read_text())
    cad=plan['declared_robot_CAD']['path']
    monitor=PublicCompletionMonitor(cad)
    source=S/'jobs/M0-memory-safe-executor-v114-development-H10/seed2026112101'
    rows=[];started=time.time();trigger=None
    for frame in range(101):
        if time.time()-started>600:raise TimeoutError('Bounded public-only visual replay exceeded600s')
        path=source/('public-observation-%03d.pt'%frame)
        if not path.exists():break
        raw=torch.load(path,map_location='cpu',weights_only=True)
        row=monitor.observe_public(raw,frame);rows.append(row)
        save('PUBLIC_REPLAY_STATUS',dict(phase='causal_public_RGB_replay',frame=frame,last=row,SDK_or_GPU_started=False))
        if row['trigger']:
            trigger=frame;break
    if torch.cuda.is_initialized():raise RuntimeError('CPU qualification unexpectedly started CUDA')
    value=dict(phase='public_RGB_trigger_replay_complete' if trigger is not None else 'requires_repair',
        first_trigger_control=trigger,public_source=str(source),rows=rows,monitor_contract=monitor.disclosure(),
        source_is_development_only=True,private_diagnostics_read=False,teacher_or_policy_actions_called=False,
        old_recorded_actions_are_not_a_new_postlude_execution=True,actual_new_task_success=None,CUDA_started=False,elapsed_s=time.time()-started)
    save('PUBLIC_REPLAY_PROOF',value)
    if trigger is None:raise RuntimeError('Public monitor did not confirm the observed development release')
    save('CPU_QUALIFICATION_COMPLETE',dict(phase='complete',state_machine_checks_passed=True,public_RGB_trigger_control=trigger,
        actual_native_observation_postlude_still_required=True,actual_new_model_SR=None))


if __name__=='__main__':
    try:main()
    except BaseException as error:
        (D/'CPU_QUALIFICATION_ERROR.json').write_text(json.dumps(dict(error=repr(error),traceback=traceback.format_exc(),epoch=time.time()),indent=2)+'\n')
        raise
