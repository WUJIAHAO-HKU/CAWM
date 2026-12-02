"""Bounded MPPI distribution restart after an actually infeasible catalogue.

Only the optimizer's warm sequence is reset. The next candidate bank uses the
same full model, covariance, likelihood correction and complete constraints.
No action or validity value is supplied by this adapter.
"""
import copy,hashlib,time
from pathlib import Path
from types import MethodType

def install(planner,*,maximum_restarts=1,diagnostics=None):
    if maximum_restarts!=1:raise ValueError('This development budget allows exactly one restart')
    if hasattr(planner,'_bounded_feasibility_restart_core'):raise RuntimeError('Use a fresh planner')
    configuration=dict(maximum_restarts=1,trigger='no_feasible_candidates',
        restart='clear optimizer warm sequence; retain the caller RNG state and draw a fresh AR1 catalogue',
        same_complete_model_and_constraints=True,task_action_template=False,forced_hold_or_action_fallback=False,
        actual_extra_candidate_and_rollout_work_recorded=True,development_only=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    original=planner.plan;original_imagine=planner.model.imagine;active=None
    def counted_imagine(belief,actions,*args,**kwargs):
        if active is not None:
            active['model_imagine_calls']+=1
            active['trajectory_sequences_requested']+=int(actions.shape[0])
            active['predicted_controls_requested']+=int(actions.shape[0]*actions.shape[1])
        return original_imagine(belief,actions,*args,**kwargs)
    planner.model.imagine=counted_imagine
    def combine(record,banks):
        result=copy.deepcopy(record)
        result['iterations']=[dict(step,search_bank=i) for i,bank in enumerate(banks)
            for step in bank['record'].get('iterations',[])]
        work={key:sum(b['work'][key] for b in banks) for key in
            ['model_imagine_calls','trajectory_sequences_requested','predicted_controls_requested']}
        result['bounded_search_restart']=dict(configuration,banks=banks,restarts_used=len(banks)-1,
            actual_candidate_sequences=sum(len(step.get('proposals',[])) for b in banks for step in b['record'].get('iterations',[])),
            work=work,configured_budget_per_bank=copy.deepcopy(record.get('budget')),
            returned_action_requires_original_full_model_validation=True)
        return result
    def plan(self,belief,*,budget=None,generator=None):
        nonlocal active
        if generator is None:raise RuntimeError('An explicit continuing MPPI RNG is required')
        banks=[]
        for index in range(maximum_restarts+1):
            work=dict(model_imagine_calls=0,trajectory_sequences_requested=0,predicted_controls_requested=0)
            active=work;started=time.perf_counter()
            try:
                action,record=original(belief,budget=budget,generator=generator)
            except Exception as error:
                record=getattr(error,'record',None)
                if type(error).__name__!='PlanningFailure' or not isinstance(record,dict):raise
                bank=dict(record=copy.deepcopy(record),work=dict(work),wall_s=time.perf_counter()-started)
                if diagnostics is not None:bank['constraint_diagnostics']=copy.deepcopy(diagnostics())
                banks.append(bank)
                if record.get('outcome')!='no_feasible_candidates' or index==maximum_restarts:
                    error.record=combine(record,banks);raise
                self.reset()
                if self._warm_sequence is not None:raise RuntimeError('MPPI distribution restart did not clear its warm sequence')
            else:
                banks.append(dict(record=copy.deepcopy(record),work=dict(work),wall_s=time.perf_counter()-started))
                combined=combine(record,banks);self._record(combined)
                return action,combined
            finally:active=None
        raise RuntimeError('Bounded restart exhausted without an outcome')
    planner.plan=MethodType(plan,planner)
    planner._bounded_feasibility_restart_core=planner.plan
    planner._bounded_feasibility_restart_configuration=configuration
    return configuration
