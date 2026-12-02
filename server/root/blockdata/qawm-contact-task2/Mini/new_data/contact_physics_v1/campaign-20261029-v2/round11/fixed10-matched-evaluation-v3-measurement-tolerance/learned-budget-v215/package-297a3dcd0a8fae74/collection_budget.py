"""Fixed randomized trial budget only; no rule or learned allocation in data collection."""
from dataclasses import asdict
from transport_horizon_allocator_v140 import HorizonSettings


def install(policy, settings=HorizonSettings()):
    original = policy.planner.plan
    def plan(belief, *, budget=None, generator=None):
        selected = budget or policy.planner.budget
        action, record = original(belief, budget=selected, generator=generator)
        record['budget_allocation'] = dict(kind='fixed_matched_configuration_trial', selected_budget=asdict(selected))
        return action, record
    policy.planner.plan = plan
    return dict(kind='fixed_matched_configuration_trial', stage_rule_disabled=True)
