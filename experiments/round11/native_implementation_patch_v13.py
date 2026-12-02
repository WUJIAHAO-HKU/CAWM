"""Pure source construction for the already measured native implementation."""
def replace_once(text,anchor,replacement):
    if text.count(anchor)!=1:raise RuntimeError('Native implementation source anchor changed:'+anchor)
    return text.replace(anchor,replacement,1)

def policy_source(text):
    anchor='        from return_scale_mppi import install as install_return_scaling'
    text=replace_once(text,anchor,'        from correlated_mppi_candidate import install as correlated_proposals\n'
        '        self._correlated_proposal=correlated_proposals(self.planner,rho=.8)\n'+anchor)
    anchor='        from first_plan_executor_agreement_memory_safe import install as install_first_check'
    text=replace_once(text,anchor,'        from feasible_mppi_backtracking import install as feasible_update\n'
        '        self._feasible_update=feasible_update(self.planner)\n'
        '        from visual_observability_robot_domain import install as observable_domain\n'
        "        self._observability=observable_domain(self,margin_px=8.,robot_domain=plan['declared_robot_command_domain']['limits'])\n"+anchor)
    anchor='        first=self.belief is None;self.sync();start=time.perf_counter();encoded=None;error=None'
    text=replace_once(text,anchor,'        self._observability.update(o)\n'+anchor)
    anchor="        record['physics_optimization']=dict(self._optimization_counters)"
    text=replace_once(text,anchor,"        record['visual_observability']=__import__('copy').deepcopy(self._observability.records)\n"+anchor)
    compile(text,'<complete-teacher-native-policy>','exec');return text

def driver_source(text):
    anchor='        real_step=bridge.step'
    text=replace_once(text,anchor,'        from buffered_native_geometry_qa_v2 import install as buffered_full_rate_QA\n'
        '        bridge._buffered_full_rate_QA=buffered_full_rate_QA(bridge)\n'+anchor)
    anchor='            observation=real_step(action)'
    text=replace_once(text,anchor,"            bridge_started=time.perf_counter()\n"+anchor+
        "\n            with (out/'bridge-control-times.jsonl').open('a') as stream:\n"
        "                stream.write(json.dumps(dict(control=bridge.control,sim_and_full_rate_QA_wall_s=time.perf_counter()-bridge_started,physics_hz=4000,full_rate_QA=True))+'\\n')")
    compile(text,'<complete-teacher-native-driver>','exec');return text
