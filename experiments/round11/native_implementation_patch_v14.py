"""Full architecture with current-RGB geometry and explicit task scoring."""
from native_implementation_patch_v13 import policy_source as base_policy,driver_source as base_driver,replace_once

def calibration_source(text):
 anchor="            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')"
 text=replace_once(text,anchor,anchor+'\n            from pixel_likelihood_goal_plane_candidate import install as pixel_goal\n            from support_consistent_rgb_geometry_v1 import install as support_RGB\n            pixel_goal(model);support_RGB(model)')
 compile(text,'<complete-teacher-matched-RGB-numerical-calibration>','exec');return text

def policy_source(text):
 text=base_policy(text)
 anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
 text=replace_once(text,anchor,'        from support_consistent_rgb_geometry_v1 import install as support_RGB\n'
  '        self._support_RGB_geometry=support_RGB(self.model)\n'
  '        from visual_task_potential_v1 import install as task_potential\n'
  '        self._task_potential=task_potential(self.model)\n'+anchor)
 anchor="        record['physics_optimization']=dict(self._optimization_counters)"
 text=replace_once(text,anchor,"        record['support_RGB_geometry']=__import__('copy').deepcopy(self._support_RGB_geometry['records'][-1:])\n"
  "        record['visual_task_potential']=__import__('copy').deepcopy(self._task_potential)\n"+anchor)
 compile(text,'<complete-teacher-current-RGB-task-score>','exec');return text

def driver_source(text):
 text=base_driver(text)
 anchor='        from buffered_native_geometry_qa_v2 import install as buffered_full_rate_QA'
 text=replace_once(text,anchor,'        from static_native_properties_v1 import install as static_properties\n'
  '        bridge._static_property_execution=static_properties(bridge)\n'+anchor)
 compile(text,'<complete-teacher-static-native-properties>','exec');return text
