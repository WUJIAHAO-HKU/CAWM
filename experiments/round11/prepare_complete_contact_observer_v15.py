"""Construct matched completed-teacher artifacts before replacing any owner."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
patch='''"""Match native, calibration and QAT causal contact observations."""
from native_implementation_patch_v14 import policy_source as base_policy,driver_source,calibration_source as base_calibration,replace_once

def policy_source(text):
 text=base_policy(text)
 text=replace_once(text,'from temporal_rgb_keypoint_candidate import install as temporal_RGB','from batched_temporal_rgb_keypoint_candidate import install as temporal_RGB')
 anchor='        self._support_RGB_geometry=support_RGB(self.model)'
 text=replace_once(text,anchor,anchor+'\\n        from contact_consistent_rgb_observer_v5 import install as contact_RGB\\n        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker)')
 anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
 text=replace_once(text,anchor,anchor+'\\n        from inference_static_residual_cache_candidate import install as static_residual_cache\\n        self._static_residual_cache=static_residual_cache(self.model,reference_physics=self._reference_physics)')
 anchor="        record['physics_optimization']=dict(self._optimization_counters)"
 text=replace_once(text,anchor,"        record['contact_consistent_RGB_observer']=__import__('copy').deepcopy(self._contact_RGB_observer['records'][-1:])\\n        record['static_residual_context_cache']=__import__('copy').deepcopy(self._static_residual_cache)\\n"+anchor)
 compile(text,'<complete-teacher-batched-contact-posterior>','exec');return text

def calibration_source(text):
 anchor="            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')"
 text=replace_once(text,anchor,anchor+'\\n            from matched_contact_observer_install import install as matched_observer\\n            matched_observer(model)')
 compile(text,'<matched-contact-calibration>','exec');return text
'''
compile(patch,'native_implementation_patch_v15.py','exec');(HERE/'native_implementation_patch_v15.py').write_text(patch,encoding='utf-8')
extra=['native_implementation_patch_v14.py','batched_temporal_rgb_keypoint_candidate.py',
 'contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py',
 'inference_static_residual_cache_candidate.py','quiesce_native_CPU_training.py']
for stem in ['bind_completed_native','completed_teacher_numerical_preflight','transfer_completed_native']:
 text=(HERE/(stem+'_v14.py')).read_text(encoding='utf-8').replace('V14','V15').replace('v14','v15')
 if stem=='bind_completed_native':
  anchor="'visual-task-formal-mppi.py']";assert text.count(anchor)==1
  text=text.replace(anchor,"'visual-task-formal-mppi.py',"+','.join(map(repr,extra))+']',1)
  anchor="plan['planner']=binding(package/'visual-task-formal-mppi.py')";assert text.count(anchor)==1
  text=text.replace(anchor,anchor+"\nplan['matched_contact_observer']=dict(operator=binding(package/'contact_consistent_rgb_observer_v5.py'),batched_tracking=binding(package/'batched_temporal_rgb_keypoint_candidate.py'),posterior_H1_physics_microbatch=1,effective_training_batch=4,same_operator_required_in_float_QAT_and_ablations=True,current_measurement_rejection_not_contact_label=True)\n",1)
 elif stem=='completed_teacher_numerical_preflight':
  anchor="for name in ['support_consistent_rgb_geometry_v1.py','pixel_likelihood_goal_plane_candidate.py']:"
  assert text.count(anchor)==1
  names=['support_consistent_rgb_geometry_v1.py','pixel_likelihood_goal_plane_candidate.py','temporal_rgb_keypoint_candidate.py',
   'batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py','visual_task_potential_v1.py']
  text=text.replace(anchor,'for name in '+repr(names)+':',1)
  anchor="for name in ['support_consistent_rgb_geometry_v1.py','pixel_likelihood_goal_plane_candidate.py',worker.name]:"
  assert text.count(anchor)==1
  text=text.replace(anchor,'for name in '+repr(names)[:-1]+',worker.name]:',1)
  anchor="    with Path(plan['native_queue_lock']).open('a+') as lease:";assert text.count(anchor)==1
  text=text.replace(anchor,"    from quiesce_native_CPU_training import quiesce\n    save(OUT/'CPU_QUIESCENCE.json',quiesce(R))\n"+anchor,1)
  text=text.replace('Neural RGB + current known-support geometric constraint + pixel-space goal fit; native sequential tracking is separately verified by its first actual policy call','Matched batched temporal RGB, pixel-space goal fit, known-support consistency and tool-CAD rejection, with full executed-action physical prior')
 else:
  anchor="helpers=['native_implementation_patch_v13.py'";assert text.count(anchor)==1
  text=text.replace(anchor,'helpers=['+','.join(map(repr,extra))+",'native_implementation_patch_v13.py'",1)
 compile(text,stem+'_v15.py','exec');(HERE/(stem+'_v15.py')).write_text(text,encoding='utf-8')
print('Prepared complete-teacher v15; active training and current native execution untouched.')
