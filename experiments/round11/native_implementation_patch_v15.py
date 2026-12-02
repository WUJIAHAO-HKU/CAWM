"""Match native, calibration and QAT causal contact observations."""
from native_implementation_patch_v14 import policy_source as base_policy,driver_source,calibration_source as base_calibration,replace_once

def policy_source(text):
 text=base_policy(text)
 text=replace_once(text,'from temporal_rgb_keypoint_candidate import install as temporal_RGB','from batched_temporal_rgb_keypoint_candidate import install as temporal_RGB')
 anchor='        self._support_RGB_geometry=support_RGB(self.model)'
 text=replace_once(text,anchor,anchor+'\n        from contact_consistent_rgb_observer_v5 import install as contact_RGB\n        self._contact_RGB_observer=contact_RGB(self.model,tracker=self._temporal_RGB_tracker)')
 anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
 text=replace_once(text,anchor,anchor+'\n        from inference_static_residual_cache_candidate import install as static_residual_cache\n        self._static_residual_cache=static_residual_cache(self.model,reference_physics=self._reference_physics)')
 anchor="        record['physics_optimization']=dict(self._optimization_counters)"
 text=replace_once(text,anchor,"        record['contact_consistent_RGB_observer']=__import__('copy').deepcopy(self._contact_RGB_observer['records'][-1:])\n        record['static_residual_context_cache']=__import__('copy').deepcopy(self._static_residual_cache)\n"+anchor)
 compile(text,'<complete-teacher-batched-contact-posterior>','exec');return text

def calibration_source(text):
 anchor="            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')"
 text=replace_once(text,anchor,anchor+'\n            from matched_contact_observer_install import install as matched_observer\n            matched_observer(model)')
 compile(text,'<matched-contact-calibration>','exec');return text
