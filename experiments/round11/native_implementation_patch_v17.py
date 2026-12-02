"""Add passive full-task dual RGB recording to the existing complete model."""
from native_implementation_patch_v16 import policy_source,calibration_source,driver_source as base_driver
from native_implementation_patch_v13 import replace_once
def driver_source(text):
 text=base_driver(text)
 anchor='        real_step=bridge.step'
 text=replace_once(text,anchor,"        from full_task_rgb_recording import install as full_task_recording\n        bridge._full_task_recording=full_task_recording(bridge,out/'full-task-recording',decisions=300)\n"+anchor)
 anchor='        record=run_episode(bridge,package,evaluator,seed=a.seed,decisions=300)'
 text=replace_once(text,anchor,anchor+"\n        bridge._full_task_recording['finalize'](record)")
 compile(text,'<complete-model-passive-whole-task-recording>','exec');return text
