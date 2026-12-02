"""Preserve the full-teacher handoff and add its qualified RGB geometry fix."""
from pathlib import Path

HERE=Path(__file__).resolve().parent
template=(HERE/'transfer_completed_native_v8.py').read_text(encoding='utf-8')
template=template.replace('V8','V9').replace('-v8','-v9').replace('_v8','_v9')
anchor="\ncompile(source,'<expanded-H10-actual-teacher-transfer>','exec')"
if template.count(anchor)!=1:raise RuntimeError('Full-teacher watcher template changed')
injection='''
source=source.replace("helpers={'bind_completed_native_v9.py':'bind_completed_native_v9.py',",
    "helpers={'bind_completed_native_v9.py':'bind_completed_native_v9.py',\\n                    'bind_completed_native_v8.py':'bind_completed_native_v8.py',\\n                    'native_output_io.py':'native_output_io.py',\\n                    'first_plan_executor_agreement_memory_safe.py':'first_plan_executor_agreement_memory_safe.py',\\n                    'NATIVE_MEMORY_SAFE_EXECUTOR_ADMISSION.json':'NATIVE_MEMORY_SAFE_EXECUTOR_ADMISSION.json',\\n                    'pixel_likelihood_goal_plane_candidate.py':'pixel_likelihood_goal_plane_candidate.py',\\n                    'PIXEL_GOAL_PLANE_BINDING.json':'PIXEL_GOAL_PLANE_BINDING.json',",1)
'''
template=template.replace(anchor,injection+anchor,1)
compile(template,'<pixel-geometry-completed-native-watcher>','exec')
exec(compile(template,'<pixel-geometry-completed-native-watcher>','exec'))
