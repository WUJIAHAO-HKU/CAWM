"""Carry the admitted selected adjoint teacher through the existing RGB pilot."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
template=(HERE/'transfer_completed_native_v8.py').read_text(encoding='utf-8')
template=template.replace('V8','V11').replace('-v8','-v11').replace('_v8','_v11')
template=template.replace('canonical-runtime-v18-stable-RGB-contact-likelihood','canonical-runtime-v19-selected-normal-adjoint')
anchor="\ncompile(source,'<expanded-H10-actual-teacher-transfer>','exec')"
assert template.count(anchor)==1
helpers=['bind_completed_native_v10.py','bind_completed_native_v9.py','bind_completed_native_v8.py',
    'native_output_io.py','first_plan_executor_agreement_memory_safe.py','NATIVE_MEMORY_SAFE_EXECUTOR_ADMISSION.json',
    'pixel_likelihood_goal_plane_candidate.py','PIXEL_GOAL_PLANE_BINDING.json',
    'temporal_rgb_keypoint_candidate.py','TEMPORAL_RGB_OBSERVER_ADMISSION.json']
old="helpers={'bind_completed_native_v11.py':'bind_completed_native_v11.py',"
new=old+''.join('\n                    '+repr(name)+':'+repr(name)+',' for name in helpers)
injection='\nsource=source.replace('+repr(old)+','+repr(new)+',1)\n'
template=template.replace(anchor,injection+anchor,1)
compile(template,'<completed-teacher-selected-adjoint-handoff>','exec')
exec(compile(template,'<completed-teacher-selected-adjoint-handoff>','exec'))
