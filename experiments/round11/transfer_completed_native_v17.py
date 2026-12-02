"""Transfer an actual complete v18 teacher with the measured native pipeline."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
template=(HERE/'transfer_completed_native_v8.py').read_text(encoding='utf-8')
template=template.replace('V8','V17').replace('-v8','-v17').replace('_v8','_v17')
anchor="\ncompile(source,'<expanded-H10-actual-teacher-transfer>','exec')"
assert template.count(anchor)==1
helpers=['full_task_rgb_recording.py','native_implementation_patch_v16.py','success_priority_episode_runner.py','native_implementation_patch_v15.py','native_implementation_patch_v14.py','batched_temporal_rgb_keypoint_candidate.py','contact_consistent_rgb_observer_v5.py','matched_contact_observer_install.py','inference_static_residual_cache_candidate.py','quiesce_native_CPU_training.py','native_implementation_patch_v13.py','support_consistent_rgb_geometry_v1.py','visual_task_potential_v1.py','static_native_properties_v1.py','visual-task-formal-mppi.py','bind_completed_native_v10.py','bind_completed_native_v9.py','bind_completed_native_v8.py',
    'native_output_io.py','first_plan_executor_agreement_memory_safe.py','NATIVE_MEMORY_SAFE_EXECUTOR_ADMISSION.json',
    'pixel_likelihood_goal_plane_candidate.py','PIXEL_GOAL_PLANE_BINDING.json',
    'temporal_rgb_keypoint_candidate.py','TEMPORAL_RGB_OBSERVER_ADMISSION.json',
    'correlated_mppi_candidate.py','feasible_mppi_backtracking.py','visual_observability_robot_domain.py',
    'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py','native_implementation_patch_v17.py',
    'completed_teacher_numerical_preflight_v17.py','COMPLETED_NATIVE_IMPLEMENTATION_V17_ADMISSION.json']
old="helpers={'bind_completed_native_v17.py':'bind_completed_native_v17.py',"
new=old+''.join('\n                    '+repr(name)+':'+repr(name)+',' for name in helpers)
injection='\nsource=source.replace('+repr(old)+','+repr(new)+',1)\n'
launch='export CUDA_VISIBLE_DEVICES=0 OMNI_KIT_ACCEPT_EULA=YES'
launch_new=launch+'\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1'
injection+='\nsource=source.replace('+repr(launch)+','+repr(launch_new)+',1)\n'
bind_line='"$QAWM_NATIVE_PYTHON" "$O/bind_completed_native_v17.py"'
calibrate_line=bind_line+'\n"$QAWM_NATIVE_PYTHON" -u "$O/completed_teacher_numerical_preflight_v17.py"'
injection+='\nif source.count('+repr(bind_line)+')!=1:raise RuntimeError("Completed native launcher anchor changed")\n'
injection+='source=source.replace('+repr(bind_line)+','+repr(calibrate_line)+',1)\n'
template=template.replace(anchor,injection+anchor,1)
compile(template,'<actual-complete-teacher-native-implementation-v17>','exec')
exec(compile(template,'<actual-complete-teacher-native-implementation-v17>','exec'))
