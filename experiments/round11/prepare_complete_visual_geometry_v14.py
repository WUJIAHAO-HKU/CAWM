"""Build the completed-teacher source with the prospective matched front end."""
from pathlib import Path

HERE=Path(__file__).resolve().parent

patch='''"""Full architecture with current-RGB geometry and explicit task scoring."""
from native_implementation_patch_v13 import policy_source as base_policy,driver_source as base_driver,replace_once

def calibration_source(text):
 anchor="            if sum(p.numel() for p in model.parameters())!=1098888:raise RuntimeError('Complete model required')"
 text=replace_once(text,anchor,anchor+'\\n            from pixel_likelihood_goal_plane_candidate import install as pixel_goal\\n            from support_consistent_rgb_geometry_v1 import install as support_RGB\\n            pixel_goal(model);support_RGB(model)')
 compile(text,'<complete-teacher-matched-RGB-numerical-calibration>','exec');return text

def policy_source(text):
 text=base_policy(text)
 anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
 text=replace_once(text,anchor,'        from support_consistent_rgb_geometry_v1 import install as support_RGB\\n'
  '        self._support_RGB_geometry=support_RGB(self.model)\\n'
  '        from visual_task_potential_v1 import install as task_potential\\n'
  '        self._task_potential=task_potential(self.model)\\n'+anchor)
 anchor="        record['physics_optimization']=dict(self._optimization_counters)"
 text=replace_once(text,anchor,"        record['support_RGB_geometry']=__import__('copy').deepcopy(self._support_RGB_geometry['records'][-1:])\\n"
  "        record['visual_task_potential']=__import__('copy').deepcopy(self._task_potential)\\n"+anchor)
 compile(text,'<complete-teacher-current-RGB-task-score>','exec');return text

def driver_source(text):
 text=base_driver(text)
 anchor='        from buffered_native_geometry_qa_v2 import install as buffered_full_rate_QA'
 text=replace_once(text,anchor,'        from static_native_properties_v1 import install as static_properties\\n'
  '        bridge._static_property_execution=static_properties(bridge)\\n'+anchor)
 compile(text,'<complete-teacher-static-native-properties>','exec');return text
'''
compile(patch,'native_implementation_patch_v14.py','exec')
(HERE/'native_implementation_patch_v14.py').write_text(patch,encoding='utf-8')

extra=['native_implementation_patch_v13.py','support_consistent_rgb_geometry_v1.py',
       'visual_task_potential_v1.py','static_native_properties_v1.py','visual-task-formal-mppi.py']
for stem in ['bind_completed_native','completed_teacher_numerical_preflight','transfer_completed_native']:
    text=(HERE/(stem+'_v13.py')).read_text(encoding='utf-8').replace('V13','V14').replace('v13','v14')
    if stem=='bind_completed_native':
        anchor="    'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py']"
        assert text.count(anchor)==1
        text=text.replace(anchor,"    'buffered_native_geometry_qa_v2.py','batched_phase_geometry.py',"+','.join(map(repr,extra))+']',1)
        anchor="for name in ['package','development_source']:plan[name]"
        assert text.count(anchor)==1
        metadata="""plan['planner']=binding(package/'visual-task-formal-mppi.py')
plan['support_RGB_geometry']=dict(source=binding(package/'support_consistent_rgb_geometry_v1.py'),original3px_and_visibility_limits_retained=True,contact_truth_or_contact_labels_not_used=True)
plan['visual_task_potential']=dict(source=binding(package/'visual_task_potential_v1.py'),learned_reward_retained=True,scripted_actions=False,same_score_required_in_QAT_and_compared_variants=True)
plan['native_static_properties']=dict(source=binding(package/'static_native_properties_v1.py'),actual_immutable_properties_rechecked_each_control=True,live_state_and_contacts_never_cached=True)
"""
        text=text.replace(anchor,metadata+anchor,1)
    elif stem=='transfer_completed_native':
        anchor="helpers=['bind_completed_native_v10.py'"
        assert text.count(anchor)==1
        text=text.replace(anchor,'helpers=['+','.join(map(repr,extra)) + ",'bind_completed_native_v10.py'",1)
    else:
        anchor="    shutil.copy2(TEMPLATE/'SOURCE_MANIFEST.json',D/'SOURCE_MANIFEST.json')"
        assert text.count(anchor)==1
        insertion='''
    # Numerical resolution uses the same support-consistent neural RGB and
    # known-plane image fit. The calibration batch has3 TRAIN windows; native
    # sequential RGB tracking remains an explicit deployment-only amendment.
    for name in ['support_consistent_rgb_geometry_v1.py','pixel_likelihood_goal_plane_candidate.py']:
        shutil.copy2(HERE/name,D/name)
    worker=D/'evaluate_predictor_substep_candidates.py'
    from native_implementation_patch_v14 import calibration_source
    text=calibration_source(worker.read_text())
    compile(text,str(worker),'exec');worker.write_text(text)
    manifest['parent_original_template_manifest_sha256']=sha(TEMPLATE/'SOURCE_MANIFEST.json')
    for name in ['support_consistent_rgb_geometry_v1.py','pixel_likelihood_goal_plane_candidate.py',worker.name]:manifest['files'][name]=sha(D/name)
    manifest['calibration_observer']='Neural RGB + current known-support geometric constraint + pixel-space goal fit; native sequential tracking is separately verified by its first actual policy call'
    save(D/'SOURCE_MANIFEST.json',manifest)
'''
        text=text.replace(anchor,anchor+insertion,1)
    compile(text,stem+'_v14.py','exec');(HERE/(stem+'_v14.py')).write_text(text,encoding='utf-8')
print('Completed-teacher v14 source prepared; no owner changed or GPU job launched.')
