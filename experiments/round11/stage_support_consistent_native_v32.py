"""Run the full-model pilot from geometrically feasible current RGB estimates."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute
from qualify_and_launch_visual_task_score import OWNER

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v32-support-consistent-RGB'

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import json,hashlib,shutil
R=Path(%r);D=Path(%r);old=R/'intermediate-M0-H5-complete-native-v31-visual-task-score'
read=lambda p:json.loads(Path(p).read_text())
proof=read(R/'support-consistent-RGB-v1/status.json')
assert proof['phase']=='actual_public_RGB_constraint_replay_complete' and proof['accepted_current_measurements']==13
assert proof['thresholds_or_visibility_flags_overridden'] is False and proof['full_neural_parameters']==1098888
assert proof['optimizer_updates']==0 and proof['private_simulator_pose_or_contact_labels_used'] is False
if D.exists():raise RuntimeError('Preserve existing support-consistent native attempt')
D.mkdir();shutil.copytree(old/'package',D/'package')
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json',
             'TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json','run_H5_native_development_owner.py','TASK_SCORE_UNIT_CHECK.json']:
 shutil.copy2(old/name,D/name)
print('prepared')
'''%(R,D)
        execute(c,'python3 -c '+shlex.quote(code))
        for name in ['support_consistent_rgb_geometry_v1.py','static_native_properties_v1.py']:
            raw=(HERE/name).read_bytes();compile(raw,name,'exec')
            with s.open(D+'/package/'+name,'wb') as f:f.write(raw)
        code=r'''from pathlib import Path
import json,hashlib
D=Path(%r);old=D.parent/'intermediate-M0-H5-complete-native-v31-visual-task-score';pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
assert sha(pkg/'support_consistent_rgb_geometry_v1.py')==json.loads((D.parent/'support-consistent-RGB-v1/status.json').read_text())['source_sha256']
policy=pkg/'diagnostic_policy.py';text=policy.read_text();anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)';assert text.count(anchor)==1
text=text.replace(anchor,'        from support_consistent_rgb_geometry_v1 import install as support_RGB\n        self._support_RGB_geometry=support_RGB(self.model)\n'+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
text=text.replace(anchor,"        record['support_RGB_geometry']=__import__('copy').deepcopy(self._support_RGB_geometry['records'][-1:])\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
driver=pkg/'run_diagnostic_native.py';text=driver.read_text();anchor='        from buffered_native_geometry_qa import install as buffered_full_rate_QA';assert text.count(anchor)==1
text=text.replace(anchor,'        from static_native_properties_v1 import install as static_properties\n        bridge._static_property_execution=static_properties(bridge)\n'+anchor,1)
compile(text,str(driver),'exec');driver.write_text(text)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['support_consistent_rgb_geometry_v1.py','static_native_properties_v1.py','diagnostic_policy.py','run_diagnostic_native.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((old/'plan.json').read_text());package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,planner=bind(pkg/'visual-task-formal-mppi.py'),diagnostic_execution_receipt=bind(policy),
 training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(plan['visual_observability'],source=bind(pkg/'visual_observability_mppi.py')),
 native_QA_execution=dict(plan['native_QA_execution'],source=bind(pkg/'buffered_native_geometry_qa.py')),
 visual_task_potential=dict(plan['visual_task_potential'],source=bind(pkg/'visual_task_potential_v1.py')),
 support_RGB_geometry=dict(source=bind(pkg/'support_consistent_rgb_geometry_v1.py'),
  actual_completed_public_replay=bind(D.parent/'support-consistent-RGB-v1/status.json'),
  no_contact_labels_or_geometry_valid_flags_overridden=True,
  scope='Current RGB pose inference with declared support/cube nonpenetration lower bound and original3px image residual; inference-only amendment'),
 native_static_properties=dict(source=bind(pkg/'static_native_properties_v1.py'),
  original_joint_limit_and_local_COM_values_rechecked_each_control=True,
  current_pose_velocity_contacts_and_forces_never_cached=True,latency_improvement_not_yet_measured=True),
 execution_scope='Full H5-complete model DEVELOPMENT with current RGB support consistency, explicit predicted task potential and original static SDK property reuse; full300-control endpoint retained')
save(D/'plan.json',plan);save(D/'READY.json',dict(phase='support_consistent_RGB_native_prepared',plan=bind(D/'plan.json'),
 full_neural_parameters=1098888,actual_float_training_or_QAT_source_changed=False,formal_SR=None))
print(json.dumps(dict(root=str(D),plan=bind(D/'plan.json'))))
'''%D
        prepared=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        owner=OWNER.replace('intermediate-M0-H5-complete-native-v30-contact-reference-QA','intermediate-M0-H5-complete-native-v31-visual-task-score')
        owner=owner.replace('DEVELOPMENT_TASK_SCORE_RESOURCE_CUTOFF.json','DEVELOPMENT_RGB_SUPPORT_RESOURCE_CUTOFF.json')
        owner=owner.replace('Public RGB/proprioception replay shows tool retreat88to219um with nearly stationary object; compare prospective explicit task score rather than spend the remaining300-control budget on this inspected development prefix',
            'Thirteen current RGB measurements place the cube centre2.3to2.9um below the orientation-independent known-support bound. A prospective current-RGB constraint passed all original3px image checks and preserves original validity flags; replay and partial native run are retained, not used for training or formal SR')
        owner=owner.replace('prospective_visual_task_score_native_owner_started','support_consistent_RGB_native_owner_started')
        compile(owner,'launch_support_RGB_after_owned_teardown.py','exec')
        with s.open(D+'/launch_support_RGB_after_owned_teardown.py','w') as f:f.write(owner)
        code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen(['python3','-u',str(D/'launch_support_RGB_after_owned_teardown.py')],stdout=(D/'handoff.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D),prepared=%r);(D/'HANDOFF_DEPLOY.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,prepared)
        deployment=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'SUPPORT_CONSISTENT_RGB_NATIVE_V32_DEPLOY.json').write_text(json.dumps(deployment,indent=2),encoding='utf-8');print(json.dumps(deployment))
    finally:s.close();c.close()

if __name__=='__main__':main()
