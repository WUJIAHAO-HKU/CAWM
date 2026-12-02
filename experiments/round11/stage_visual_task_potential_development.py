"""Prepare a new task-score experiment, preserving the current native attempt."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
P='/opt/data/private/qawm_assembly'
R=P+'/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
D=R+'/intermediate-M0-H5-complete-native-v31-visual-task-score'

def main():
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import hashlib,json,shutil
R=Path(%r);D=Path(%r);old=R/'intermediate-M0-H5-complete-native-v30-contact-reference-QA'
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
progress=read(R/'native-v30-public-progress-v1/status.json')
assert progress['phase']=='complete' and progress['frames']==25
assert progress['optimizer_updates']==0 and progress['executed_actions']==0
first,last=progress['rows'][0],progress['rows'][-1]
assert last['tool_object_distance_um'][0]>2*first['tool_object_distance_um'][0]
assert all(all(row['geometry_valid'][0]) and row['velocity_valid'][0][0] for row in progress['rows'])
if D.exists():raise RuntimeError('Preserve existing task-potential experiment')
D.mkdir();shutil.copytree(old/'package',D/'package')
for name in ['TRAINING_PROTOCOL.json','training-receipt.json','VISUAL_GEOMETRY_BINDING.json',
             'TEMPORAL_RGB_BINDING.json','ROBOT_DOMAIN_REGRESSION.json','run_H5_native_development_owner.py']:
 shutil.copy2(old/name,D/name)
source=read(old/'plan.json')['planner']['path'];shutil.copy2(source,D/'original-formal-mppi.py')
(D/'PUBLIC_TASK_PROGRESS_MOTIVATION.json').write_text(json.dumps(dict(
 source=str(R/'native-v30-public-progress-v1/status.json'),source_sha256=sha(R/'native-v30-public-progress-v1/status.json'),
 first_public_estimate=first,last_public_estimate=last,actual_original_checkpoint=progress['checkpoint_sha256'],
 private_geometry_or_contact_feedback_used=False,interpretation='Observed retreat motivates a prospective task-score experiment; reward-model causality is not established'),indent=2))
print('prepared')
'''%(R,D)
        execute(c,'python3 -c '+shlex.quote(code))
        helper=(HERE/'visual_task_potential_v1.py').read_bytes();compile(helper,'visual_task_potential_v1.py','exec')
        with s.open(D+'/package/visual_task_potential_v1.py','wb') as f:f.write(helper)
        code=r'''from pathlib import Path
import hashlib,json
D=Path(%r);old=D.parent/'intermediate-M0-H5-complete-native-v30-contact-reference-QA';pkg=D/'package'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
save=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
text=(D/'original-formal-mppi.py').read_text()
anchor='    return score,valid'
assert text.count(anchor)==1
text=text.replace(anchor,'    from visual_task_potential_v1 import terminal_score\n    return terminal_score(prediction,budget,score,valid)',1)
compile(text,'visual-task-formal-mppi.py','exec');(pkg/'visual-task-formal-mppi.py').write_text(text)
policy=pkg/'diagnostic_policy.py';text=policy.read_text();anchor='        self._reference_physics=executor_copy.deepcopy(self.model.physics)'
assert text.count(anchor)==1
text=text.replace(anchor,'        from visual_task_potential_v1 import install as task_potential\n        self._task_potential=task_potential(self.model)\n'+anchor,1)
anchor="        record['physics_optimization']=dict(self._optimization_counters)";assert text.count(anchor)==1
text=text.replace(anchor,"        record['visual_task_potential']=__import__('copy').deepcopy(self._task_potential)\n"+anchor,1)
compile(text,str(policy),'exec');policy.write_text(text)
manifest=json.loads((pkg/'source-manifest.json').read_text())
for name in ['visual_task_potential_v1.py','visual-task-formal-mppi.py','diagnostic_policy.py']:manifest['files'][name]=sha(pkg/name)
save(pkg/'source-manifest.json',manifest)
plan=json.loads((old/'plan.json').read_text());package=dict(path=str(pkg),sha256=sha(pkg/'source-manifest.json'))
plan.update(package=package,development_source=package,planner=bind(pkg/'visual-task-formal-mppi.py'),
 diagnostic_execution_receipt=bind(policy),training_protocol=bind(D/'TRAINING_PROTOCOL.json'),frozen_training_receipt=bind(D/'training-receipt.json'),
 temporal_RGB_geometry_binding=bind(D/'TEMPORAL_RGB_BINDING.json'),executor_agreement_receipt=str(D/'FIRST_EXECUTOR_AGREEMENT.json'),
 visual_observability=dict(plan['visual_observability'],source=bind(pkg/'visual_observability_mppi.py')),
 native_QA_execution=dict(plan['native_QA_execution'],source=bind(pkg/'buffered_native_geometry_qa.py')),
 visual_task_potential=dict(source=bind(pkg/'visual_task_potential_v1.py'),
  scope='Prospective DEVELOPMENT scoring amendment, frozen before this trial; learned reward and full architecture retained',
  independent_evaluation_or_QAT_score_binding_changed=False,same_scoring_required_across_future_comparisons=True),
 execution_scope='H5-complete full-model DEVELOPMENT with explicit predicted-geometry terminal task potential; no formal SR or completed-task claim')
save(D/'plan.json',plan)
save(D/'READY.json',dict(phase='prepared_task_score_development_not_started',plan=bind(D/'plan.json'),
 full_model_weights_unchanged=True,existing_training_or_native_jobs_interrupted=False,formal_SR=None))
print(json.dumps(dict(root=str(D),plan=bind(D/'plan.json'),helper=bind(pkg/'visual_task_potential_v1.py'))))
'''%D
        result=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
        (HERE/'VISUAL_TASK_POTENTIAL_DEVELOPMENT_PREPARED.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(json.dumps(result))
    finally:s.close();c.close()

if __name__=='__main__':main()
