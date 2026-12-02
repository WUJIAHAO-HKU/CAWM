"""Record actual optimizer counters, frozen packages and native execution."""
from pathlib import Path
import json,time,shlex
from transfer_public_targets import connection,read
from transfer_completed_native import execute
H=Path(__file__).resolve().parent
A='/opt/qawm-contact/round11/full-task-fixed10-matched-v1'
N='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
report=dict(schema='qawm-fixed10-real-learning-and-execution-20261102',epoch=time.time(),
            full_model_architecture_retained=True,fixed_complete_training_episodes=10,formal_Task2_SR=None)
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
    report['training']={}
    for variant in ['M0','A2','A3','A1']:
        phases={}
        for stage in ['H1','H5','H10']:
            try:
                value=read(s,A+'/runs/'+variant+'/'+stage+'/status.json')
                phases[stage]={k:value.get(k) for k in ['phase','pid','phase_updates','actual_optimizer_updates_this_block','elapsed_s','error']}
            except OSError:pass
        report['training'][variant]=phases or dict(phase='queued')
    report['training_recipe_amendment']=read(s,A+'/CURRICULUM_AMENDMENT.json')
finally:s.close();c.close()
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
    for key,name in [('native_execution','EVALUATION_STATUS.json'),('observer_repair','MEASUREMENT_POSE_TOLERANCE.json'),
                     ('optimizer_deployment','WARM_REFERENCE_DEPLOY.json'),('multistep_activation','MULTISTEP_OPTIMIZER_ACTIVATION.json')]:
        report[key]=read(s,N+'/'+name)
    state=report['native_execution'];job=N+'/jobs/'+state['job']
    report['executed_checkpoint_plan']=read(s,job+'/plan.json')
    report['first_native_executor_agreement']=read(s,job+'/FIRST_EXECUTOR_AGREEMENT.json')
    report['remaining_issue']='Full grasp, lift, transport, release and final stable placement have not yet been established; near-contact coarse/fine recomputation remains slow.'
    raw=json.dumps(report,indent=2)+'\n'
    (H/'FIXED10_LATEST_REAL_PROGRESS.json').write_text(raw,encoding='utf-8')
    target='/opt/data/private/qawm_assembly/Mini/doc/fixed10_latest_real_learning_and_execution_20261102.json'
    with s.open(target,'w') as f:f.write(raw)
    code=r'''from pathlib import Path
import json
p=Path('/opt/data/private/qawm_assembly/Mini/doc')
r=json.loads((p/'fixed10_latest_real_learning_and_execution_20261102.json').read_text())
heading='### 2026-11-02: Actual first full H10 optimizer update on the fixed10 bank'
t=(p/'past_experiment.md').read_text()
if heading not in t:
    with (p/'past_experiment.md').open('a') as f:
        f.write('\n\n'+heading+'\n\nM0 has actually completed100H1and10H5updates, and its first H10optimizer transaction has now committed. A2 has actually completed100H1updates and continued H5updates. A3/residual-off and A1/history-carry-off remain queued after the respective full variants; they are not claimed to be concurrently training. All use the same frozen10complete600HzTRAINepisodes, effectiveB4, full multi-step objective and unchanged final100/100/100budgets. Early H5/H10 exports provide development execution while the complete budgets continue.\n\nThe native runner now uses the exact package path in its immutable plan. The actual M0-H5-U10checkpoint (SHA c4170e2619d5b01afb5ecf461f0f766538d458fe81d0c72fc9432f6611ae7917) has started full-architecture closed-loop execution with H5/K16/I1and the common warm Gaussian reference. Its first full reference/accelerated planning comparison had zero maximum action difference and identical candidate/mean feasibility. The older H1prefix ended at76controls by explicit development supersession; its observations, actions and simulator diagnostics are retained and are not a completed task-SR episode.\n\nThe10umobserver tolerance repairs high-visibility RGB rejection due to estimated CAD overlap; it changes neither native collision behavior nor final placement criteria. Both old10-update and newer69-update checkpoints passed55/55causal recorded public-observation frames under this profile. This replay is not a task success. CPU numerical comparisons on recorded frames31/49/53retain all constraints and all failed cases; no success, speed advantage or new solver-admission flag is inferred from these comparisons. The remaining real objective is complete learned grasp/lift/transfer/release/stability, and near-contact coarse/fine recomputation remains a timing issue. No full Task2success or final independent-test SR has yet been established.\n')
print('actual_learning_and_execution_journal_saved')
'''
    print(execute(c,'python3 -c '+shlex.quote(code),timeout=10))
finally:s.close();c.close()
print(json.dumps(dict(path=str(H/'FIXED10_LATEST_REAL_PROGRESS.json'),formal_Task2_SR=None)))
