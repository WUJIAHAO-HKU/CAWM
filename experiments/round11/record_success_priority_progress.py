"""Register the explicit user protocol amendment and actual restarted trial."""
from pathlib import Path
import datetime,hashlib,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
native=json.loads((HERE/'SUCCESS_PRIORITY_NATIVE_V1_DEPLOY.json').read_text(encoding='utf-8'))
complete=json.loads((HERE/'SUCCESS_PRIORITY_COMPLETE_V16_DEPLOY.json').read_text(encoding='utf-8'))
binding=dict(schema='qawm-Task2-endpoint-priority-operational-binding-v1',
 user_instruction='Do not stop solely on penetration; prioritize main-model task success',protocol=complete['protocol'],
 complete_teacher_handoff=complete,native_development=native,
 scope='All future Task2 model/baseline/ablation/precision comparisons; Task1 unchanged',
 prior_attempts_not_reclassified=True,complete_endpoint_unchanged=True,actual_native_QA_flags_retained=True)
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
 path='/opt/qawm-contact/round11/matched-contact-campaign-v5-visual-reference/operations/TASK2_SUCCESS_PRIORITY_QA_AMENDMENT.json'
 with s.open(path,'w') as f:f.write(json.dumps(binding,indent=2)+chr(10))
finally:s.close();c.close()
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
v=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'));a=v['A100'];n=v['native']
result=dict(recorded_at=datetime.datetime.now().astimezone().isoformat(),user_protocol=binding,
 actual_float_counts={k:x['actual_committed_updates'] for k,x in a['training'].items()},
 QAT=a['QAT_owner'],formal_QAT_updates=a['formal_QAT_updates_by_recipe'],
 QAT_entry_source_repair=a['actual_QAT_teacher_entry_binding_proof'],additional_seed_joint_queues=a['additional_seed_joint_queues'],
 previous_native_terminal=n['contact_consistent_trial_native'],current_native=n['success_priority_native_status'],
 actual_native_processes=n['success_priority_native_processes'],extra_seed_grounding=n['native_CPU_offload_seed_statuses'],
 formal_Task2_SR=None,complete_Task2_success_not_yet_established=True)
raw=json.dumps(result,indent=2)+chr(10);(HERE/'SUCCESS_PRIORITY_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 doc='/opt/data/private/qawm_assembly/Mini/doc'
 with s.open(doc+'/experiment_20261102_success_priority.json','w') as f:f.write(raw)
 heading='### 2 November 2026: user authorizes complete-task endpoint priority with nonterminating native QA'
 note=(heading+'\n\n'
  'The preceding full learned H5development run ended after58actual controls because native QA found a minimum outer CAD gap-0.7159709705um and263original-mesh crossing ticks in its final control. Its incomplete300-control endpoint remainsfalse; it was not retroactively converted to a successful task. Recorded development-only policy calls had median7.1831s and mean15.3236s, with CPU training overlap and first executor preflight included in raw accounting; these are not formal standalone inference benchmarks.\n\n'
  'The user explicitly instructed that penetration should not stop progress and that main-model task success is the priority. The revised episode runner retains every actual failed QA entry in native_QA_advisories and continues policy-driven execution. It never sets a failed passed flag true, modifies actions, adjusts native physics or removes any model constraint. SDK exceptions, invalid actions and sensor-contract failures remain failed attempts. The original300-control endpoint, lifted-object requirement,5umtarget tolerance, release/withdrawal criteria and last10stable controls remain unchanged. The same amended termination rule is registered for future Task2methods/baselines/ablations/precisions; Task1is unchanged. Prior attempts keep their original protocol and outcomes.\n\n'
  'A new actual M0-H5success-priority developer trial was launched under the native shared lease using the preserved1098888-parameter full model with5000/100/100/0updates. The actual complete-teacher watcher was upgraded tov16to carry the same episode rule when the real full M0finishes. Float training, QATwaiting and own-seed CPUworkers were not restarted. No diagnostic open-loop controller or replay was launched after the user changed the priority. This remains development, and no formal Task2SRor complete grasp/place/release success is yet established.\n\n'
  'A separate prospective QATstartup path defect was corrected: the teacher full_source_files table describes the H10trainer entry directory, while neural model_source is a different directory. The new v8QATsource verifies both sources at their proper explicit paths and retains the complete float-teacher budget guard. An actual committed H10checkpoint passed entry-file SHAchecks, the wrong neural-only directory was refused, and the still-incomplete40-H10-update teacher was refused as a formal QATteacher. The idle QATowner was replaced byv12; formal updates remain0.\n\n'
  'Two additional-seed joint queues were registered behind real primary completions: GPU0waits for seed0M0and pairedQAT, then fits ownM0seeds1/2and their ownQAT; GPU1waits for seed0A2/A1/A3, then fits ownA2seeds1/2. Each requires a returned actual5000-update own-seed grounding checkpoint and continues its optimizer/RNG through100H1,100H5and100H10updates. The additionalH10entry retains identical trainer bytes and changes only the seed0-only admission condition to explicit ownseed1/2binding; the new helper/source digest is disclosed separately. Queue registration itself contributed0joint/QATupdates.\n\n'
  'Current actual float counts: '+json.dumps(result['actual_float_counts'])+'. Current native state and verified command lines, extra-seed counts and immutable protocol/source bindings are retained in the companion JSON.\n')
 code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write((chr(10)+t) if h not in old else '');print('journal_updated')"%(doc+'/past_experiment.md',heading,note)
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=30))
finally:s.close();c.close()
print(json.dumps(dict(counts=result['actual_float_counts'],native=result['current_native'],verified_native_processes=result['actual_native_processes'],QAT=result['QAT'],formal_QAT_updates=result['formal_QAT_updates'])))
