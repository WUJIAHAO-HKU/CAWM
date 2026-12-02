"""Keep actual new executions and failures outside formal result tables."""
from pathlib import Path
import datetime,json,shlex,subprocess,sys
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
subprocess.run([sys.executable,str(HERE/'record_priority_h10_pipeline_v1.py')],check=True)
v=json.loads((HERE/'ROUND11_LATEST.json').read_text(encoding='utf-8'));a=v['A100'];n=v['native']
value=dict(schema='qawm-actual-A2-native-and-CPU-resource-progress-v1',recorded_at=datetime.datetime.now().astimezone().isoformat(),
    actual_training_counts={k:r['actual_committed_updates'] for k,r in a['training'].items()},
    actual_CPU_quota_cores=a['actual_container_CPU_quota_cores'],
    own_additional_seeds_preserved=a['additional_seed_preserved_checkpoint_counts'],
    quota_aware_resumption=a['additional_seed_CPU_quota_owner'],
    native32_terminal=n['support_consistent_RGB_v32_status'],native32_QA=n['support_consistent_RGB_v32_full_rate_QA'],
    native32_RGB_progress=n['native32_completed_public_progress'],
    actual_A2_native=n['actual_A2_native_status'],actual_A2_native_owner=n['actual_A2_native_owner'],
    actual_A2_processes=n['actual_A2_native_processes'],A2_actual_CPU_current_RGB_proof=n['actual_A2_native_current_RGB_CPU_proof'],
    A2_failed_fixed_TRAIN_calibration=n['actual_A2_numerical_calibration'],
    A2_original_fine_numerics=n['actual_A2_original_fine_fallback'],
    formal_QAT_updates=a['formal_QAT_updates_by_recipe'],formal_Task2_SR=None,
    QAT_owner=a['QAT_owner'],full_teacher_native_watcher=v['native_full_teacher_watcher'],
    standalone_speed_or_success_claim=False,positive_contact_label_count_not_a_new_training_or_QAT_gate=True,
    next=['Continue full M0/A2 actual H10 updates with the frozen source and datasets',
          'Let the actual separately trained A2 H5 native trial reach its endpoint or failure; retain its calibration failure and original fine solver',
          'Read native32 terminal public RGB/proprioception to identify the all-candidate failure without interrupting native GPU work',
          'Resume additional own seed grounding only when measured container CPU quota permits; do not bypass provider quotas',
          'Actual full M0 completion starts matched ordinary/contact FP16/W8A8 QAT and full-teacher native calibration; A2 completion hands GPU1 to A1/A3'])
raw=json.dumps(value,indent=2)+'\n';(HERE/'ACTUAL_A2_AND_CPU_RESOURCE_PROGRESS.json').write_text(raw,encoding='utf-8')
c=connection('219.223.181.7',25118);s=c.open_sftp()
try:
 doc='/opt/data/private/qawm_assembly/Mini/doc'
 with s.open(doc+'/experiment_20261102_actual_A2_and_CPU_resource_progress.json','w') as f:f.write(raw)
 heading='### 2 November 2026: retain native32 terminal failure, run the actual A2 model, and respect measured CPU quota'
 note=(heading+'\n\n'
  'Native32 naturally terminated after26 completed controls with PlanningFailure(no_feasible_candidates); success wasfalse and all16 candidates at its final call were infeasible. '
  'The native simulator retained400 physical/QA ticks per control, with2117 actual contact-positive frames using original live reference snapshots; all2117 reconstructed contact summaries agreed. These remain private QA, not training contact labels or successful grasp evidence. '
  'A completed-prefix CPU replay uses only its27 saved current dual-RGB frames, robot telemetry and the same declared priors. It estimates approach from85.66um tool-object distance atframe0 to44.06um atframe24, followed by55.11um atframe26; estimated goal distance remains about143.09um atframe26. These are image-based estimates and do not establish true pose accuracy or pick/place success. '
  'The initial replay export failed because ProcessBelief is a local Python class. Its failure/source were preserved, and a read-only replay exports nested plain tensor dictionaries instead. '
  'The independently trained A2-H5 checkpoint has988136 actual neural parameters, PooledRelationMLP and real counts5000/100/100/0, checkpointSHAdf4dd34f9133afe926ff8c0597af9d226ee55ea80b09e1fe0dd7f86c49987ecd. '
  'The registered native factory first failed a CPU proof because that proof requested the CUDA-graph executor; the original failure remains, while an explicit tensor-CPU proof constructed and observed the actual A2 with valid initial geometry and velocity. The real native GPU plan continues to request its CUDA executor. '
  'A separate A2 calibration reused the same3 fixed TRAIN windows and numerical criteria as M0. Its initial nested-directory helper import failed and was repaired; its actual A2 current-RGB history then failed the original readiness check. This result is retained asfailed, with no coarse resolution admitted. '
  'A2 native development therefore keeps the original fine predictor and its actual online observation validity checks, without promoting calibration flags or fabricating a ready window. Native work uses the same full observation/graph/physics pipeline appropriate to the named ablation, H5/K16/I1 budget, developmentreset202610902, explicit terminal score and300-control endpoint. It yields to the actual complete M0 export and does not enter formal SR. '
  'Additionalseed M0/A2 CPU grounding initially failed before initialization because a CUDA wrapper precreated the fresh output directory. That bootstrap was archived and the identical reference CPU trainer started real own-seed updates. '
  'Host affinity exposes112 CPUs but the actual cgroup quota is200000us/100000us=2cores. The earlier affinity-only resource decision was incorrect. The four added CPU jobs were stopped gracefully and their real checkpoints, optimizer and RNG states preserved: M0seed1=114,M0seed2=105,A2seed1=99,A2seed2=108 grounding updates, with all joint counters0. '
  'A lightweight quota-aware owner starts no workers at2cores, reserves4cores for existing GPU host work and permits one3-thread CPU worker per additional3quota cores, up to4workers. It resumes actual own checkpoints after real quota expansion and never modifies cgroup files or provider limits. '
  'The existing two GPU training sources, full neural modules, B4 joint recipe and physical laws are unchanged. Current actual counters are '+json.dumps(value['actual_training_counts'])+'. '
  'Formal QAT is still0updates and awaits the actual completed M0. No new direct-positive-label gate was added. A1/A3 continue to wait for real A2 completion and teardown; the full-teacher native watcher remains bound to actual full M0 counts and hashes. '
  'No complete Task2 success or formal Task2 SR is established. All bootstrap, calibration, serialization and native failures are retained separately from result tables.\n')
 code="from pathlib import Path;p=Path(%r);h=%r;t=%r;old=p.read_text();p.open('a').write(('\\n'+t) if h not in old else '');print('journal_updated')"%(doc+'/past_experiment.md',heading,note)
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=30).strip())
finally:s.close();c.close()
print(json.dumps(dict(actual_training_counts=value['actual_training_counts'],native_A2=value['actual_A2_native'],
 formal_QAT_updates=value['formal_QAT_updates'],formal_Task2_SR=None),ensure_ascii=False))
