from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json
D=Path(__file__).resolve().parent;L=D.parent;workspace=L.parents[2]
record=json.loads((D/'EXPERIMENT_RECORD_V199.json').read_text(encoding='utf-8'))
live=json.loads((D/'LIVE_EVALUATION.json').read_text(encoding='utf-8'))
published=json.loads((D/'PUBLISHED.json').read_text())
assert live['active']['job']=='M0-frozen-current-v199-final_test-H10'
assert live['owner_process'] and live['worker_process'] and not live['technical_repair']
record.update(date=datetime.now(timezone(timedelta(hours=8))).isoformat(),publication=published,
              behavior_preservation=json.loads((D/'BEHAVIOR_PRESERVATION.json').read_text()),
              current_independent_test={k:live[k] for k in ['epoch','assigned','completed','successes','complete_cohort_SR','active','owner_process','worker_process','current']},
              development_interruption=json.loads((D/'DEVELOPMENT_TRANSITION.json').read_text()),
              source_files={name:hashlib.sha256((D/name).read_bytes()).hexdigest() for name in ['freeze_current.py','prepare_native.py','frozen_checkpoint_admission_v199.py','read_live.py']})
record['formal_cohort']['publication_pending']=False
record['formal_cohort']['started']=live['current']['SDK_started']
(D/'EXPERIMENT_RECORD_V199.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
(doc/'round11_user_training_stop_current520_independent_test_v199.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
history=doc/'past_experiment.md';entry='''

v199 execution update: the frozen520 package passed source/receipt admission
and published all32 previously registered final-test resets. Seventy-five of
the77 existing source files are unchanged. The policy class AST is identical
after normalizing its admission-scope string; the remaining changes are the
actual520 checkpoint guard and the simulator timing-scope label. Neural and
physical equations, MPPI and task scoring are unchanged. The old500-development
episode was explicitly cancelled at98 controls to honor the user's transition;
its full partial trajectory and cancellation reason remain preserved, and no
fresh-test episode was interrupted. Native evaluation owner48517 now runs worker
26225 on the first fresh seed2026114601. Isaac initialization finished and the
full learned policy entered its first planning call. No episode result exists
yet. The original600-only guard/protocols remain archived unchanged. The newly
versioned current-checkpoint study records520 actual training commits and must
not be presented as a completed600-update curriculum. Do not resume training.
'''
if 'v199 execution update:' not in history.read_text(encoding='utf-8'):
    with history.open('a',encoding='utf-8') as f:f.write(entry)
hp=L/'rigid-position600-v182/GOAL_HANDOFF.json';h=json.loads(hp.read_text(encoding='utf-8'))
h['user_training_stop_v199'].update(fresh_main_test_in_preparation=False,independent_test_published=True,
                                   evaluation_job=published['job'],publication=published,current=record['current_independent_test'])
h['native_package'].update(job=live['active']['job'],owner_pid=48517,worker_pid=live['active']['worker_pid'],seed=live['active']['seed'],
                           source=published['package'],checkpoint=record['freeze']['export']['checkpoint'],
                           authoritative_remote_plan_sha256=published['plan_sha256'],split='final_test',observed_controls=live['current']['executed_controls'])
h['automatic_final_evaluation_publisher']={'phase':'user_stopped_superseded_by_current520_evaluation','previous_pid':25018}
h['QAT_new_queue']['phase']='user_paused_before_calibration'
h['monitor_actions']=['Do not restart float training, ablations, QAT,600 relay or600-only publisher; latest user instruction pauses training.',
                      'Monitor frozen-current-evaluation-v199/read_live.py and the native M0-frozen-current-v199-final_test-H10 job. First32-test worker26225 is live.',
                      'Keep520 checkpoint e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8 and frozen package6e5787d847a08b7a3105c11c975bc4f744076e6b720dcd89ed4152f38a83d14e unchanged during the independent cohort.',
                      'Count actual assigned outcomes with Wilson intervals; do not report0/32 while no episodes completed. Preserve technical attempts separately and retain all task failures.',
                      'The500-development interruption at98 controls is an explicit user-priority handoff, not a completed SR episode; original records retained.400 development2/2 remains separate.',
                      'No test-outcome-based retraining, calibration or checkpoint selection on this cohort. A later resumed training study needs a prospective fresh final cohort.']
h['latest_record']=str(D/'EXPERIMENT_RECORD_V199.json');h['latest_update']=record['date']
hp.write_text(json.dumps(h,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(record=str(D/'EXPERIMENT_RECORD_V199.json'),actual_training_updates=520,test_seed=live['active']['seed'],SDK_started=live['current']['SDK_started'],completed=live['completed'])))
