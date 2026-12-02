"""Preserve current evidence and the actual automatic final-evaluation queue."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import json
D=Path(__file__).resolve().parent;L=D.parent;workspace=L.parents[2]
train=json.loads((L/'position-graph-v190/LIVE_TRAIN_V194.json').read_text())
native=json.loads((L/'position-graph-v190/LIVE_NATIVE_V194.json').read_text())
extra=json.loads((D/'LIVE_NATIVE_STATUS.json').read_text())
publisher=json.loads((D/'LIVE_PUBLICATION_AND_SUCCESSES.json').read_text())
assert publisher['process_state']=='S' and '--serve' in publisher['process_command']
assert train['owner_proc'] and train['owner_worker'] and train['qat_proc']
successes=extra['completed'];assert len(successes)==2 and all(r['success'] for r in successes)
counts={}
for path,status in train['run_statuses'].items():
    v=path.split('/')[1];c=status.get('phase_updates')
    if c and sum(c.values())>sum(counts.get(v,{}).values()):counts[v]=c
speed=extra['speed_comparison'];assert speed['all_passed']
speed_summary=[dict(frame=r['frame'],passed=r['passed'],action_max_difference=r['action_max_difference'],
                    reference_policy_seconds=r['reference_timing']['policy_ms']/1000,
                    candidate_policy_seconds=r['candidate_timing']['policy_ms']/1000)
               for r in speed['comparisons']]
record=dict(schema='qawm-final600-publisher-and-two-development-successes-v197',
    date=datetime.now(timezone(timedelta(hours=8))).isoformat(),goal_status='active',turn_classification='progress',
    training_snapshot_epoch=train['epoch'],actual_training_counts=counts,
    development=dict(checkpoint_sha256='a36d890acbca91f2aff195046cf5457ecffdd4376a9019c70b5362d306f589c1',
                     actual_training_updates=400,completed_episodes=2,successes=2,
                     outcomes=[{k:v for k,v in r.items() if k!='actual_status'} for r in successes],
                     final_test_evidence=False,
                     second_episode_wall_seconds=publisher['completed']['2026112102']['episode-timing.json']['wall_s'],
                     release_error_interpretation='The second episode recovered after the recorded release-stage error and ultimately succeeded at126 task controls plus10 stable controls; the observed prediction mismatch remains a development finding.'),
    current_native={k:native[k] for k in ['active','current','epoch','episode_directory']},
    full_MPPI_equivalence=dict(passed=True,tested_histories=3,actual_actions_executed=0,
                               comparisons=speed_summary,native_deployed=False,
                               scope=speed['scope'],formal_latency_claim=False),
    final_publisher=dict(status=publisher['publisher'],process_state=publisher['process_state'],
                         process_command=publisher['process_command'],source=json.loads((D/'SOURCE_FILES.json').read_text()),
                         effect='Wait for all four actual600 exports, verify every common plan field except seven variant-specific bindings, freeze all checkpoint/source hashes before outcomes, and atomically publish prepared final32 plans to the existing lease-aware evaluation owner.',
                         outputs_published=False,GPU_work_started=False,uses_test_outcomes_for_selection=False),
    QAT=dict(new600_teacher_actual_updates=0,owner_live=True,phase=train['qat']['phase'],
             previous_teacher_updates=dict(ordinary=178,contact=178),profile_preflight_v195_passed=True),
    final_SR=None,final32_started=False,
    next_actions=['Continue matched600 float training and evaluate the immutable500 M0 on development only.',
                  'New600 M0 automatically triggers fresh train-only calibration and paired600 QAT.',
                  'All600 exports trigger publisher25018 and the matched final32 cohort.',
                  'Preserve release-stage prediction metrics, failures and all raw timing; do not claim real-time performance.'])
path=D/'EXPERIMENT_RECORD_V197.json';path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
(doc/'round11_final600_publisher_and_development_outcomes_v197.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
history=doc/'past_experiment.md'
entry='''

### 2026-11-04 — v197: two complete development successes; final evaluation publisher running

The immutable repaired400 M0 completed both registered development episodes.
Seed2026112101 succeeded in67 task controls plus10 fixed stability controls;
seed2026112102 succeeded in126 plus10. The latter recovered after the release
offset recorded in v196. Its wall time was4951.69s for13.6 simulated seconds.
The2/2 result is development evidence, with no final-test SR claim. All outcomes,
including the intermediate release discrepancy, remain preserved.

The full MPPI position-graph comparison passed on all three recorded histories:
actions, returned sequences, sampled proposals, feasibility and candidate
ranking matched. This numerical proof does not turn the isolated kernel gain
into a real-time claim. The current native runtime remains v186.

The CPU-only bounded publisher25018 passed a real-path check and is live. It
waits for actual H1/H5/H10=200/200/200 exports for all four variants, verifies
dataset/receipt/checkpoint/source bindings, freezes the existing common runtime
and all four weights, prepares every final plan before dispatch visibility,
and submits the same32 registered fresh resets to the existing exclusive GPU
queue. Every plan field is compared except the seven variant-specific identity,
checkpoint, receipt, provenance, execution-receipt and deployment fields. No
test outcomes determine publication. The queue starts zero GPU work itself.

Snapshot: M0=500,A1=484,A2=486,A3=474 actual matched updates; all owners are live.
Fresh600-teacher QAT remains queued at0; old-teacher paired fits stay separate
at178 each. Evidence: `round11_final600_publisher_and_development_outcomes_v197.json`.
'''
if 'v197: two complete development successes' not in history.read_text(encoding='utf-8'):
    with history.open('a',encoding='utf-8') as f:f.write(entry)
hp=L/'rigid-position600-v182/GOAL_HANDOFF.json';h=json.loads(hp.read_text(encoding='utf-8'))
h.update(schema='qawm-active-paper-goal-handoff-v197',latest_update=record['date'],latest_record=str(path))
h['training'].update(latest_verified_counts={v:{**c,'total':sum(c.values())} for v,c in counts.items()},snapshot_epoch=train['epoch'],live_worker_pid=train['owner'].get('worker_pid'),phase='matched_float600_continues')
h['native_package'].update(job=native['active']['job'],worker_pid=native['active']['worker_pid'],seed=native['active']['seed'],observed_controls=native['current'].get('executed_controls'),completed_episode=False,task_success=None)
h['latest_repaired_development_results']=record['development']
h['latest_whole_MPPI_speed_qualification']=record['full_MPPI_equivalence']
h['automatic_final_evaluation_publisher']=record['final_publisher']
h['monitor_actions']=[x for x in h['monitor_actions'] if 'native replay owner20224 waits' not in x]
h['monitor_actions']+=['Native replay owner20224 completed successfully, no candidate deployment. M0 repaired400 dev2/2 completed; current500-H5 development is a separate checkpoint.',
                       'Monitor native final-evaluation-publisher-v197/STATUS.json owner25018. It publishes registered final32 plans only after all four actual600 exports. Runtime changes require prospective rebinding, not silent source substitution.']
hp.write_text(json.dumps(h,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(record=str(path),development_successes=2,final_SR=None,publisher_pid=25018)))
