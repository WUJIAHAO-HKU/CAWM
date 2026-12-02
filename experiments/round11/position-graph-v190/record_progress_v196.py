"""Record full-chain proof and development-only release diagnostics."""
from pathlib import Path
from datetime import datetime,timezone,timedelta
import csv,json
D=Path(__file__).resolve().parent;L=D.parent;workspace=L.parents[2]
train=json.loads((D/'LIVE_TRAIN_V194.json').read_text())
native=json.loads((D/'LIVE_NATIVE_V194.json').read_text())
proof=train['h10_comparison'];assert proof['all_passed']
assert all(v['bitwise_equal'] for v in proof['fields'].values())
assert train['owner_proc']['state']!='T'
counts={}
for path,status in train['run_statuses'].items():
    variant=path.split('/')[1];p=status.get('phase_updates')
    if p and sum(p.values())>sum(counts.get(variant,{}).values()):counts[variant]=p
release=list(csv.DictReader((L/'qat-readiness-v195/SECOND_SEED_OFFLINE_CONTROLS.csv').open()))
release=[r for r in release if int(r['control']) in [69,70,71,72]]
record=dict(schema='qawm-full-H10-graph-proof-and-release-diagnostics-v196',
    date=datetime.now(timezone(timedelta(hours=8))).isoformat(),goal_status='active',
    turn_classification='progress',full_H10_proof=proof,
    observed_full_H10_speed_ratio=proof['reference_seconds']/proof['candidate_seconds'],
    whole_policy_speedup_established=False,native_deployed=False,
    native_qualification=json.loads((D/'LIVE_NATIVE_REPLAY_V194.json').read_text()),
    training_counts=counts,training_owner=train['owner_proc'],
    training_worker=train['owner_worker'],training_snapshot_epoch=train['epoch'],
    native_current={k:native[k] for k in ['epoch','active','current','episode_directory']},
    QAT_new_teacher_actual_updates=0,QAT_old_teacher_updates=dict(ordinary=178,contact=178),
    release_diagnostics=dict(seed=2026112102,model='immutable repaired400 M0',
        episode_still_running=True,comparison_controls=release,
        interpretation='A release-stage prediction discrepancy exists: at control70 next-Z error39.07um, at control71 next-XY error26.79um. This is not solely an RGB completion-monitor artifact. Perception, contact mode and physical transition contributions are not yet isolated.',
        ground_truth='Separate offline labels only; no training input, planner input, or live stopping change',
        prospective_action='Keep the current episode and uniform600 training intact. Reassess release predictions with the fixed600 checkpoint before changing any matched training recipe or task cost.'),
    final32_started=False,formal_SR=None,
    next_actions=['Finish current development episode and preserve its complete outcome.',
                  'Native owner20224 runs sequential reference/candidate whole-MPPI replay after the episode releases the GPU; admit only an equivalent useful acceleration.',
                  'Continue uniform600 float training; new600 M0 triggers fresh calibrated paired600 QAT automatically.',
                  'Freeze runtime/checkpoints before publishing the new32-seed common-condition final cohort.'])
path=D/'EXPERIMENT_RECORD_V196.json';path.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
(doc/'round11_full_chain_speed_and_release_diagnostics_v196.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
history=doc/'past_experiment.md'
entry='''

### 2026-11-04 — v196: full H10 equivalence passed; release error localized

The repaired R4 GPU comparison completed the same B4 H10 window in two fresh
exclusive processes. Both losses were 221.3387908935547; all recorded physical
state fields, contact probabilities and validity flags were bitwise equal.
Elapsed time was 45.09s for the current executor and43.69s for the graph candidate,
including cold capture. This approximately1.032x whole-chain observation does
not establish the isolated4.37x microkernel gain as a policy speedup. No native
package was changed. The bounded native full-MPPI replay owner20224 is queued
behind the current episode; float training resumed automatically.

Second development seed2026112102 remained active on the immutable400 M0.
Offline alignment of actual selected actions with simulator diagnostics found
release-stage one-step errors of39.07um inZ at control70 and26.79um inXY at
control71. The independent RGB monitor also observed the subsequent offset.
Thus the discrepancy is not explained solely by the completion monitor; the
relative contributions of perception, contact mode and physical transition
remain unresolved. Raw failures and the live episode remain unchanged. These
diagnostics are development evidence, with private truth used only offline.

Continue the matched600 recipe, finish the episode and whole-MPPI speed replay,
and reassess release behavior with the frozen600 checkpoint. QAT readiness
passed in v195; fresh600-teacher QAT remains queued, with zero updates. Earlier
teacher ordinary/contact continuations remain separately recorded at178 each.
Evidence: `round11_full_chain_speed_and_release_diagnostics_v196.json`.
'''
if 'v196: full H10 equivalence passed' not in history.read_text(encoding='utf-8'):
    with history.open('a',encoding='utf-8') as f:f.write(entry)
hp=L/'rigid-position600-v182/GOAL_HANDOFF.json';h=json.loads(hp.read_text(encoding='utf-8'))
h.update(schema='qawm-active-paper-goal-handoff-v196',latest_update=record['date'],latest_record=str(path))
h['training'].update(phase='matched_float_resumed_after_passed_R4',latest_verified_counts={k:{**v,'total':sum(v.values())} for k,v in counts.items()},snapshot_epoch=train['epoch'],owner_temporarily_paused_for_qualification=False)
h['training']['live_worker_pid']=train['owner'].get('worker_pid')
h['speed_candidate_v190'].update(full_H10_comparison=proof,qualifier=train['gpu_qualifier'],current_fix='R4 complete; full-H10 fields bitwise equal; native replay queued, no deployment yet')
h['native_package'].update(seed=native['active'].get('seed'),observed_controls=(native['current'] or {}).get('executed_controls'),worker_pid=native['active'].get('worker_pid'))
h['latest_full_chain_and_release_v196']=record
h['monitor_actions'].append('R4 full-H10 GPU proof passed. Local bridge48932 completed; native replay owner20224 waits the live episode lease. Do not restart terminal R4 qualifiers or the completed bridge.')
hp.write_text(json.dumps(h,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(record=str(path),counts={k:sum(v.values()) for k,v in counts.items()},native_current=record['native_current']['current'],full_H10_passed=True)))
