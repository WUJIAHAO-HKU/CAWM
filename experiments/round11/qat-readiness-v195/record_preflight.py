"""Record actual CPU QAT construction evidence without promoting training status."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import hashlib,json

D=Path(__file__).resolve().parent;L=D.parent
workspace=L.parents[2]
evidence=json.loads((D/'LIVE_PREFLIGHT_R2.json').read_text(encoding='utf-8'))
report=evidence['CPU-H1-r2/REPORT.json']
assert report['all_profiles_valid'] and report['actual_optimizer_updates']==0
assert report['teacher_and_master_weights_unchanged'] and not report['CUDA_initialized']
assert len(report['quantized_operators'])==35
for row in report['scale_report'].values():
    assert row['weight']['calibrated'] and row['activation']['calibrated']
record={k:v for k,v in report.items() if k!='scale_report'}
record.update(date=datetime.now(timezone(timedelta(hours=8))).isoformat(),
    goal_status='active',turn_classification='progress',
    full_evidence_sha256=hashlib.sha256((D/'LIVE_PREFLIGHT_R2.json').read_bytes()).hexdigest(),
    quantized_operator_count=35,
    first_auditor_attempt='Failed because the read-only auditor installed the instance imagine wrapper before quantization; retained separately. Actual registered QAT already uses the correct order.',
    corrected_auditor_order='restore -> prepare_switchable -> matched_observer, identical to the registered QAT source',
    formal600_QAT_actual_updates=0,
    next_action='Keep float600 training and native development running; immutable600 M0 automatically triggers fresh calibration and paired600 QAT. This 400-update engineering audit does not replace that teacher or its calibration.')
(D/'EXPERIMENT_RECORD_V195.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
(doc/'round11_QAT_full_profile_startup_v195.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
history=doc/'past_experiment.md'
entry='''

### 2026-11-04 — v195: complete-model QAT construction and profile preflight

The read-only CPU preflight loaded the immutable repaired 400-update M0 (SHA
`a36d890acbca91f2aff195046cf5457ecffdd4376a9019c70b5362d306f589c1`), retaining
all 1,098,888 parameters and the same projected rigid-body dynamics. All 35
quantized operators obtained valid weight/activation scales. Both FP16 and
W8A8 produced valid predictions on all four members of one existing H1
training batch. Maximum position differences against the float teacher were
0.00373 and 0.12806 micrometres, respectively, on this batch only.

The audit took 54.14 seconds, initialized no CUDA context, changed no master
or teacher tensor, and committed zero optimizer updates. It is engineering
readiness evidence, not a QAT accuracy result or final-teacher calibration.
The first auditor attempt used the wrong wrapper installation order and is
retained as failed; the actual registered QAT entry already had the correct
restore/quantize/observer order. New600-teacher QAT remains at zero updates,
queued behind M0 completion, with both paired recipes and fresh calibration.
Evidence: `round11_QAT_full_profile_startup_v195.json` and the full scale report
in `outputs/qawm-contact-paper-cvpr2026/round11/qat-readiness-v195/`.
'''
if 'v195: complete-model QAT construction' not in history.read_text(encoding='utf-8'):
    with history.open('a',encoding='utf-8') as f:f.write(entry)
hpath=L/'rigid-position600-v182/GOAL_HANDOFF.json'
h=json.loads(hpath.read_text(encoding='utf-8'))
h['QAT_CPU_preflight_v195']=record
h['schema']='qawm-active-paper-goal-handoff-v195'
h['latest_update']=record['date'];h['latest_record']=str(D/'EXPERIMENT_RECORD_V195.json')
hpath.write_text(json.dumps(h,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(record=str(D/'EXPERIMENT_RECORD_V195.json'),operators=35,profiles=list(report['profiles']),actual_updates=0)))
