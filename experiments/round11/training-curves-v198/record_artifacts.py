from pathlib import Path
from datetime import datetime,timezone,timedelta
import hashlib,json

D=Path(__file__).resolve().parent;workspace=D.parents[3]
raw=json.loads((D/'CURVES_SNAPSHOT.json').read_text())
proof=json.loads((D/'VERIFICATION.json').read_text(encoding='utf-8'))
canvas=Path('C:/Users/吴家豪/.cursor/projects/c-Users-Documents/canvases/QAWM-training-latest.canvas.tsx')
proof.update(canvas_source_sha256=hashlib.sha256(canvas.read_bytes()).hexdigest(),canvas_TypeScript_check='TypeScript5.9.3; strict; actual cursor/canvas declarations; no errors; JSX intrinsic shim only')
(D/'CANVAS_TYPECHECK.txt').write_text(proof['canvas_TypeScript_check']+'\n',encoding='utf-8')
(D/'VERIFICATION.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
record=dict(schema='qawm-committed-training-curves-v198',date=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            goal_status='active',turn_classification='progress',
            snapshot=raw['snapshot_dir'],snapshot_epoch=raw['epoch'],snapshot_sha256=hashlib.sha256((D/'CURVES_SNAPSHOT.json').read_bytes()).hexdigest(),
            source_logs=raw['sources'],counts=proof['float_counts'],old_teacher_QAT_updates=178,new_teacher_QAT_updates=0,
            plot_source='Base300 actual parents plus repaired rigid-position600-v182 only; discarded continuation float branch excluded',
            physical_model_boundary='Each horizon phase update100->101; raw and rolling-mean lines break at the boundary',
            smoothing='Trailing arithmetic mean of at most10 observations for float; at most5 same-H observations for QAT; reset at source boundary',
            artifacts=proof['file_SHA256'],canvas=dict(path=str(canvas),sha256=proof['canvas_source_sha256'],typecheck=proof['canvas_TypeScript_check']),
            interpretation='Main-model current-coordinate loss is comparatively stable; projected motion loss retains spikes and does not establish stable convergence. H10 has no repaired continuation records in this snapshot. Old-teacher QAT curves cannot substitute for the pending repaired600-teacher experiment.',
            known_scope='Training objective values, not held-out accuracy, metric position errors, deployed latency or SR',
            remote_training_or_policy_changed=False,all_raw_spikes_retained=True,PDF_rendered_and_visually_checked=True)
(D/'EXPERIMENT_RECORD_V198.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
(doc/'round11_committed_training_curves_v198.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
history=doc/'past_experiment.md'
entry='''

### 2026-11-04 — v198: current main, ablation and QAT curves exported

The09:20 Asia/Shanghai snapshot contains500/500/489/500 committed updates for
M0/A1/A2/A3, and178 old-teacher paired updates per QAT recipe. New repaired600
teacher QAT has0 commits.22 raw source logs and their complete-line hashes were
archived on A100 and exported locally. Float curves use the original300 parents
plus the repaired v182 branch; discarded v175 float continuation is excluded.
Each H panel breaks at the100->101 physical-projection repair boundary. All
raw spikes remain visible; trailing means reset at the boundary. QAT figures
explicitly identify the old300 teacher and do not draw a fabricated new curve.

Artifacts include three PNGs, a visually checked three-page PDF and a strict
TypeScript-checked interactive canvas. Objective values are training losses,
not held-out error or SR. The current coordinate loss is comparatively stable,
but motion prediction still has substantial spikes and does not establish
stable convergence. H10 repaired continuation had not started at the snapshot.
No training, runtime or weights were modified to generate these artifacts.
Evidence: `round11_committed_training_curves_v198.json`.
'''
if 'v198: current main, ablation and QAT curves' not in history.read_text(encoding='utf-8'):
    with history.open('a',encoding='utf-8') as f:f.write(entry)
print(json.dumps(dict(record=str(D/'EXPERIMENT_RECORD_V198.json'),canvas=str(canvas),counts=proof['float_counts'],PDF_pages=3),ensure_ascii=False))
