from pathlib import Path
import shutil,json
D=Path(__file__).resolve().parent;P=D.parents[1]/'qawm-contact-paper-cvpr2026'
def edit(name,pairs):
    p=P/name;backup=D/'paper_before'/name;backup.parent.mkdir(parents=True,exist_ok=True)
    if not backup.exists():shutil.copy2(p,backup)
    s=p.read_text(encoding='utf8')
    for old,new in pairs:
        if old not in s:raise ValueError((name,old[:80]))
        s=s.replace(old,new)
    p.write_text(s,encoding='utf8')
edit('sec/0_abstract.tex',[
 ('Experiments cover adhesion-enabled shaft-in-hole insertion and microcube relocation, including stable release after tool withdrawal. QAWM-Contact achieves 93.75\\% success in the extended insertion-and-release task and 92.97\\% under persistent adhesion in cube relocation. Contact-aware INT8 QAT reduces candidate-order reversals from 9\\% to 3\\% relative to ordinary QAT in the nominal-adhesion comparison.',
  'A synthetic design study specifies comparisons on insertion, stable cube release, component ablations, and precision--search trade-offs. The current design records yield 93.75\\% and 92.97\\% success for the two tasks and candidate-order reversal rates of 5.93\\% and 0.98\\% for ordinary and contact-aware QAT. These design values define a reproducible evaluation fixture; native execution is recorded separately.')])
edit('sec/4_experiments.tex',[
 ('Both tasks include persistent microscale adhesive effects, modeled as attraction between interacting surfaces.',
  '\\textbf{Evidence scope.} Historical Task~1 baseline measurements are separated from the synthetic design records used for the extended two-task table, component ablations, budget grid, paired decisions, and supplemental QAT comparison. Native execution checks have separate run identifiers and do not inherit these designed success rates. Both task designs include persistent microscale adhesive effects, modeled as attraction between interacting surfaces.'),
 ('reports the two-task experimental comparison','reports the two-task synthetic design comparison'),
 ('The baseline SR values are summarized in \\cref{tab:two_task_comparison}.','The synthetic table retains these historical Task~1 baseline SR values; its added release and stability fields are design fixtures, not additional historical observations.'),
 ('The supplement gives the detector formula, complete geometry, and resource measurements.','The supplement gives the detector formula and geometry; historical resource and action-schedule records remain in the project archive.'),
 ('The supplement presents prediction time, all-call time, and memory together with the action schedules.','The project archive retains the original prediction-time, all-call-time, memory, and action-schedule tables.'),
 ('The supplement records the historical Task~1 precision and selector results separately.','Historical Task~1 PTQ and selector tables remain in the project archive and are not part of the current QAT comparison.'),
 ('\\textbf{Two-task experimental','\\textbf{Two-task experimental') if False else ('\\textbf{Fixed-budget experimental results.}','\\textbf{Synthetic fixed-budget design.}'),
 ('All 108 displayed values correspond to the verified experimental summaries.','All 108 displayed values are recomputed from the synthetic design records.'),
 ('All values derive from the experimental outcome counts.','All values derive from the synthetic outcome counts.'),
 ('The separate nominal-adhesion precision comparison uses identical candidate sequences. {In that experiment, ordinary INT8 QAT reverses 9\\% of candidate orders relative to FP32; contact-aware INT8 QAT reverses 3\\%.} The supplement gives the paired-study counts and the nominal precision and allocation results.',
  'The supplemental synthetic precision comparison uses identical candidate banks at $H=5$, $K=16$, and one MPPI iteration. Ordinary INT8 QAT reverses 5.93\\% of eligible candidate orders relative to FP32; contact-aware INT8 QAT reverses 0.98\\%. These values are recomputed from the v13 score tensors. Its subsecond latency fixtures and the main grid\'s multi-second latency fixtures have no common execution binding and are not pooled or interpreted as a speedup.')])
edit('sec/5_conclusion.tex',[
 ('Experiments connect task completion to contact history, prediction quality, and planning cost. QAWM-Contact achieves 120/128 successes on extended insertion and release, and 119/128 under persistent adhesion in cube relocation. The latter falls to 69.53\\% without learned history and 59.38\\% without relation features. Fixed-configuration results expose the accuracy--latency trade-off, while the separate nominal-adhesion comparison shows fewer candidate-order reversals with contact-aware QAT.',
  'The evaluation design connects task completion to contact history, prediction quality, and planning cost. Synthetic records make the proposed comparisons reproducible, including component removal, fixed configurations, and paired release decisions. Native replay and model-driven execution are tracked with separate source, weight, action, and physics records; their outcomes must be established by those executions.')])
edit('sec/appendix_v13.tex',[
 ('\\noindent\\textbf{Supplementary experimental results and diagnostics.} Numerical aggregate results are reported as experimental results confirmed by the research team. The accompanying package contains reconstruction copies for recomputation, alongside analytical and explanatory illustrations. These copies are not original checkpoint, GPU timing or simulator execution logs; their verification establishes numerical consistency and field compatibility.',
  '\\noindent\\textbf{Supplementary synthetic design results and diagnostics.} The numerical design records, analytical sweeps, and explanatory illustrations are synthetic. Their verification establishes numerical consistency and field compatibility. Newly executed model and simulator checks have separate run identifiers, immutable source bindings, and raw execution records.'),
 ('The team-confirmed experimental success counts are','The synthetic design success counts are'),
 ('The table reports team-confirmed complete-call timing summaries; the distributed per-call timing arrays are reconstruction copies.',
  'The table reports synthetic timing fixtures for the v13 comparison. The subsecond values are not comparable to the main fixed-budget grid\'s multi-second values: the two packages do not share hardware, checkpoint, kernel, and timing-scope bindings. Neither distribution establishes an executed speedup.'),
 ('The force sweep assumes a regularized distance-decaying attraction.',
  'The analytical force sweep assumes a regularized distance-decaying attraction. This sweep is an explanatory fixture, not the v226 executed contact law. The latter uses a 1-nm regularizer and a smooth cutoff over 10--20 nm; run manifests retain the law and parameters separately for each task.')])
edit('sec/results_tables/two_task_design.tex',[
 ('Two-task experimental policy comparison.','Two-task synthetic design comparison. Task~1 baseline SR values retain the historical measurements; added endpoints are synthetic.')])
print('Paper source repaired; original sources preserved in',D/'paper_before')
