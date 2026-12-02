# Active Task 1 baseline data

The active source is `task1_baseline_source_20261101.pdf`, supplied by the user on 2026-11-01. Pages 2-3 supply the five external-baseline records in `external_baselines.csv`. The supplied percentages, counts, action schedules, latency means, and memory values match the existing CSV. `provenance.json` records the SHA-256 and exact inclusion scope.

The source explicitly identifies its QAWM and PPO values as obsolete. `fixed_configurations.csv`, `selectors.csv`, `derived_statistics.json`, and their earlier figures remain historical records. They are excluded from the current manuscript and the default plotting script. The original manuscript/data/script before this edit are retained in `qa_task1_baselines_20261101/original/`.

`task1_qawm_results_pending.csv` reserves the new QAWM-Contact evaluation. All numeric fields are empty; no old number, invented value, or zero is substituted. `task2_results_pending.csv` retains the separate Task 2 placeholders.

Each baseline uses one frozen checkpoint and 128 development episodes (groups 1215030000 and 1215030001, 64 each), with all100 actions executed. The simulation uses10Hz control and120Hz physics. The user-confirmed evaluation GPU is an RTX4090 24GB. ACT uses temporal aggregation and executes one action. DP uses EMA weights: training stopped at189131 updates and evaluation uses the validation-selected91515-update checkpoint.

Fresh-prediction latency measures a new network evaluation. All-call latency includes queued-action retrieval. Sampled peak GPU memory includes runtime overhead. Each method retains its reported timing scope and action-execution schedule; the records do not define a uniform end-to-end speed ranking. No seed error bars, inference tail latency, contact accuracy, QAT gains, or QAWM resource results are fabricated.

`python scripts/plot_results.py` regenerates the baseline-only Figure3, external resource figure, and shared LaTeX tables. It validates all five input rows and the source-PDF checksum. Figure PDFs/SVGs are vector assets and PNG previews use600dpi. Pending rows are checked for empty numeric fields. Geometry and the AutoMate endpoint remain in `task1_geometry_success.json`.
