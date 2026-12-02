# Mini research instructions

These instructions apply to every Mini experiment, including Mini-related code
in `src/qawm_assembly`, `scripts`, tests, datasets and run launchers.

## Research goal

The user refers to [InsertionWM / Generalizable Robotic Insertion with World
Models](https://arxiv.org/html/2609.28258v1) and intends to publish a paper.
Improve the learned VLA/WAM and its native learned-model planner. Describe this
project as an InsertionWM-inspired Mini adaptation with disclosed differences;
do not claim an exact reproduction, camera-only control, or real-world transfer
without corresponding experiments.

## Ground-truth boundary

- Never feed exact simulator socket/plug pose, exact socket orientation, exact
  object-relative error, simulator-derived exact goal, contact/seating truth,
  future outcomes, or diagnostic geometry into the policy, encoder, planner,
  action selection, recovery triggers, budget selector, or action postprocessing.
- Use the versioned noisy/estimated socket position **and orientation** contract.
  Recompute the goal and all socket-relative features from the same estimate and
  a declared fixed task-frame calibration. Do not leave an exact-goal bypass,
  change only the quaternion, or mask socket fields after relative preprocessing.
- RGB and declared robot proprioception/controller memory are permitted. The
  current experiment retains simulator EE/joint/velocity/controller telemetry;
  disclose that assumption rather than calling the whole state nonprivileged.
- The simulator may use truth internally for physics, initialization, and a
  separately identified synthetic sensor generator that emits noisy estimates.
  This is a simulated measurement model, not a learned visual pose estimator.
  Sensor truth and exact/raw states must never cross the policy-input boundary.
- Ground truth may remain in separate diagnostics and evaluation labels, and
  may define environment rewards during RL. Such rewards/labels are training
  feedback, not policy observations. A runtime success detector must not choose
  actions or silently terminate/hold the robot to improve reported success.
- For new training, default to RGB + the effective noisy state, executed actions
  and declared environment rewards. Do not add exact-state teacher latents,
  privileged pose regression targets or privileged action demonstrations. The
  completed encoder adaptation used privileged teacher supervision; preserve and
  disclose that historical lineage when warm-starting it. Do not relabel it as
  ground-truth-free pretraining.
- Preserve old recordings/checkpoints. Treat historical exact-orientation/goal
  results as a separate information condition, not the main compliant baseline.

## Actions and task

- No coded alignment, insertion, descent, hold or recovery controller in a
  learned-model result. Diagnostic controllers must be explicitly labeled and
  excluded from model-only rankings and new training demonstrations.
- Standard robot servos and native WAM/MPC optimization remain permitted; disclose
  the current ideal reference servo. The arm must move the held stick into the
  socket, and the socket must remain physically stationary within an episode.
- Training reset curricula are permitted if disclosed and physically valid.
  They must not replace nominal evaluation resets or cause automatic insertion.

## Experiments and publication records

- Inspect processes and the shared GPU lease before launching. Queue behind
  existing work; never kill someone else's processes. Use bounded jobs with
  owned-process cleanup, live status and explicit actual optimizer-step counts.
- Freeze/version the effective input contract, noise units/distribution/frame/
  persistence/seeds, goal calibration, trainable weights, objectives and budgets
  before training. Match sensing and planning budgets between comparison models.
- Separate training, prediction holdout, development and fresh evaluation by
  reset group. Never train on inspected development/evaluation episodes.
- Report old flags, retained-observed insertion and retained-final insertion
  separately. Current user priority (19 October 2026): **focus on old flags
  first**. Use `old_detector_success` as the primary endpoint for new model
  improvement experiments; retained metrics remain secondary diagnostics.
  Keep historical retention-primary protocols/results unchanged. Never present
  old-flag SR as evidence of lasting insertion.
- Preserve failures, seed-level results, uncertainty, checkpoint/data/source
  hashes and raw versus effective input audits. Verify stationary socket pose.
  Checkpoint selection must precede fresh test outcomes; no automatic promotion
  based only on loss or a small exploratory SR increase.
- Update `Mini/doc/past_experiment.md` and an experiment document in `Mini/doc/` with
  actual progress, results, limitations and the next decision. Keep historical
  protocols and frozen source snapshots unchanged. Use Asia/Shanghai dates.

## Evaluation latency and parameter recording

For every Mini evaluation, including each baseline and fitting seed, follow
[EVALUATION_METRICS_REQUIREMENTS.md](doc/EVALUATION_METRICS_REQUIREMENTS.md): record
per-action inference milliseconds, mean/p50/p95/p99, first and steady timing,
batch size and scope, plus logical model/head parameters and resident PyTorch
parameters. Include checkpoint, precision/search settings and hardware/software.
Synchronize CUDA around policy/planner calls; exclude physics/bridge/storage.
INT8 does not reduce logical parameter count; batch latency is not per-robot
latency. Use the shared recorder or a validated architecture-specific adapter;
never silently omit metrics or substitute zero for unknown values. Preserve
historical frozen artifacts and mark missing old measurements unavailable.

Documentation lives in `Mini/doc/`, including `past_experiment.md` and training plans. Keep this `Mini/AGENTS.md` at the Mini root for instruction discovery; future result exporters must use the documentation paths above.

## Sequential latency measurements

For evaluation latency and resource profiling, run one deployed model package at a time under the shared GPU lease. Use a fresh worker process per package/profile, wait for it to exit before the next, and record worker PID/start/end and GPU-idle preflight. Do not measure latency while another model is training/evaluating or while comparison models remain resident. Multiple search-budget views inside one selector package must share the same learned tensors/engine; disclose batch size and measure selector setup separately from steady planning. Training-only teacher/student fits and untimed numerical conversion checks are separate from inference benchmarks.

## Conference-paper metric presentation

User clarification,20 October2026: for the requested conference-paper drafts,
call the original AutoMate task-detector metric **success rate(SR)** and define
success once in the evaluation protocol. Omit retained-insertion result tables
from those drafts. Preserve historical raw reports, detector definitions and
training-objective disclosures; do not change model/evaluation code for wording.
