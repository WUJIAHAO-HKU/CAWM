# Independent fixed-camera architecture evaluation

This is a ready-to-bind implementation, not an evaluation result. No SDK or GPU
job has been started. The templates deliberately lack a completed checkpoint,
qualification, selected validation receipt and final native bridge binding.
Inspection reports `needs_bindings` without importing Torch/CUDA or an SDK.

## Model and split

Each package must have its own formal M0/A1/A2/A3 checkpoint and fitting seed,
exactly1000 grounding +100H1+100H5+100H10 updates and the corresponding actual
counter values. The learned model/runtime/train-data SHA, fixed B2 sensor SHA
and actual ablation helper are bound. An incomplete warmup, core-only QAT or
another variant's weights are rejected. No fitted-pose observer is installed.

Validation uses only701–704. Prediction-test801–808 remain separate. Final
closed-loop test uses all128 preregistered seeds202611001–202611128 per model
checkpoint, not128 divided over fitting seeds. A selected package and sensor
receipt must be frozen before accessing final outcomes. No final-test tuning,
warmup/calibration data migration or checkpoint selection is allowed. All
architectural packages share FP32 standard MPPI H10/K128/I2, sigma.35,
temperature1 and gamma.99. This is the root formal MPPI with importance
correction, weighted mean and final mean re-evaluation; no best-sample fallback.

`run_independent_evaluation.py --plan PLAN --output NEWDIR` inspects only.
`--execute --mode closed_loop --gpu 0` is the explicit deployment command after
all bindings/qualification exist. It acquires the same exclusive GPU lock as
training and checks no other package/SDK is running. The bridge starts only
after the complete checkpoint has loaded and passed readiness.

## Native bridge ABI

The external frozen `native_bridge` file exports
`create_bridge(plan=..., output=...)->bridge` and owns SDK startup/cleanup. It
must expose `sensor_contract_sha256` and `full_native_condition_sha256`, and:

* `reset(seed)->PublicObservation`: the preregistered reset only.
* `step(action)->PublicObservation`: execute the exact planner action once;
  no stage, success, alignment, recovery or action override.
* `verify_public_sensor(observation)->{passed,...}`: verify RGB order/shape,
  actual K and fixed/wrist calibration against the same frozen sensor, using
  declared robot kinematics/telemetry only. Every observed frame is checked.
* `last_control_QA()->{passed,...}`: unchanged original full-rate physics QA.
* `endpoint_context()->{goal_center_m,source_center_m,cube_half_side_m}` and
  `endpoint_row()->dict`: private evaluator only. They never enter the policy.
* `close()`: owned SDK cleanup, including the known STOP pause-loop guard.

This repository-independent ABI lets the same policy/evaluator run against the
native scene without importing the SDK in inspection/tests. `native_bridge.py`
implements the actual ArmBallEnv/AppLauncher/proxy/adapter path and the original
400-tick geometry/contact QA. Its import is inert; SDK startup happens only in
`create_bridge` after the completed package check. It reads the frozen B2 source
and literal reset catalogue, never the static-rerender disabled-physics patch.
Deployment bindings must be materialized on the target host; there is no fake
environment fallback. This SDK path has not been executed for this entry.

## Complete denominators and endpoint

There are300 fixed decisions and a10-control stable tail, with the current
cube-lift-place-v2 endpoint requiring at least20um lift, stable placement,
release and withdrawal. Success is evaluated only after the complete horizon.
QA, geometry/planning, sensor, reset/bridge and interrupted attempts remain
failures in the128 denominator. No failure is rerolled. Before each reset a
start receipt is saved; an interrupted receipt is a failed attempt on resume.
Every actual action, planner record, failed call and available endpoint row is
kept. Unknown/unattempted work remains pending; partial ledgers have SR=null.
Completed reports include Wilson95%CI and per-package fitting seed.

## Timing and resources

Closed-loop synchronized observe+MPPI timing is secondary integration timing.
`--mode latency_replay` is the primary separate batch1 worker with no SDK, one
loaded package and the same exclusive GPU lease. The replay must be frozen
permitted observations from validation, with the identical sensor SHA. Raw
call times include observe and complete planning, first/steady distributions,
mean/p50/p95/p99 and observed100ms deadline misses. Input transfer, simulator,
bridge, storage and action D2H are excluded from the GPU-ready policy boundary.
Warmups/repetitions are explicit; a failed call remains recorded as failed.

`--mode resource_replay` is a separate fresh process, not the primary timing
worker. It samples host RSS, own-process/device NVML memory at an explicit
interval and records PyTorch allocated/reserved peaks plus logical/resident
parameter counts/bytes. Sampled peaks are not asserted to be exact continuous
maxima. INT8 and allocator comparisons require their own later frozen packages;
this entry deliberately does not pretend FP32 is a quantized deployment.

The local six semantic CPU contracts cover split/budget guards, full failure
denominators, private/public separation, fixed horizon, QA-stop failure and no
reroll on resume and the real frozen reset-catalogue ABI. They are not
physical/model performance results.

## Persistent execution queue

`dispatch_evaluations.py` runs on the A100 host using CPU only. It watches the
actual v5/B2 training status and each independently completed fixed-budget
M0/A1/A2/A3 seed. Only after exact checkpoint/count/source receipt checks does
it mirror the public sources and weights to the4090 host. It queues behind the
native GPU lease, and runs one package/stage at a time: actual four-ID frozen
qualification, one fixed tensor/capture H1 gate, closed-loop validation,
independent prediction801–808, then final128. It never ranks/selects seeds by
validation SR. One native episode is performed per bounded SDK job; the
registered catalogue is resumed without changing300 controls or128 attempts.

Qualification follows the separately frozen root rules88baab: every active
module needs actual finite nonzero gradient and parameter-change evidence;
reward needs a recorded supervised joint term. Learned observation is measured
against current-RGB weak references from all four validation IDs, preserving
missing reference/model-failure denominators. Native condition needs actual
sensor/FK/positive-depth/initial-geometry receipts and the original400-tick QA
enabled. Unknown evidence stays unknown. Global qualification flags are never
changed. The identical failed qualification/input hash is not blindly rerun.

The CPU dispatcher has a finite deadline and explicit dependency/transport
states. Its environment-only SSH credential is not written to config/source
or logs. It imports no Torch, creates no GPU context and starts no SDK until a
completed package and all prerequisite receipts actually exist. Its current
waiting status is an arrangement for future work, not completed evaluation.


## Explicit context-architecture v6 binding

Source3b597/campaign-v6 and architecture
qawm-contact-full-neural-visual-graph-context-v3 are required.
Parent-bound rules48dfe retain all88baab thresholds. Each of the four new
vision.context parameter tensors additionally needs an exact fresh-seed
parameter delta plus finite nonzero stored Adam second moment. Aggregate
vision logs alone do not prove the context branch was trained.
