# Required metrics for every Mini evaluation

Updated 20 October 2026, Asia/Shanghai. Current user choice: **128 SR episodes per frozen model/checkpoint**, with SR defined by the original AutoMate task-success detector. The authoritative guides are [SR evaluation](EVALUATION.md) and [latency, memory and parameters](LATENCY_MEMORY_PARAMETER_PROTOCOL_20261020.md). Preserve existing frozen runs and historical raw labels.

## 1. SR cases

- Use the same two fresh 64-clone nominal groups for every compared checkpoint; 100 decisions each; zero updates or test-based checkpoint selection.
- Record success counts/128, SR, context IDs, fitting seed, input/data track, paired initial-state/sensor audits and stationary socket. Score flags without early stopping or coded task-action overrides.
- A method with 3 fitting seeds receives 128 evaluations per checkpoint, not 128 split across all seeds. Report each seed and mean/variation.
- Keep current noisy socket position AND orientation and consistent estimated goal before relative preprocessing. Robot telemetry/servo/ancestry assumptions remain declared. Do not reuse exact historical orientation/goal at the policy boundary.

## 2. Primary paper latency: standalone, batch 1, no Isaac Sim

Load one deployed package in a fresh worker and feed prerecorded permitted observations. Acquire the shared GPU lease; verify no simulator, training or other comparison worker uses the device. Wait for the worker to exit before the next package. Shared budget views inside one package reuse weights/engine.

Time prepared GPU RGB/effective state to GPU-ready actions with CUDA synchronization before/after the full deployed call, including encoder, applicable initial selector and native planner/action generation. Exclude subsequent transfer, simulator, bridge and storage. A separately measured host/service-inclusive boundary must retain its own label.

Use representative episode sequences, declared per-episode reset/history and warmup, raw samples plus mean/p50/p95/p99. Report episode-first, steady, cold/load and selector costs separately. The completed four-way reference uses 16×100 calls/process, 3 timing processes/package and 50 warmups/budget. Current frozen follow-ups use 10 warmups/budget; do not pool unlike protocols or mutate running code to change them.

For chunked VLAs, record actual chunk-generation latency, chunk size, executed actions per prediction, queue-reuse calls and explicitly derived amortized cost. A queue pop is not a neural inference call. Declare hardware/precision/backend and cached feature assumptions.

## 3. Supporting timings

- Keep standalone batch 64 throughput/cohort latency separate. Do not divide by 64 and call the result single-robot response time.
- Record SR-rollout sidecars for integration diagnostics; simulator contention makes them secondary to standalone inference even when physics is outside the timer.
- Preserve original boundaries for old timings that include D2H or only summary percentiles. Unknown historical values remain unavailable.
- Module/dynamics-only microbenchmarks support bottleneck analysis; they do not replace full-policy latency.

## 4. Memory and parameter inventories

Run memory sampling in a **separate fresh resource worker**, not the primary latency process. Record context/load/warm/peak host RSS and total NVML device memory, sampling interval, actual repetitions, input buffering and warmed budgets. Also record PyTorch allocated/reserved/peaks and engine/file/tensor bytes as distinct fields.

Record logical core/head/selector/total parameters, trainable parameters per fitting stage, unique executed first/steady module weights, resident Torch counts/bytes, external engine contexts/representation, INT8 matrix weights and repeated planner work. Architecture-derived execution counts are not sparse activation measurements or FLOPs.

Current dense WAM: 7,399,018 core/steady weights; selector 35,778; combined episode-first/total 7,434,796. All Q heads execute. INT8 does not prune weights; low budget reduces repeated candidate work. New heads and precision-selector packages need their own inventories. External engine parameters are not zero merely because Torch cannot count them.

## 5. Artifacts and preservation

Write `evaluation_metrics.json` beside each supported evaluation report. The shared recorder is `qawm_assembly.mini_eval_metrics.run_worker` for workers or `measured_evaluation` for functions; a new architecture needs a validated adapter. Keep raw ms, summaries, batch/scope, completion/error state, model/engine hashes, hardware/software and parameter inventory. Preserve failed calls; never substitute zero for unknown latency/counts.

Standalone profiles also require replay/source hashes, warmup/repetition/seed settings, PID/start/end, exclusive-device preflight, raw call records, chosen configuration and separate resource samples. Keep loading/first-call and steady execution identifiable.

The standard observability hooks are installed. Historical protocols/source snapshots remain unchanged. Do not edit files guarded by an active job merely to retrofit documentation or metrics; use versioned observational amendments where required. No extra simulator episodes are needed just to benchmark inference or recover existing metadata.

[Ranked paper priorities and all measurement scopes](LATENCY_MEMORY_PARAMETER_PROTOCOL_20261020.md), [live inference/parameter ledger](EVALUATION_INFERENCE_PARAMETERS_20261019.md), [completed representative results](FOUR_WAY_REPLAY_RESULTS_20261020.md).
