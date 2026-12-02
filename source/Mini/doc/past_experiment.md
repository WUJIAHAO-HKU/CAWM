# Mini-scene experiment history

Updated: 18 October 2026; includes E35 and the completed 17 October controller, refinement, replication and RGBD campaigns. All dates and times use Asia/Shanghai.

**[Certain] Scope:** Mini scene only: physical checks, training, collection, learned-policy and hybrid-controller evaluation, throughput benchmarks, interrupted attempts and analysis through the completed 17 October RGBD fresh paired confirmation. The added E23–E35 studies have saved completed reports and Mini-scene configurations (`scene_variant: Mini`, `mini_training_contract: true`). Full-size task results are excluded; initialization checkpoint paths are retained where needed for Mini provenance. Results below link to saved reports. Training/collection outcomes, development scores and fresh confirmation are kept separate.

## Current Mini results

**[Certain] Model-only objective, clarified 18 October:** coded task controllers are diagnostic tools; the improvement target is the learned VLA/WAM. The model-focused reference is reset-likelihood +3000 with native WAM MPC: 95/128 common-panel old flags and 191/256 (74.61%) fresh E35 old flags, retained observed/final 3/3. It has no geometry-feedback action override. The likelihood sibling scored 192/256 on a different fresh panel, which does not establish a winner between siblings. M1/M2/M3 below remain hybrid diagnostic packages. [New model lineage and checkpoint documentation](WAM_OLD_FLAG_LINEAGE_20261018.md).

**[Certain] Latest fresh paired confirmation:** the 17 October RGBD campaign finished at 23:42, with six completed fits (18,000 total updates), 1,280 physical evaluation episodes across development, replication and confirmation, and passing frozen-source/parameter checks. The campaign watchdog exited successfully; no model was automatically substituted into the working package. [Completion verification](../../runs/mini-d1-rgbd-geometry-20261017/completion-verification.json).

| Frozen package, fresh 256 contexts each | Old-detector success | Retained observed | Retained final |
|---|---:|---:|---:|
| Original RGB geometry + C0 feedback | 201/256 (78.52%) | 7/256 (2.73%) | 5/256 (1.95%) |
| **M3 RGBD geometry + same C0 feedback** | **229/256 (89.45%)** | **36/256 (14.06%)** | **15/256 (5.86%)** |

**[Certain]** M3 met the predefined primary retained-final confirmation rule: +10/256 (+3.91 percentage points), exact paired p=0.0308838, with old flags improving by +28/256. The old-flag paired p=0.0001751 is a secondary result. Development and replication results are recorded in section 37; they are not pooled with fresh confirmation. [Fresh report](../../runs/mini-d1-rgbd-geometry-20261017/confirmation/report.json), [decision](../../runs/mini-d1-rgbd-geometry-20261017/confirmation-decision.json).

**[Certain] Controller classification:** these are **learned geometry estimation plus hand-coded feedback**, not end-to-end VLA action generation or WAM world-model/MPC action selection. All three RGBD variants predict displacement from RGB, depth and supplied 42D state; the unchanged C0 code turns predicted displacement into bounded translation commands. Privileged held/socket poses supervise training and are logged for evaluation diagnostics after actions are computed; those privileged fields do not enter the evaluated controller. The supplied state itself includes socket/goal information from the simulator, and the arm uses an ideal reference servo. The high old-flag rate must not be described as camera-only, unassisted end-to-end VLA/WAM assembly success. [Action generation](../../src/qawm_assembly/mini_rgbd_precision.py), [C0 rule](../../src/qawm_assembly/mini_architecture.py), [state contract](../../src/qawm_assembly/observations.py).

**[Certain] Earlier E35 reference:** RGB geometry+C0 scored 193/256 old flags, retained observed/final 9/5; repaired full MPC scored 191/256, retained 3/3. Their old-flag difference was inconclusive (paired p=0.916129). These were different fresh contexts from the latest confirmation and are historical, not direct M3 comparisons. [E35 report](../../runs/mini-d1-geometry-confirmation-20261016-N256/report.json).

## Metrics and scene versions

**[Certain] Old-detector success** means an old flag was observed during the episode. **Retained observed** means the stricter retained-insertion criterion was met at some observation; **retained final** means it was met at the last observation. These are separate outcomes. The current collection objective is old-detector success, while both retained labels are also recorded.

**[Certain] Current trained scene:** robot and table scale `0.0125` (1/80), peg length 250 micrometres, approximately 23-micrometre peg width, and approximately 240-micrometre socket width. Physics/control rates are 120/10 Hz, with 100 decisions per full episode. The arm uses an ideal reference servo; the fingers are dynamic and the peg is a separate rigid body. Initial training used 96×96 FP32 depth in metres and 42D OAVT state; later studies separately use RGB/state and RGB/depth/state. Joint capture stores RGB as uint8 and depth as FP32 metres. Vector clones have 25 mm X spacing. [Scene configuration](../config.yaml), [initial training configuration](../../runs/mini-d1-online-20261013-5h/config.yaml), [modality contract](../../src/qawm_assembly/mini_modal_model.py).

**[Certain] Scene history matters:** the earlier Mini arm used 1/10 scale; the arm was then reduced to 1/80 while the table initially remained at 1/10. The table was subsequently reduced to 1/80 before the five-hour training run. Earlier scene checks are recorded as historical evidence and do not qualify a later scene automatically.

## 1. Scene validation and scripted insertion

**[Certain] Completed physical reference checks:** these used scripted controllers, not a trained D1 policy.

| Scene/check | Recorded result | Evidence |
|---|---|---|
| Archived 1/10-arm Mini | Ten reset/hold checks passed; worst hold drift 0.0718 µm. Scripted old flag and retained seating were both true; retention 0.875 s. | [Archived summary](../outputs/arm-scale-0.1-baseline/summary.json) |
| 1/80-arm, earlier-table Mini | Ten reset/hold checks passed; worst hold drift 0.0428 µm. Scripted old flag and retained seating were both true; retention 0.9 s. | [Historical summary](../outputs/summary.json), [scripted insertion](../outputs/insertion.json) |
| Zero-offset scripted control | Old flag false while retained seating was true. The recorded maximum motion grasp drift was 4.59 µm. This demonstrates that the two detector outcomes need not agree. | [Zero-offset report](../outputs/zero-offset-insertion.json) |
| Two-clone pre-table vector probe | Three full interface/motion trials plus scripted insertion passed the declared readiness gate. Both clones reported old flags and retained observed/final seating; the stricter whole-motion drift screen did not pass. | [Preserved probe](../../runs/mini-d1-preflight-20261013/sweep-v3/N2-probe/training/physics-probe.json) |
| Table resized from 1/10 to 1/80 | Linear dimensions reduced by 8×; spawn X changed from 55 mm to 6.875 mm. Revalidation passed with scripted old flag and retained seating. | [Table amendment](../../runs/mini-table-rescale-20261013/table-rescale.json), [current validation](../outputs/validation.json) |

**[Certain] Historical RGB reference videos:** [scripted insertion](../outputs/insertion-rgb.mp4), [zero-offset insertion](../outputs/zero-offset-insertion-rgb.mp4), and [archived 1/10-arm insertion](../outputs/arm-scale-0.1-baseline/insertion-rgb.mp4). These are scripted physical demonstrations, not learned-model success videos. The historical summary's stored validation hash predates the resized-table validation; use the table-amendment evidence for that newer scene.

## 2. Pretraining qualification and 1/2/4/8-environment benchmarks

**[Certain] Completed on the resized-table scene, 13 October 2026.** Each count ran a physical/interface qualification and two complete benchmark batches. The second benchmark batch performed one optimizer update per new transition, with assistance disabled. [Saved benchmark results](../../runs/mini-d1-preflight-20261013/sweep-v4-table80/benchmarks.json).

| Environments | Measured decisions/s | Actual updates | Scripted old flags | Scripted retained seating | Strict 0.5 µm motion screen |
|---:|---:|---:|---:|---:|---|
| 1 | 1.294 | 100 | 1/1 | 0/1 | Not passed |
| 2 | 2.238 | 200 | 2/2 | 2/2 | Not passed |
| 4 | 3.554 | 400 | 4/4 | 1/4 | Not passed |
| 8 | 5.359 | 800 | 8/8 | 4/8 | Not passed |

**[Certain] All four passed the declared readiness gate:** finite observations, fresh cameras, stable initial holds, opposing contacts, return carry error below 2 µm and scripted old-flag insertion. The stricter 0.5 µm motion screen remained separate. Eight environments were selected at 12:26:16 as the fastest qualified count in this sweep. These small, independently drawn scripted batches are not a matched comparison of learned-policy success. [Selection](../../runs/mini-d1-preflight-20261013/sweep-v4-table80/selection.json).

## 3. Five-hour D1 online training

**[Certain] Completed 13 October 2026 at 19:45:01.** One shared D1 TD-MPC2 model served eight environments. Initialization transferred weights and Q scale from the plain full-size D1 +20k checkpoint, with fresh Mini optimizers and empty replay. The architecture remained depth + 42D OAVT, 512D latent and five Q heads; Mini normalization/controller contracts were explicit. [Training report](../../runs/mini-d1-online-20261013-5h/training/report.json), [completion audit](../../runs/mini-d1-online-20261013-5h/completion-audit.json).

| Training setting/result | Recorded value |
|---|---|
| Initial checkpoint | `runs/recovery-oavt-00004-v1/adaptation/D1/step-0020000-plain.pt` |
| Environment count | 8 |
| Planner | Horizon 3; 512 candidates; six iterations; 64 elites; 24 priors |
| Optimization | Batch 256; training horizon 9; learning rate 3e-4; encoder multiplier 0.3 |
| Replay | 30,000 transitions; FP32 depth GPU cache |
| Update schedule | 1,000 seed decisions, then one update per new transition |
| Planned active window | 18,000 seconds |
| Collected decisions | **82,152** |
| Optimizer updates | **81,152** |
| Training episodes | **824** |
| Mixed collection outcomes | 443 old flags; 49 retained observed; 46 retained final |
| Reported elapsed time | 18,264.17 seconds, including final evaluation |

**[Certain] Interruption and recovery:** training began at 12:31:09. A supervisor NFS enumeration error stopped the job at 16:18:01; no simulator error was recorded for that interruption. Full-state recovery restored the model, both optimizers, replay, RNG, planner and counters at a completed batch boundary, preserving the remaining 73.6 minutes of the original active window. The run then completed. [Recovery details](../../docs/research/mini-d1-five-hour-online.md).

**[Certain] The mixed training outcomes include collection assistance and are not learned-policy success rates.** The final eight training episodes have 69 decisions each and an explicit time-budget cutoff. The final checkpoint contains 29,952 replay transitions; the selected earlier checkpoints contain 30,000. The audit found finite model/optimizer/scale tensors and matching actual optimizer counters.

## 4. Learned-only development evaluation curve

**[Certain] Eleven reports, including baseline, used the same 24 nominal development context IDs.** Each episode executed 100 decisions with no collection assistance, no optimizer updates and validation labels. These are reused development contexts, not eleven independent confirmation samples. [Evaluation directory](../../runs/mini-d1-online-20261013-5h/training/evaluation), [evaluation audit](../../runs/mini-d1-online-20261013-5h/completion-audit.json).

| Evaluation | Old flags | Old-flag rate | Retained observed | Retained final |
|---|---:|---:|---:|---:|
| Baseline | 0/24 | 0.0% | 0/24 | 0/24 |
| `elapsed-001880` | 7/24 | 29.2% | 0/24 | 0/24 |
| `elapsed-003670` | 8/24 | 33.3% | 0/24 | 0/24 |
| `elapsed-005506` | 9/24 | 37.5% | 0/24 | 0/24 |
| `elapsed-007304` | 12/24 | 50.0% | 0/24 | 0/24 |
| `elapsed-009084` | 9/24 | 37.5% | 0/24 | 0/24 |
| `elapsed-010927` | 10/24 | 41.7% | **1/24** | **1/24** |
| **`elapsed-012691`** | **15/24** | **62.5%** | 0/24 | 0/24 |
| `elapsed-014458` | 10/24 | 41.7% | 0/24 | 0/24 |
| `elapsed-016323` | 7/24 | 29.2% | 0/24 | 0/24 |
| Final | 6/24 | 25.0% | 0/24 | 0/24 |

**[Certain] Selected checkpoint identities:**

| Role | Checkpoint | Decisions / updates |
|---|---|---:|
| Highest old-flag development result within this five-hour run; original depth collector | [eval-elapsed-012691.pt](../../runs/mini-d1-online-20261013-5h/training/checkpoints/eval-elapsed-012691.pt) | 59,200 / 58,200 |
| Highest retained development result in this run | [eval-elapsed-010927.pt](../../runs/mini-d1-online-20261013-5h/training/checkpoints/eval-elapsed-010927.pt) | 51,200 / 50,200 |
| Final model | [final.pt](../../runs/mini-d1-online-20261013-5h/training/final.pt) | 82,152 / 81,152 |

**[Certain] Collector SHA256:** `8eb86978be8a840e4f6a43a7d2d455eda2db7476d025f4724706398e34f951f6`. Final SHA256: `6e7420eecae031e3719a4067583b9dbd4e4de4d484676482879eb519d308be66`.

**[Certain] Recorded physical diagnostic:** the median maximum peg translation relative to the hand was 47.43 µm for the old-flag peak evaluation and 55.66 µm for final; all 24 episodes in each exceeded the separate 2 µm preflight carry screen. This records relative motion and does not isolate contact loss or its cause. **[Likely]** The development decline supports selecting the peak and testing bounded continuations rather than assuming longer fitting will improve performance.

## 5. Fresh paired peak-versus-final evaluation

**[Certain] Stopped at the user's request on 13 October 2026, with 88 completed paired contexts per model.** The original target was 96 each; it was not completed. [Preserved paired summary](../../runs/mini-d1-confirmation-speed-20261013-v2/confirmation-stopped-summary.json).

| Model | Old flags | Old-flag rate | Retained observed | Retained final |
|---|---:|---:|---:|---:|
| **Peak `eval-elapsed-012691.pt`** | **43/88** | **48.9%** | 0/88 | 0/88 |
| Final | 25/88 | 28.4% | 1/88 | 0/88 |

**[Certain] Pairing/protocol:** eight environments, fresh nominal reset batches, alternating model order, equal 100-decision budgets and frozen weights. All eleven completed paired batches passed observed-reset matching: position tolerance 0.1 µm, angle/joint tolerance 1e-4 rad. This check does not certify hidden contact/solver-state equality.

**[Certain] Preserved failed attempts:** an initial shared-simulator attempt failed strict reset reproduction; its eight unpaired peak episodes were excluded. The replacement used a fresh simulator per model/batch. A later synthetic-data camera capture error interrupted batch 5; the failed attempt was archived, the prior 40 complete pairs were retained, and the interrupted batch was rerun. The user subsequently stopped further evaluation to prioritize speed. [Protocol and interruption history](../../docs/research/mini-d1-confirmation-speed.md).

**[Likely] Collector selection:** the peak has stronger observed old-flag performance than final under the current objective. Neither checkpoint establishes reliable retained insertion, and the selected 62.5% development result should not replace its 48.9% fresh-context result.

## 6. Collection-only and online speed sweep: 8/12/15/25/48/64

**[Certain] All requested workload tests completed.** The 8/12/15 sweep finished 13 October at 22:36:58; 25 finished at 23:03:38; 48 followed by 64 finished 14 October at 00:25:42. [Combined all-count comparison](../../runs/mini-d1-speed-48-64-20261013/comparison.json).

**[Certain] Common protocol:** same selected peak source; one simulator per count; a 70-decision initial hold/up/down/camera gate; one complete 100-decision warm-up batch and one measured batch per workload. Frozen collection uses zero updates. Online independently restores peak weights, both optimizers and 30,000-transition replay and performs one actual update per new transition from warm-up onward. Timing includes reset, planning, simulation, episode writes, and online replay synchronization/checkpoint saves. Setup, qualification and warm-up are excluded from reported steady rates. No policy evaluation ran in this sweep.

| Environments | Collection decisions/s | Online decisions/s = updates/s | Sampled collection GPU GiB | Sampled online GPU GiB | Actual online updates including warm-up |
|---:|---:|---:|---:|---:|---:|
| 8 | 10.53 | 5.71 | 8.80 | 12.59 | 1,600 |
| 12 | 15.32 | 7.03 | 8.97 | 12.76 | 2,400 |
| 15 | 17.62 | 7.40 | 8.92 | 12.71 | 3,000 |
| 25 | 25.22 | 9.27 | 9.30 | 12.76 | 5,000 |
| 48 | 36.79 | 9.83 | 10.03 | 13.51 | 9,600 |
| **64** | **45.86** | **11.54** | **10.58** | **14.06** | **12,800** |

**[Certain] Verified:** all six brief gates passed, collection weights stayed frozen, all simulators closed cleanly and online model/optimizer/scale tensors were finite. Both saved Adam counters reached source 58,200 plus each benchmark's actual update count. [8/12/15 verification](../../runs/mini-d1-speed-20261013/verification.json), [25 verification](../../runs/mini-d1-speed-25-20261013/verification.json), [48/64 verification](../../runs/mini-d1-speed-48-64-20261013/verification.json).

**[Certain] Fastest tested: 64 for both workloads.** Compared with 48 it was 24.6% faster for collection and 17.4% faster online; compared with 25 it was 81.8% and 24.5% faster respectively. Learning consumed 75.2% of measured online time at 64. **[Likely]** Use 64 for the next efficiency pilot. One measured batch per count identifies the fastest tested count, not an established maximum or a model-quality improvement. GPU memory samples can miss brief allocation peaks. The brief gate is not full insertion qualification.

**[Certain] Benchmark-trained checkpoint copies are saved under each count's `training/online/latest.pt`; they have not undergone a separate learned-policy confirmation and are not automatically promoted as the collector.** [Complete benchmark details](../../docs/research/mini-d1-speed-results.md).

## 7. Frozen-model data already collected

**[Certain] Every collection-only speed run saved full training episodes from the same frozen peak, without assistance or optimizer updates.** Both old and retained outcomes were recorded. Warm-up episodes remain valid saved data even though their time is excluded from steady throughput. These are collection outcomes, not held-out evaluations.

| Environments | Episodes | Decisions | Old flags | Retained observed | Retained final |
|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 1,600 | 8/16 | 0/16 | 0/16 |
| 12 | 24 | 2,400 | 13/24 | 0/24 | 0/24 |
| 15 | 30 | 3,000 | 18/30 | 1/30 | 1/30 |
| 25 | 50 | 5,000 | 21/50 | 0/50 | 0/50 |
| 48 | 96 | 9,600 | 50/96 | 0/96 | 0/96 |
| **64** | **128** | **12,800** | **61/128 (47.7%)** | **0/128** | **0/128** |

**[Certain] Dataset selected for the first offline pilot:** [64-environment collection episodes](../../runs/mini-d1-speed-48-64-20261013/N64/training/collection/episodes), [collection report](../../runs/mini-d1-speed-48-64-20261013/N64/training/collection/report.json). There are 128 HDF5 files, `episode-000000.h5` through `episode-000127.h5`, each with 100 actions and 101 observations, FP32 depth, `split=train`, non-synthetic labels and the peak checkpoint hash. This includes 61 old-flag successes and 67 failures. Reset batches are nominal, with seeds 95,000,000 and 95,000,001.

```text
/opt/data/private/qawm_assembly/runs/mini-d1-speed-48-64-20261013/N64/training/collection/episodes/
```

**[Certain] Online speed workloads also saved training episodes, but their actor changed while learning.** At 64, that separate online workload saved 128 episodes with 62 old flags and one retained observed/final outcome. It is not the frozen collection dataset above. [Online workload report](../../runs/mini-d1-speed-48-64-20261013/N64/training/online/report.json). Different counts draw different context batches; their collection success ratios are not a paired comparison or evidence that environment count causes higher policy success.

## 8. Returned A100 depth offline pilot

**[Certain] Completed 14 October, 02:00.** The returned offline fit added 1,000 optimizer updates to the original Mini peak's 58,200, reaching 59,200 lifetime updates, without new simulator decisions. The report records 428 source episodes and 30,000 replay transitions; source-episode count does not mean all source transitions fit in that replay. Optimizer state was preserved. The +500 checkpoint has lifetime counters 58,700. These models were subsequently physically evaluated in section 10. [Training report](../../runs/mini-d1-offline-20261014-N64/training/report.json), [checkpoint directory](../../runs/mini-d1-offline-20261014-N64/training/checkpoints).

## 9. Two-hour frozen depth collection at 64 environments

**[Certain] Completed 14 October, 04:01.** The original depth Mini peak collected **2,752 full episodes / 275,200 decisions**, with zero updates and unchanged model/Q scale. Collection recorded **1,226 old flags, 11 retained observed and four retained final**. These are training-data labels, not evaluation SR. The initial 128 episodes / 12,800 decisions passed persisted integrity and trajectory review before continuation.

**[Certain] Protocol:** nominal reset namespace 98,000,000 onward, 100 decisions and 101 observations per episode, FP32 depth/state, complete grasp/contact/alignment traces, and successes and failures retained. Elapsed collection time was 7,142.68 seconds; collection stopped before another complete batch would exceed the budget. [Report](../../runs/mini-d1-collect-64-20261014-2h/report.json), [dataset](../../runs/mini-d1-collect-64-20261014-2h/collection/training/episodes), [protocol and review](../../docs/research/mini-d1-frozen-collection-2h.md).

## 10. Returned-checkpoint evaluation, 2.5-hour online training and fresh confirmation

**[Certain] Queue completed 14 October, 06:52.** The original depth peak and A100 +500/+1,000 received cold, observed-matched development evaluations at reset seed 99,000,000. The subsequent 64-environment online fit started from the original depth peak, as requested, rather than the offline winner.

| Development model | Old flags | Retained observed / final | Evaluation condition |
|---|---:|---:|---|
| Original depth peak | 23/64 | 0 / 0 | Cold |
| A100 +500 | 25/64 | 1 / 1 | Cold, observed matched |
| A100 +1,000 | 23/64 | 1 / 1 | Cold, observed matched |
| Online final/best | 28/64 | 0 / 0 | Shared training simulator |

**[Certain] Online training:** 83,392 new decisions and optimizer updates, with both Adam counters reaching 141,592. Replay began with 30,000 protected peak transitions plus 70,000 sampled collection transitions. Four intermediate save/evaluation archives were produced. The final 64 training episodes were explicitly cut off at three decisions each. Strict post-hoc observed-start matching failed for the warm development evaluations; their apparent gain is not a matched causal result. An actor-version sidecar corrected metadata while preserving original files. [Queue audit and corrections](../../docs/research/mini-d1-postcollection-queue.md).

**[Certain] Fresh cold confirmation, 14 October, 09:38; +1,000 follow-up finished 09:57:** reset seed 101,000,000, 64 complete nominal contexts per model, matching observed starts and planner streams, no learning.

| Model | Fresh old flags | Retained observed / final |
|---|---:|---:|
| Original depth peak | 31/64 (48.44%) | 1 / 1 |
| Online best/final | 18/64 (28.13%) | 0 / 0 |
| A100 +500 | 35/64 (54.69%) | 0 / 0 |
| A100 +1,000 | 32/64 (50.00%) | 1 / 0 |

**[Certain]** A100 +500 versus original paired p = 0.5572; online versus original raw p = 0.0470, above the two-planned-contrast threshold 0.025. The extra +1,000 contrasts were exploratory. **[Likely]** +500 was the practical next depth candidate, not an established improvement. [Fresh protocol and results](../../docs/research/mini-d1-fresh-confirmation.md), [combined four-model report](../../runs/mini-d1-fresh-confirmation-1000-20261014/report.json).

## 11. Additional depth offline branch on the two-hour dataset: trained, unevaluated

**[Certain]** A separate archived branch resumed the A100 +1,000 model and used **3,180 retained episodes / 318,000 transitions**: 2,752 from the two-hour collection, 300 initial Mini episodes and 128 frozen speed-collection episodes. The replay audit records FP32 depth and retention of all 2,752 new episodes.

**[Certain] Persisted completion evidence:** the later training report, progress file and final checkpoint record **10,000 additional updates**, ending 14 October at 10:18 with both actual Adam counters at **69,200**. Checkpoints exist every 500 updates through +10,000. The earlier top-level job-status summary still describes a 5,000-update target/completion; it does not reflect the later persisted 10,000-update state.

**[Certain] No physical generalization evaluation is recorded for this branch.** Its training completion does not supply an SR and it is excluded from the best-evaluated-model ranking. [Later training report](../../runs/mini-d1-offline-20261014-collect64-2h/training/report.json), [final checkpoint](../../runs/mini-d1-offline-20261014-collect64-2h/training/final.pt), [replay audit](../../runs/mini-d1-offline-20261014-collect64-2h/replay-audit.json), [earlier job summary](../../runs/mini-d1-offline-20261014-collect64-2h/job-status.json).

## 12. Requested 1.5-hour depth online retry: interrupted and then cancelled

**[Certain] Started 14 October, 10:15, from A100 +500.** The retry preserved optimizer state and reduced updates per new transition from 1 to 0.25. Its warm baseline had 34/64 old flags, one retained observed and zero retained final.

**[Certain]** A render-frame-discard error stopped the first segment at 10:42. Its last completed checkpoint contained 19,200 new decisions, 4,800 updates and 192 full training episodes; lifetime counters were 63,500. Those changing-policy episodes recorded 96 old flags and zero retained labels. A new-simulator recovery restored the completed checkpoint and replay with the remaining time.

**[Certain] User stop at 11:13:** the continuation was stopped to switch to RGB/depth collection. Interrupted weights were preserved and queued final evaluations were cancelled. Neither segment is a completed 90-minute experiment, and no fresh final-policy SR is available. [Interruption/recovery history](../../docs/research/mini-d1-online-retry-20261014.md), [user-stop verification](../../runs/mini-d1-online-retry-20261014-1h30m-resume1/user-stop-verification.json).

## 13. Three-hour joint RGB/depth collection using frozen A100 +500

**[Certain] Completed 14 October, 14:27.** The collector used depth + state for decisions and additionally captured synchronized wrist RGB. Across 64 environments it saved **3,840 full episodes / 384,000 decisions**, zero updates, **1,808 old flags (47.08%), 27 retained observed and five retained final**. The 128-episode pilot was inspected before continuation; all capture/trace/hash checks passed. The full final batch produced 10,920 seconds of collection time.

**[Certain]** RGB is uint8 CHW 3×96×96; depth remains FP32 metres 1×96×96. Each episode includes 100 actions, 101 observations, camera calibration/frame/timestamp metadata and both success labels. Nominal training resets start at 108,000,000; all successes and failures remain available. Dataset outcomes are not a held-out collector SR.

~~~text
/opt/data/private/qawm_assembly/runs/mini-d1-rgbd-collect-20261014-3h/collection/training/episodes/
~~~

[Certain] [Dataset report](../../runs/mini-d1-rgbd-collect-20261014-3h/report.json), [manifest](../../runs/mini-d1-rgbd-collect-20261014-3h/collection/training/manifest.json), [capture/pilot details](../../docs/research/mini-d1-rgbd-collection-3h.md).

## 14. Local offline comparison: depth/state, RGB/state, RGB/depth/state

**[Certain] Completed 14 October, 19:28.** All three branches trained locally for 5,000 actual updates on the joint collection. Reset-group splitting produced **3,456 training episodes and 384 prediction-holdout episodes**. Shared sequence schedules, fresh optimizers, LR 0.0003, batch 256 and training horizon 9 controlled the comparison. Visual stems were initialized for each modality; nonvisual components transferred from the same A100 +500 source.

| Input, selected 5k checkpoint | Development old flags, seed 110,000,000 | Fresh old flags, seed 111,000,000 | Fresh retained observed / final |
|---|---:|---:|---:|
| Depth + state | 41/64 (64.06%) | 44/64 (68.75%) | 1 / 0 |
| RGB + state | 41/64 (64.06%) | 44/64 (68.75%) | 0 / 0 |
| RGB + depth + state | 48/64 (75.00%) | 41/64 (64.06%) | 0 / 0 |

**[Certain]** All final-test observed starts matched, with frozen weights and 100 decisions each. Paired p was 1.0 for RGB versus depth and 0.6900 for RGBD versus depth. This one-seed study does not establish modality superiority. An Isaac cache-lock/network coordinator failure was recovered through local evaluation cache/lock paths without repeating training; failed startup attempts are archived. [Study and recovery](../../docs/research/mini-d1-modality-local-study.md), [fresh results](../../runs/mini-d1-modality-offline-20261014/final-test-summary.json), [checkpoints](../../runs/mini-d1-modality-offline-20261014/training).

## 15. Depth offline continuation: 5k to 7.5k and 10k

**[Certain] Completed 15 October, approximately 00:59.** The selected depth 5k resumed its optimizer and sampler states for 5,000 additional updates on the same training split; milestones were 7.5k and 10k total updates.

| Depth checkpoint | Development old flags, seed 112,000,000 | Fresh confirmation, seed 113,000,000 |
|---|---:|---:|
| 5k reference | 34/64 (53.13%) | 37/64 (57.81%) |
| 7.5k, selected | 39/64 (60.94%) | 31/64 (48.44%) |
| 10k | 36/64 (56.25%) | Not evaluated |

**[Certain]** All accepted evaluations recorded zero retained observed/final successes. The selected 7.5k did not confirm an improvement; paired p = 0.34493. Better prediction losses did not establish better control. A failed HDF5 publication during the first 10k evaluation was archived and rerun on native storage; no unfinished outcome count was accepted. [Study and recovery](../../docs/research/mini-d1-depth-offline-continuation-10k.md), [final report](../../runs/mini-d1-depth-offline-continue-20261014-5k-to-10k/report.json).

## 16. RGB and RGBD online fits: three hours each, then cold confirmation

**[Certain] Both three-hour stages completed 15 October, 08:31.** Each independently resumed its own offline 5k model at 64 environments, LR 0.0003 and 0.25 updates per new decision. RGB collected 211,200 decisions and made 52,800 updates; RGBD collected 217,600 and made 54,400. Both best snapshots including baseline remained identical to the original offline checkpoint.

| Input | Warm baseline old flags | Best trained old flags | Warm final old flags | Final retained observed / final |
|---|---:|---:|---:|---:|
| RGB + state | 35/64 | 30/64 | 18/64 | 0 / 0 |
| RGB + depth + state | 38/64 | 30/64 | 23/64 | 0 / 0 |

**[Certain] Qualification/recovery:** the first RGB baseline stopped on a uniform-image validator before any learning. A separate capture diagnostic did not reproduce the original event. The amended online path records genuine uniform motion frames rather than rejecting them; synchronization, finite-data and starting-image checks remain. No frames were fabricated. Both full requested training periods subsequently completed.

**[Certain] Warm comparisons did not pass strict observed-start matching.** Separate cold confirmation completed 10:29 at fresh seed 117,000,000:

| Input | Original 5k old flags | Online final old flags | Original/final retained observed / final |
|---|---:|---:|---:|
| RGB + state | 43/64 (67.19%) | 17/64 (26.56%) | 0 / 0 → 0 / 0 |
| RGB + depth + state | 39/64 (60.94%) | 17/64 (26.56%) | 1 / 1 → 0 / 0 |

**[Certain]** Both declines passed the two-contrast paired threshold 0.025. An unchanged RGB repeat scored 40/64, documenting variation while remaining above the trained final. Initial state/depth matched bitwise; RGB varied, and hidden solver/contact state was not certified. Sampled replay/index/action/optimizer audits found no obvious fault. **[Likely]** Update instability is a leading explanation, but no single component or simulator mechanism has been established as the cause. [Online fits](../../docs/research/mini-d1-rgb-rgbd-online-3h-each.md), [cold comparison and audits](../../docs/research/mini-d1-online-cold-confirmation.md).

## 17. E20: intermediate checkpoints and full versus frozen-backbone updates

**[Certain] Completed 15 October, 15:25.** Screening reused cold development seed 117,000,000. RGB +9,600 and +19,200 online-update snapshots scored 26/64 and 28/64 old flags; RGBD +9,600 scored 28/64, all below their original cold references.

**[Certain] Matched short offline study:** original RGB 5k and its Adam states, LR 0.0001, batch 256, horizon 9, identical sampled windows from all **5,312 eligible episodes**: 3,456 original training plus 1,856 prior RGB online episodes. No new training transitions were collected.

| New updates | Full-network old flags | Frozen encoder/dynamics/reward, Q+policy updated |
|---|---:|---:|
| 0, shared original | 43/64 | 43/64 |
| 250 | 42/64 | 49/64 |
| 500 | 44/64 | 40/64 |
| 1,000 | 38/64 | 35/64 |

**[Certain] Fresh confirmation, seed 119,000,000:** original **44/64**, selected frozen-backbone +250 **43/64**, paired p = 1.0. Both had zero retained observed/final successes, as did the new adaptation candidates. The development peak did not confirm an advantage; backbone freezing alone did not prevent later decline. Eleven new evaluation jobs completed 704 episodes. [Study](../../docs/research/mini-d1-update-stability.md), [complete report](../../runs/mini-d1-update-stability-20261015-N64/report.json).

## 18. E21: critic-only versus policy-prior-only continuation

**[Certain] Completed 15 October, 16:20.** Same original RGB 5k, fixed backbone, replay and sampling schedule as E20; LR 0.0001, batch 256, horizon 9. Only the indicated head was updated. No new training data were collected.

| Arm | New updates | Development old flags | Retained observed / final |
|---|---:|---:|---:|
| Original RGB | 0 | 43/64 | 0 / 0 |
| Critic only | 250 | 44/64 | 0 / 0 |
| Critic only | 500 | 43/64 | 2 / 0 |
| Policy prior only | 250 | 42/64 | 0 / 0 |
| Policy prior only | 500 | 40/64 | 0 / 0 |

**[Certain] Fresh confirmation, seed 121,000,000:** original **48/64 (75.00%)**, selected critic +250 **46/64 (71.88%)**, paired p = 0.774414; retained observed/final zero for both. Critic +500's two development retention events were later lost. Six cold evaluation jobs completed 384 episodes. This did not establish either head as the unique cause of degradation. [Study](../../docs/research/mini-d1-head-isolation.md), [complete report](../../runs/mini-d1-head-isolation-20261015-N64/report.json).

## 19. E22: original-policy anchoring versus unconstrained continuation

**[Certain] Completed 15 October, approximately 19:15.** Both arms resumed original RGB 5k weights and Adam states, froze encoder/dynamics/reward, and used the same 5,312-episode replay, LR 0.0001, batch 256 and horizon 9. A training-only calibration fixed Gaussian KL coefficient **0.007445042506870237** before fitting; learner seed was 20,261,017. No new training transitions were collected.

| New updates | Unconstrained old flags | Anchored old flags | Unconstrained retained observed / final | Anchored retained observed / final |
|---|---:|---:|---:|---:|
| 0, shared original | 44/64 | 44/64 | 1 / 0 | 1 / 0 |
| 250 | 44/64 | 43/64 | 0 / 0 | 0 / 0 |
| 500 | 40/64 | **51/64 (79.69%)** | 0 / 0 | 1 / 0 |
| 1,000 | 46/64 | 39/64 | 0 / 0 | 1 / 1 |

**[Certain] Development seed:** 123,000,000. The +500 direct arm contrast had unadjusted paired p = 0.003418, but this is checkpoint-selection data. **Fresh confirmation seed 125,000,000:** original **42/64 (65.63%)**, selected anchored +500 **49/64 (76.56%)**; original-only successes three, selected-only ten, exact paired p = **0.092285**. Both had zero retained observed/final successes. This fresh pair did not independently compare anchored against unconstrained +500.

**[Certain]** Common-input action-mean drift was about 83% lower with anchoring at +500. Yet anchored success fell at +1,000, so lower drift does not guarantee improved control. Nine cold evaluation jobs completed 576 episodes; fixed weights/Q scale, observed-start matching, source guards and saved-checkpoint/optimizer audits passed. Initial state/depth matched bitwise; rendered RGB varied.

**[Certain] Selected model:** RGB + state, frozen backbone counters at 5,000 and active Q/policy counters at 5,500. [Checkpoint](../../runs/mini-d1-policy-anchor-20261015-N64/training/anchored/checkpoints/new-000500.pt), [protocol/results](../../docs/research/mini-d1-policy-anchor.md), [complete report](../../runs/mini-d1-policy-anchor-20261015-N64/report.json), [confirmation](../../runs/mini-d1-policy-anchor-20261015-N64/confirmation.json).

**[Certain] Learned-policy retained-success RGB video:** [anchored +1,000, seed 123,000,000, environment 4](../../runs/mini-d1-policy-anchor-20261015-N64/videos/anchored-plus1000-seed123000000-env4-retained-final-wrist-rgb.mp4), [recording provenance](../../runs/mini-d1-policy-anchor-20261015-N64/videos/anchored-plus1000-seed123000000-env4-retained-final-wrist-rgb.json). This is the actual 101-frame wrist RGB recording, with 0.5333-second final retention. It belongs to **+1,000**, not the selected +500 checkpoint, and remains validation data.

## 20. E23: Mini four-way saved policy/value diagnostic

**[Certain] Completed 2026-10-15T22:26:57.923226+08:00.** Inference-only combinations of original RGB 5k and E22 anchored +500 were evaluated on 64 fresh cold nominal contexts each at reset seed 127,000,000, with 100 decisions per episode. No fitting or new training trajectories ran.

| Case | Policy | Q/value | Old flags | Retained observed / final | Mean realized return | Median max grasp drift (µm) |
|---|---|---|---:|---:|---:|---:|
| original | original | original | 38/64 (59.38%) | 0 / 0 | 676.16 | 66.01 |
| policy-swap | anchored | original | 40/64 (62.50%) | 0 / 0 | 677.60 | 62.07 |
| value-swap | original | anchored | 44/64 (68.75%) | 0 / 0 | 677.31 | 60.73 |
| anchored | anchored | anchored | 43/64 (67.19%) | 1 / 1 | 683.99 | 55.71 |

[Certain] All six pairwise old-flag contrasts use predeclared Holm correction. Complete raw trajectories, initial input audits, checkpoint provenance and conditional policy/Q effects are recorded in the [detailed diagnostic](../../docs/research/mini-d1-policy-value-diagnostic.md) and [raw results](../../runs/mini-d1-policy-value-diagnostic-20261015-N64/report.json). All observed starts matched before actions; state/depth matched bitwise, RGB variation was measured and hidden solver state was not certified. All simulators closed cleanly. 11 tests and the four real CUDA inference qualifications passed; existing training/simulation sources were unchanged.


**[Certain] E23 interpretation and RGB sensitivity addendum:** No old-flag pairwise contrast was conclusive after Holm correction (all adjusted p = 1.0); all conditional-effect/interaction bootstrap intervals included zero. With the original model and planner streams fixed, initial RGB variation produced active-channel first-action RMSE 0.154–0.164, versus 0.152–0.217 for saved head changes on common RGB. This read-only audit does not identify a closed-loop success effect. [Sensitivity evidence](../../runs/mini-d1-policy-value-diagnostic-20261015-N64/initial-RGB-sensitivity.json).


## 21. E24: Frozen anchored +500 cold repeatability

**[Certain] Completed 2026-10-15T22:54:54.948434+08:00.** Two new cold 64-environment repeats of the unchanged E23 anchored +500 checkpoint used the same nominal reset seed 127,000,000 and planner/global seed 20261015. Each episode executed 100 decisions. This adds 128 evaluation episodes / 12,800 decisions and zero training updates. The recorded reference is reused, not an additional fresh cohort.

| Run | Old flags | Retained observed / final | Mean return | Median maximum grasp drift (µm) |
|---|---:|---:|---:|---:|
| recorded | 43/64 (67.19%) | 1 / 1 | 683.99 | 55.71 |
| repeat-1 | 43/64 (67.19%) | 0 / 0 | 682.27 | 58.39 |
| repeat-2 | 47/64 (73.44%) | 0 / 0 | 682.33 | 55.02 |

[Certain] Across three observations per context, 41 contexts always passed the old detector, 15 always failed and 8/64 changed outcome; old-flag count range was 4. These are 64 unique contexts, not 192 independent resets. Cached identical-input planning was bitwise repeatable: True; recorded first actions were exactly reproduced: True.

[Certain] All observed initial state/depth matched bitwise, RGB differences were measured, weights/Q scale stayed fixed, episode checksums passed and simulators closed cleanly. 9 preparation tests passed. Hidden solver/contact state was not certified.


## 22. E25: Mini RGB successful-prefix imitation versus anchoring

**[Certain] Completed 2026-10-16T00:51:56.542267+08:00.** Both arms restarted original RGB 5k with restored optimizer states; frozen encoder/dynamics/reward; LR 0.0001; matched full 5,312-episode replay; +250/+500 saves. The only treatment was a small imitation penalty on recorded actions before first old-flag success, including the entering action. Failures and post-flag tails were excluded from imitation and retained for critic training. No training transitions were collected.

| Checkpoint | Old flags / 64 | Retained observed / final |
|---|---:|---:|
| original | 43 | 0 / 0 |
| anchor-only-0250 | 44 | 0 / 0 |
| anchor-imitation-0250 | 44 | 0 / 0 |
| anchor-imitation-0500 | 50 | 0 / 0 |
| anchor-only-0500 | 47 | 0 / 0 |

[Certain] Untouched confirmation, 128 paired contexts each:

| Model | Old flags / 128 | Retained observed / final |
|---|---:|---:|
| original | 79 (61.72%) | 1 / 1 |
| anchor-only | 85 (66.41%) | 0 / 0 |
| selected | 87 (67.97%) | 0 / 0 |

[Certain] Primary confirmation contrast: anchor-only-only 9, imitation-only 11; exact paired p = 0.823803. One optimization seed; development and confirmation remain separate.

[Certain] Imitation has a higher confirmation point estimate, but the primary paired comparison is inconclusive at 5%.

[Certain] Training-only imitation beta 0.000414107362; eligible actions 108,178. Both control milestones reproduced E22 model/optimizers/Q scale exactly. Fifteen preparation tests and all persisted/input checks passed. Confirmation phase: `complete`. [Protocol, results and limitations](../../docs/research/mini-d1-success-imitation.md), [complete report](../../runs/mini-d1-success-imitation-20261015-N64/report.json), [completion verification](../../runs/mini-d1-success-imitation-20261015-N64/completion-verification.json).

## 23. E26: Frozen old-flag outcome scoring and final-action selection

[Certain] Finished 2026-10-16T02:07:08.735945+08:00.

[Certain] Development, 128 paired nominal contexts per setting:

| Setting | Old flags | SR |
|---|---:|---:|
| sample | 97/128 | 75.78% |
| mean | 83/128 | 64.84% |
| goal-sample | 89/128 | 69.53% |
| goal-mean | 80/128 | 62.50% |

[Certain] Confirmation not run: No treatment exceeded sampled control by at least 8/128.

[Complete artifacts](../../runs/mini-d1-sr-campaign-20261016/report.json).

## 24. E27: Saturated Gaussian prior likelihood repair

[Certain] Finished 2026-10-16T03:30:02.217442+08:00.

[Certain] Development, 128 paired nominal contexts per setting:

| Setting | Old flags | SR |
|---|---:|---:|
| reference | 78/128 | 60.94% |
| likelihood-mpc | 89/128 | 69.53% |
| likelihood-direct | 63/128 | 49.22% |
| reset-likelihood-mpc | 88/128 | 68.75% |
| reset-likelihood-direct | 62/128 | 48.44% |

[Certain] Untouched confirmation, 256 paired contexts per setting:

| Setting | Old flags | Retained observed / final |
|---|---:|---:|
| reference | 175/256 (68.36%) | 1 / 0 |
| likelihood-mpc | 192/256 (75.00%) | 0 / 0 |

[Certain] Reference-only successes 20, selected-only 37; exact paired p = 0.033143968. Promotion requires >=16 net successes and p < .05/3: False.

[Complete artifacts](../../runs/mini-d1-sr-actor-repair-20261016/report.json).

## 25. E28: Conditional stronger demonstrations and sensor-policy distillation

[Certain] Finished 2026-10-16T05:23:02.968727+08:00.

[Certain] Teacher feasibility: provided 33/128, privileged 126/128; working sensor-policy package 78/128. These teacher results are excluded from learned-model ranking.

[Certain] Development, 128 paired nominal contexts per setting:

| Setting | Old flags | SR |
|---|---:|---:|
| reference | 83/128 | 64.84% |
| likelihood-mpc | 82/128 | 64.06% |
| likelihood-direct | 43/128 | 33.59% |
| reset-likelihood-mpc | 88/128 | 68.75% |
| reset-likelihood-direct | 50/128 | 39.06% |
| reset-likelihood-sampled | 52/128 | 40.62% |

[Certain] Confirmation not run: No student exceeded working reference by8/128.

[Complete artifacts](../../runs/mini-d1-sr-demonstrations-20261016/report.json).

## 26. E29: Common 128-context comparison of the four new policies

[Certain] Finished 2026-10-16T09:38:03.661835+08:00. All five models used the same two cold 64-environment reset groups, unchanged MPC, 100 decisions and zero updates.

| Model | Old flags / 128 | Retained observed / final | Paired p vs anchor | Holm p |
|---|---:|---:|---:|---:|
| anchored-500 | 89/128 (69.53%) | 4 / 1 | — | — |
| repaired-likelihood-3000 | 82/128 (64.06%) | 1 / 1 | 0.167068 | 0.668274 |
| repaired-reset-likelihood-3000 | 95/128 (74.22%) | 3 / 2 | 0.307456 | 0.922369 |
| demonstration-likelihood-3000 | 93/128 (72.66%) | 1 / 1 | 0.523467 | 1 |
| demonstration-reset-likelihood-3000 | 89/128 (69.53%) | 1 / 0 | 1 | 1 |

[Certain] This is the reusable development panel. Future models may reuse it for routine comparison; selected methods still need independently untouched final contexts. Earlier 256-context confirmation remains intact.

[Certain] All checkpoint/source hashes, success labels, finite traces, frozen weights, observed initial pairing and clean simulator closure passed. Initial state/depth matched bitwise; RGB differences were measured. Hidden solver/contact equality was not certified.

[Full protocol, confidence intervals and paired comparisons](../../runs/mini-d1-common128-20261016/report.json).

## 27. E30: Alignment supervision and corrective proposals on learner states

[Certain] Finished 2026-10-16T10:24:10.758163+08:00. Two new heads use RGB/state latents plus permitted state; simulator pose supplies training-only targets. The second head adds four-observation history. All foundation weights/Q scale remain fixed.

| Common-panel setting | Old flags /128 | Retained observed /final |
|---|---:|---:|
| anchored+500 (recorded E29 reference) | 89 | 4 / 1 |
| current | 80 | 0 / 0 |
| history4 | 90 | 3 / 2 |

[Certain] This reuses the fixed128 development panel. All new trajectories, input/label audits and checkpoint hashes are saved. Confirmation phase: `not_triggered`.

[Certain] Neither corrector gained at least8/128 versus the recorded reference.

[Complete artifacts](../../runs/mini-d1-alignment-corrector-20261016/report.json).

## 28. E31: Learned corrections versus MPC and privileged proposal controls

[Certain] Finished 2026-10-16T11:57:40.091191+08:00. All settings use the same128 nominal contexts and100 physical decisions; no fitting. Anchor and learned-MPC cases are reused where qualified.

| Setting | Old flags /128 | Retained observed/final | Role |
|---|---:|---:|---|
| anchor_mpc | 89/128 (69.53%) | 4/1 | sensor controller |
| learned_mpc | 90/128 (70.31%) | 3/2 | sensor controller |
| learned_direct | 0/128 (0.00%) | 0/0 | sensor controller |
| oracle_mpc | 90/128 (70.31%) | 2/1 | privileged diagnostic |
| oracle_direct | 127/128 (99.22%) | 103/96 | privileged diagnostic |

[Certain] Historical learned-planner action replay qualified: True. All recorded physical pairing, finite-value, label, weight and closure checks passed. Hidden contact/solver state equality is not certified.

| Primary comparison (second minus first) | Net old flags | Exact paired p | Holm p |
|---|---:|---:|---:|
| learned_mpc__vs__learned_direct | -90 | 1.61559e-27 | 4.84676e-27 |
| learned_mpc__vs__oracle_mpc | 0 | 1 | 1 |
| oracle_mpc__vs__oracle_direct | 37 | 1.45519e-11 | 2.91038e-11 |
| learned_direct__vs__oracle_direct | 127 | 1.17549e-38 | 4.70198e-38 |

[Certain] Privileged cases are not learned-policy success claims. Controller-mode interventions do not uniquely isolate Q error; reward target, horizon, sampling and integration remain distinct mechanisms.

[Complete report and all-iteration audit artifacts](../../runs/mini-d1-correction-diagnostic-20261016/report.json).

[Certain] Full trace analysis: the learned direct controller's median aligned downward command was −0.044 versus the teacher's −0.95; median final axial error was 86.08 µm. Corrective elite-weight shares fell from 6.17% to 0.04179% for learned proposals and from 6.48% to 0.03160% for true-pose proposals. All 12,800 historical learned-MPC actions replayed bitwise; all 640 episode command-memory traces matched EMA alpha0.2 within 7.16e−8. E31 found both a learned-command limitation and a planner integration limitation, without uniquely identifying Q or simulator error.


## 29. E32: Geometry feedback, phase/GRU/encoder, planner and compute-budget sweep

[Certain] Completed 2026-10-16T17:24:00.268036+08:00. Nine new sensor-only settings on the common128 panel; original reference packages reused. All physical/input/label/frozen-weight audits passed.

| Setting | Old flags /128 | Retained observed/final | Holm p versus anchor |
|---|---:|---:|---:|
| anchor_mpc | 89/128 (69.53%) | 4/1 | — |
| reset_likelihood_mpc | 95/128 (74.22%) | 3/2 | — |
| old_head_mpc | 90/128 (70.31%) | 3/2 | — |
| old_head_direct | 0/128 (0.00%) | 0/0 | — |
| geometry_direct | 49/128 (38.28%) | 0/0 | 8.08191e-07 |
| balanced_mlp | 82/128 (64.06%) | 1/1 | 1 |
| phase_mlp | 0/128 (0.00%) | 0/0 | 2.90806e-26 |
| gru | 0/128 (0.00%) | 0/0 | 2.90806e-26 |
| cnn | 0/128 (0.00%) | 0/0 | 2.90806e-26 |
| geometry_mpc | 81/128 (63.28%) | 1/1 | 0.606359 |
| geometry_mpc_noq | 0/128 (0.00%) | 0/0 | 2.90806e-26 |
| budget_low | 95/128 (74.22%) | 0/0 | 1 |
| budget_adaptive | 92/128 (71.88%) | 1/0 | 1 |

[Certain] Four new geometry branches used the same5312 training episodes and384 prediction-holdout episodes, matched800 supervised observations/update for3000updates; checkpoints selected before physical SR. CNN is a separate encoder copy; foundation weights/Q scale stayed fixed. Selector targets use offline teacher-action error differences, not physical outcome labels.

[Certain] These are development observations from one fitting seed. Lower-budget and direct modes change computation; timings include differing instrumentation. No general SR/efficiency superiority or unique causal mechanism is established by point estimates.

[Complete report, models, paired tests, timing, provenance and audits](../../runs/mini-d1-architecture-sweep-20261016/report.json).

## 30. E33: Same geometry checkpoints without learned phase execution routing

[Certain] Completed 2026-10-16T17:50:00.249522+08:00. Same exact E32 checkpoints and common128 contexts; no new fitting. Only execution routing changes to the original geometry threshold. Follow-up was motivated by E32 first-cohort failures.

| Same model, geometry routing | Old flags /128 | Retained observed/final | Holm p vs learned phase routing |
|---|---:|---:|---:|
| phase_mlp_geometry | 79/128 (61.72%) | 0/0 | 3.30872e-24 |
| gru_geometry | 89/128 (69.53%) | 2/1 | 6.46235e-27 |
| cnn_geometry | 106/128 (82.81%) | 2/2 | 7.39557e-32 |

[Certain] All source/input/label/frozen-weight and physical pairing checks passed. These are development results; no automatic promotion or independently confirmed architecture benefit.

[Complete readout-ablation artifacts](../../runs/mini-d1-architecture-sweep-20261016/readout-ablation/report.json).

## 31. E34: Low-budget MPC on the current reset-likelihood panel leader

[Certain] Completed 2026-10-16T18:01:44.378676+08:00. Same checkpoint and common128 contexts; only search budget changed. No new fitting. Conditional follow-up to the E32 budget screen.

| Search | Old flags /128 | Retained observed/final |
|---|---:|---:|
| Original512x6 | 95/128 | 3/2 |
| Low128x2 | 88/128 | 0/0 |

[Certain] Original-only24, low-only17; exact paired p=0.3488889. This is selected development work, not fresh confirmation.

[Complete results and audits](../../runs/mini-d1-architecture-sweep-20261016/leader-budget-transfer/report.json).

## 32. E35: Fresh256 confirmation: separate geometry encoder feedback versus repaired MPC

[Certain] Completed 2026-10-16T19:28:22.827656+08:00. Four new cold64-environment reset groups per model,100 decisions at10Hz, zero optimizer updates. Order alternated by group; all512 episode publications, frozen files and observed-reset audits passed.

| Frozen package | Old flags /256 | Wilson95 | Retained observed/final /256 |
|---|---:|---|---:|
| reset-likelihood-mpc | 191/256 (74.61%) | 68.94%–79.55% | 3/3 |
| geometry-feedback | 193/256 (75.39%) | 69.76%–80.27% | 9/5 |

[Certain] Geometry minus MPC old-flag difference: +0.78 percentage points; paired bootstrap95 interval -6.64 to +7.81 points. MPC-only 44, geometry-only 46; exact paired p=0.9161289. The predeclared single primary superiority criterion did not pass.

[Certain] Foundation and geometry hashes/readout were frozen before evaluation. Deployed inputs were RGB and permitted state; privileged pose only supplied recorded diagnostics. Retained labels are secondary and remain separate from old flags. Previous development128 episodes were not pooled. Initial state/depth matched bitwise; RGB differences were measured. Hidden solver state and robustness across training seeds remain unverified.


[Complete protocol, paired outcomes, intervals and physical audits](../../runs/mini-d1-geometry-confirmation-20261016-N256/report.json).

### E35 follow-up interpretation

[Certain] Post-evaluation traces: 57/63 geometry-feedback failures reached true lateral error ≤2 µm at least once, yet all 63 finished >5 µm above target. Failure median maximum grasp drift was 89.7 µm versus 14.3 µm in old-flag successes. Predicted descent was enabled outside the true 2 µm controller gate on 12.0%–17.6% of decisions by group. These are descriptive associations, not causal proof. Instrumented inference medians were 3.85–4.26 ms per 64 environments for geometry feedback versus 182.13–183.07 ms for repaired MPC.


[Detailed interpretation and proposed next experiment](GEOMETRY_CONFIRMATION_20261016.md), [episode-level failure analysis](../../runs/mini-d1-geometry-confirmation-20261016-N256/failure-analysis.json).

## 33. Dataset index and current interpretation

**[Certain] Main saved training datasets:**

| Dataset | Episodes / decisions | Location |
|---|---:|---|
| Original frozen N64 speed collection | 128 / 12,800 | [Depth episodes](../../runs/mini-d1-speed-48-64-20261013/N64/training/collection/episodes) |
| Two-hour frozen original-depth-peak collection | 2,752 / 275,200 | [Depth episodes](../../runs/mini-d1-collect-64-20261014-2h/collection/training/episodes) |
| Three-hour frozen A100 +500 joint capture | 3,840 / 384,000 | [RGB/depth episodes](../../runs/mini-d1-rgbd-collect-20261014-3h/collection/training/episodes) |
| E28 privileged-teacher Mini demonstrations | 512 / 51,200 | [RGB/depth/state episodes](../../runs/mini-d1-sr-demonstrations-20261016/dataset/episodes); 384 fit / 128 prediction holdout, split by reset group |

**[Certain]** Later 5,312-episode continuation replay combines only the original joint dataset's 3,456 training episodes with 1,856 eligible prior RGB online episodes, preserving holdout exclusions. Its 32 retained-observed and six retained-final labels are training outcomes, not evaluation successes. [Replay outcome audit](../../runs/mini-d1-head-isolation-20261015-N64/replay-outcomes.json).

**[Certain] Analysis-only follow-up:** inspection of all 64 fresh anchored +500 episodes found median maximum relative grasp drift **101.29 µm in its 15 old-flag failures versus 36.61 µm in its 49 successes**. No failed episode ended inside the retained detector's axial/profile-fit limits. The controller directly actuates translation and yaw, while two other action channels remain in the six-channel policy and controller-memory observations. These are descriptive findings, not proof of a causal mechanism or an implemented action-interface change. [Calculations and source hashes](../../runs/mini-d1-highest-sr-study-20261015/analysis.json), [detailed study](../../docs/research/mini-highest-sr-and-improvement-study-20261015.md).

**[Certain] Current interpretation after E35:** the best selected geometry-feedback package and repaired-MPC comparator had nearly tied fresh old-flag results, and retained final success remained 5/256 versus 3/256. In 57/63 geometry-feedback failures, true lateral error reached ≤2 µm at least once, but all 63 finished more than 5 µm above target. Failure median maximum grasp drift was 89.7 µm versus 14.3 µm in old-flag successes. These are descriptive associations, not a proven failure mechanism. [Failure traces and calculations](../../runs/mini-d1-geometry-confirmation-20261016-N256/failure-analysis.json).

**[Certain] Completion boundary:** E23–E35 are completed Mini studies; an untriggered confirmation is explicitly reported as not run. The conservative descent/grasp-controller follow-up is only proposed and is not recorded as an executed experiment. Future work is kept in the [short and long plans](NEXT_STEPS.md). No simulation, collection or training job was launched for this documentation update.


## 34. C0/C1/C2 development screen and fresh C2 confirmation, 17 October 2026

The completed common128 screen scored C0 106/128, stable-gate C1 100/128 and gentle-descent C2 114/128, each with retained final 1/128. C2 was selected for fresh confirmation.

The new four-cohort paired confirmation completed all512 episodes with frozen models, zero updates and passing publication/input/observed-reset audits: C0 190/256 old flags, retained observed/final 6/3; C2 186/256, retained 6/2. C2 minus C0 was −4/256, paired bootstrap95 interval −7.42 to +3.91 percentage points, exact paired p=.683489. The predeclared advancement rule did not pass; C2 was not promoted.

C0 met seated geometry in41 episodes but35 were outside it at episode end; C2 entered in40 and lost37. Near-seat axial prediction MAE was2.157/2.506µm, larger than the inspected axial tolerance scale. These are descriptive associations. The next proposed bounded intervention is near-seat geometry refinement with the foundation/encoder frozen initially, using training-only labels and reset-separated holdout; no new fit was started.

[Confirmation, diagnostics and operational notes](C2_CONFIRMATION_20261017.md), [paired report](../../runs/mini-d1-c2-fresh256-20261017-v2/report.json), [completion verification](../../runs/mini-d1-c2-fresh256-20261017-v2/completion-verification.json).


## 35. Near-seat geometry refinement and isolated hold pilot, 17 October 2026

Completed3,000 geometry trunk/output updates with foundation, visual encoder, phase output and normalization frozen. Saved+500/+1500/+3000; reset-group-separated prediction holdout selected+1500. Near-seat XYZ MAEs changed from0.873/0.829/3.995µm to0.693/0.668/3.433µm.

The model-only common128 comparison completed256 physical episodes: unchanged C0 scored106/128 old flags, retained observed/final5/3; refined geometry with the same C0 scored114/128, retained3/1. Entry paired p=.133801. The retained-outcome development gate failed.

The conditional separate hold experiment completed another256 physical episodes using that same refined checkpoint in both arms: contemporaneous refined C0 scored108/128, retained6/4; predicted-geometry hysteretic hold scored112/128, retained3/2. Entry paired p=.480682. Hold was active for about14.2% of steps;76.2%–85.6% of held true axial positions were outside the accepted range. No privileged signal controlled hold.

All eight cold cases passed physical/publication/observed-reset/frozen-weight audits; five implementation tests passed. Neither candidate was promoted and no fresh confirmation started. Next proposed work is training-only axial-bias calibration, with prediction-holdout qualification before further development testing. [Full report and artifacts](PRECISION_REFINEMENT_20261017.md).


## 36. Axial-calibration other-fit-seed replication, 17 October2026

Explicit follow-up to the failed five-hour campaign gate. Four cold64-environment cases completed256 episodes on the same development128 contexts, no updates: original geometry+C0 scored110/128 entry flags, retained observed/final8/3; axial calibration fit seed20261031 (+12000 selected by prediction holdout) scored109/128, retained6/3. The repeat-gain screen failed, so fresh256 confirmation was not run. The previously selected seed20261032 +3000 primary candidate was not changed. All observed-reset/publication/frozen-source audits passed; all simulators closed; no model was promoted. [Full replication report](AXIAL_REPLICATION_20261017.md).


## 37. Three-model RGBD geometry campaign and fresh confirmation, 17 October 2026

**[Certain] Completed:** 21:21–23:42, within the six-hour wall-clock cap. M1/M2/M3 each fitted seeds 20261041 and 20261042 for 3,000 updates, with checkpoints at +500/+1500/+3000. All six prediction-holdout selections chose +3000; first-seed packages were chosen for the three-model physical development screen. Six implementation checks passed before launch. This was supervised geometry refinement, not additional end-to-end WAM policy/world-model training. [Protocol](../../runs/mini-d1-rgbd-geometry-20261017/protocol.json), [fit reports](../../runs/mini-d1-rgbd-geometry-20261017/training-progress.json).

| Variant | Trained change | Execution |
|---|---|---|
| M1 | Frozen original RGB geometry base; new masked-depth encoder and residual fusion | Same hand-coded C0 feedback |
| M2 | M1 plus final RGB convolution fine-tuning at 3e-6 | Same hand-coded C0 feedback |
| M3 | M1 plus bounded uncertainty; Gaussian NLL geometry fitting | Mean alone controls the same C0 feedback; uncertainty is logged |

**[Certain] Training provenance:** 5,312 learner +384 privileged-teacher training episodes; a reset-separated prediction holdout contains 384 learner +128 teacher episodes. All fitting geometry labels come from saved simulator held/socket poses, including labels on learner trajectories. Teacher trajectories are explicitly assistance-labeled. Teacher training contributed 5,524 seated observations and 271 retained-final episodes. Depth normalization used training pixels only; no physical evaluation context was used for fitting. [Data audit](../../runs/mini-d1-rgbd-geometry-20261017/data-audit.json).

**[Certain] Development, 128 shared nominal contexts per package:**

| Package | Old flags | Retained observed | Retained final |
|---|---:|---:|---:|
| Original RGB geometry+C0 | 110/128 (85.94%) | 6/128 | 2/128 |
| M1 | 115/128 (89.84%) | 14/128 | 7/128 |
| M2 | 120/128 (93.75%) | 9/128 | 1/128 |
| **M3** | **119/128 (92.97%)** | **27/128** | **13/128** |

M1 and M3 passed the development advancement screen; M3 was selected by retained final, then retained observed, then old flags. M2's highest old-flag development score did not qualify it for retained-insertion advancement. [Development report](../../runs/mini-d1-rgbd-geometry-20261017/development/report.json).

**[Certain] Other training seed replication, same 128 development contexts, new contemporaneous original comparator:** original scored 105/128 old flags, retained observed/final 2/2; M3 seed 20261042 scored 117/128, retained 21/14. The recipe passed the replication gate; this is a second fitting-seed check on reused development contexts, not independent context confirmation. [Replication report](../../runs/mini-d1-rgbd-geometry-20261017/replication/report.json).

**[Certain] Fresh confirmation:** the locked primary M3 seed 20261041 +3000 and original each ran 256 new nominal contexts, with cold simulators, reversed package order across cohorts, 100 actions at 10 Hz, zero optimizer updates and unchanged physics/detectors/C0 action code. Initial state/depth matched bitwise; initial RGB differences were measured and logged. Observed-reset equality does not certify hidden contact/solver-state equality. All publication/physical/input audits passed.

| Package | Old flags | Retained observed | Retained final |
|---|---:|---:|---:|
| Original | 201/256 (78.52%) | 7/256 (2.73%) | 5/256 (1.95%) |
| **M3** | **229/256 (89.45%)** | **36/256 (14.06%)** | **15/256 (5.86%)** |

M3 minus original: old flags +28, retained observed +29, retained final +10. The primary exact paired retained-final p=0.0308838 passed the predeclared net>=8/256, p<.05 and old-flags>=-8 gate. Secondary old-flag p=0.0001751 and retained-observed p=0.0000010844. Only the primary locked fitting seed received fresh confirmation; this is not a many-seed robustness result. [Full confirmation](../../runs/mini-d1-rgbd-geometry-20261017/confirmation/report.json), [decision](../../runs/mini-d1-rgbd-geometry-20261017/confirmation-decision.json).

**[Certain] Selected checkpoint:** [M3 seed 20261041 +3000](../../runs/mini-d1-rgbd-geometry-20261017/training/M3/20261041/checkpoints/head-003000.pt), SHA256 `73ba102f3f32a087b86b29fd7cae338325b684cec2522b60c9b88afa65f035e1`, paired with the campaign's [frozen foundation](../../runs/mini-d1-rgbd-geometry-20261017/inputs/foundation.pt). No automatic working-model replacement occurred.

**[Certain] Why the high old-flag rate is not pure VLA/WAM SR:** the model estimates XYZ geometry from four-frame RGBD history and supplied state. C0 explicitly corrects lateral error, permits axial movement only when predicted radial error is <=2 micrometres, targets a fixed 0.5-micrometre axial offset, uses gain 3 and clips translation to +/-0.95. Rotation commands are zero for this controller; the bridge keeps the gripper closed. Foundation dynamics, reward/Q and the learned action prior do not select actions in this path. The 42D state includes robot telemetry, noisy socket position, exact socket orientation, an exact-socket-derived goal position and controller history/error. Thus there is simulator-supplied task information even though the separate privileged peg-pose fields are excluded from inference. The arm's ideal reference servo is a further simulation assumption, shared by all compared packages.

**[Likely] Interpretation:** explicit geometry control, simulator-supplied state, supervised geometry targets, added depth and teacher near-seat coverage help explain the strong old-flag outcomes. The measured fresh package improvement is supported, but this experiment does not isolate which of depth, teacher augmentation, uncertainty loss or other fitting changes caused it. No visual-input or state-only ablation was run here. Old flags accumulate any detection during the episode; final retained seating is much stricter. M3's 89.45% old flags and 5.86% final retention must always remain separate.

**[Proposed] Next work:** preserve frozen M3 as a comparison reference; inspect complete rollouts to distinguish missed seating from loss after seating, then collect training-only targeted recovery data and compare a retention-focused candidate against M3. Use another untouched confirmation set for the next selected candidate; do not reuse this fresh set for selection. [Execution record and artifacts](RGBD_CAMPAIGN_20261017.md).


<!-- native-wam-campaign-20261018:start -->

## 38. Native WAM model-focused improvement, 18 October 2026

**Execution status: failed.** Frozen reset-likelihood +3000 reference, native MPC only; no coded task action controller. Separate training/holdout native-candidate branches precede evidence-gated learned policy/value fits and a fixed-budget profiling audit. Training/evaluation outcomes are pending; no improved model SR is claimed. [Execution record and saved results](NATIVE_WAM_CAMPAIGN_20261018.md).

<!-- native-wam-campaign-20261018:end -->


<!-- native-wam-evaluation-recovery-20261018:start -->

## 39. Saved native-WAM fits and evaluation recovery, 18 October 2026

Four native-WAM fits completed (Q_TD and V x2 fitting seeds, 3,000 updates each). Replay-qualified candidate data retained31 training and30 holdout contexts;8/6 were misranked under the declared branch continuation. All selected checkpoints improved their within-recipe heldout objectives and passed coarse guards; no physical SR follows from those losses. Original evaluation stopped before its first action on the40GiB GPU-memory ceiling. The evaluation-only recovery uses fresh processes, retains that ceiling and preserves the failed run; no training was repeated. Current recovery status: **complete**. Completed development: neither trained native model gained8/128 old flags; no replication or fresh confirmation triggered. development: reference 84/128 old flags, retained 2/2, Q_TD 87/128 old flags, retained 0/0, V 80/128 old flags, retained 2/1. [Recovery record, exact models and paired results](NATIVE_WAM_EVALUATION_RECOVERY_20261018.md).

<!-- native-wam-evaluation-recovery-20261018:end -->

<!-- native-action-prior-20261018:start -->

## 40. Native WAM action-prior study, 18 October 2026

Status: **stopped at the data gate,13:46 on18 October**; no campaign process remains running. All39 collection cases completed (192 source +2,304 branch episodes). Matched contexts passed at105 training/56 holdout versus96/48 required, but strong-preference contexts failed at8/5 versus24/12 required. Twenty training contexts had a better alternative, exceeding that gate of8. Consequently **0/6 fits; no development, replication or new model SR**. No threshold was weakened, no fresh confirmation ran and no model was replaced. Frozen native H3/K512/I6 supplied actions; no task-specific coded action controller was used. All four candidate mean utilities tied in73/105 training and41/56 holdout contexts; weak lasting influence of a single-action intervention is a hypothesis to test with a small native action-chunk pilot. The follow-up chunk pilot was subsequently authorized; see experiment41 below. [Execution record and results](ACTION_PRIOR_CAMPAIGN_20261018.md), [saved-label diagnosis](../../runs/mini-d1-action-prior-20261018/label-signal-diagnostic.json).

<!-- native-action-prior-20261018:end -->

<!-- native-chunk-pilot-20261018:start -->

## 41. Native WAM one-action versus three-action signal pilot, 18 October 2026

Status: **completed17:24, no campaign process running at19:53; GPU idle**. All24 cases/1,536 physical episodes passed audits, including the two preserved cases plus22 recovery cases. Fifty common replay-qualified contexts remained. Strong contexts were4/50 for one action and5/50 for three actions; length3 failed the minimum10 and net gain4 (observed+1). Paired strong-context discordances were2 one-action-only/3 three-action-only, diagnostic exact p=1.0. Length3 had10 contexts with an alternative better than incumbent, passing that gate of8; coverage also passed48. Candidate/arm final RNG states matched within each of the three independent repeats. The overall signal gate failed. Four native candidates x3repeats x2chunk lengths used frozen reference/native H3/K512/I6, unchanged physics/detectors and no coded task action controller. No holdout/development contexts, fitting, new model SR, fresh confirmation or model replacement. The filesystem-write failure and original17:38 deadline remain preserved. [Protocol, progress and results](NATIVE_CHUNK_PILOT_20261018.md).

**Proposed next, not launched:** [separate P1/P2 likelihood-only pilot](PRIOR_LIKELIHOOD_PILOT_PLAN_20261018.md). Existing positive labels support91 training/47 holdout contexts (323/177 candidate entries);19/11 have nonuniform positive weights. Train only the learned prior, two seeds/recipe, at most1,500 new updates/fit and a proposed two-hour cap, then common-metric selection and native physical checks. P3 preference fitting and further chunk collection are deferred. The original combined preference gate is not weakened or reclassified; no new model SR is claimed.

<!-- native-chunk-pilot-20261018:end -->

<!-- native-prior-likelihood-pilot-20261018:start -->

## 42. Native WAM P1/P2 likelihood-only prior training, 18 October 2026

Status: **complete**. Completed fits: 4/4, each capped at1,500 new prior updates. No likelihood-only prior gained8/128 development old flags. development: reference 86/128 old flags, P1 81/128 old flags, P2 88/128 old flags. Existing91 positive training/47 positive holdout contexts; P1 uniform versus P2 outcome weighting, two fitting seeds each. Only `_pi` trains; encoder/dynamics/reward/Q/Qscale remain frozen, with unchanged native MPC and no coded task action controller. Two-hour cap; no fresh confirmation or model replacement. [Training details, status and results](PRIOR_LIKELIHOOD_PILOT_20261018.md).

<!-- native-prior-likelihood-pilot-20261018:end -->

<!-- estimated-socket-adaptation-20261019:start -->

## 43. Estimated socket pose WAM encoder adaptation, 19 October 2026

**Completed 02:17 Shanghai time; no training/evaluation process remains running.** Started from the best model-only reset-likelihood +3000 reference. Fine-tuned its existing RGB/state/fusion encoder for 3,000 actual Adam steps; all dynamics/reward/Q/target-Q/prior weights and Q scale stayed bitwise unchanged. Training used 3,456 original training episodes; 384 reset-group holdout episodes remained excluded from gradients. A frozen learned teacher used original supplied state only during training/prediction diagnostics. No coded task action controller was added.

The new effective contract uses episode-persistent Gaussian socket translation error (3.314507 µm std/axis) and world rotation-vector error (0.25°, 0.25°, 1° std). Goal and socket-relative features derive consistently from this same estimate and one disclosed fixed task-frame calibration. RGB and robot telemetry are preserved; this is a synthetic sensor assumption, not a learned pose estimator or strict InsertionWM reproduction.

Fresh cold comparisons, 128 contexts per condition: original/original inputs **88/128 old flags (68.75%)**; original/estimated inputs **68/128 (53.13%)**; adapted/estimated inputs **81/128 (63.28%)**. Adaptation gained **13/128 = 10.16 percentage points**, exact paired **p=0.08543**, so improvement is inconclusive. Retained-observed counts were 1/1/1 and retained-final counts 1/1/0 across those three conditions. The old working reference was not replaced.

All 384 episodes/38,784 observations passed independent pose/goal and label audits. Estimated socket pose/goal were bitwise paired between noisy-input models; raw initial state/depth matched, initial RGB differences were measured. Socket translation and orientation stayed fixed within every episode. Four sensor tests and CUDA encoder-gradient/checkpoint round-trip qualification passed. Selected checkpoint: `runs/mini-d1-noisy-socket-20261019/training/checkpoints/encoder-003000.pt`. [Configuration, results, interpretation and next steps](NOISY_SOCKET_ADAPTATION_20261019.md).

<!-- estimated-socket-adaptation-20261019:end -->

<!-- noisy-retention-RL-20261019:start -->

## 44. Fresh noisy-input retained-insertion WAM learning, 19 October 2026

Status: **complete**; 640/640 collected episodes; 2/2 completed fits. parent: 84/128 old flags, retained observed/final 1/1; seed_20261101: 100/128 old flags, retained observed/final 1/0; seed_20261102: 100/128 old flags, retained observed/final 0/0. No candidate passed the predeclared retained-final improvement screen; keep the parent/reference unchanged. Only noisy-input learned-policy trajectories and declared environment rewards enter the new full-WAM fits. No exact-state teacher targets, privileged action demonstrations or coded task controller. Parent teacher history is disclosed. [Protocol, live status and results](NOISY_RETENTION_RL_20261019.md).

Completed04:20 Shanghai time. Each fit executed3,000 model and3,000 policy Adam steps. Retention coverage was only2/512 training episodes (1 retained-final), with0/128 holdout positives. All1,024 episodes/103,424 effective observations passed the independent final audit. Next recommendation: training-only axial near-seat coverage and retention-focused replay; no follow-up job has been launched.

<!-- noisy-retention-RL-20261019:end -->

<!-- old-flag-priority-20261019 -->

User steering, 19 October: **focus on old flags first** for future experiments. Experiment44's retained-final-primary failure remains unchanged. Both new seeds scored100/128 old flags under noisy inputs; seed20261101 is the provisional next baseline because it has the slightly lower original holdout score. The old-flag dataset has341/512 training positives and86/128 holdout positives. A trace audit found no old flags at reset; the two seeds share17 failures and each has11 other failures. Next recommendation: fresh paired baseline confirmation, then a bounded full-WAM old-flag objective pilot with a successful-prefix auxiliary ablation. No new job is launched by this plan. [Old-flag-first plan](OLD_FLAG_NEXT_MODEL_PLAN_20261019.md).

<!-- old-flag-first-20261019:start -->

## 45. Old-flag-first full-WAM improvement, 19 October 2026

Status **complete**; 4/4 fits complete. No new first-hit model passed the complete predeclared improvement/confirmation rule. Preserve the current reference and inspect failure/prediction diagnostics before further collection. No coded task controller or new privileged teacher targets; noisy pose/derived goal/native MPC fixed. Old flags primary; retained metrics secondary. Inherited privileged-teacher ancestry disclosed. [Protocol, status and results](OLD_FLAG_CAMPAIGN_20261019.md).

<!-- old-flag-first-20261019:end -->

<!-- old-flag-first-20261019:final-numbers:start -->

### Experiment45 recorded physical results

Old flags are primary. Retained-observed and retained-final are separate secondary labels.

initial-confirmation (paired nominal contexts):

| Model | Old flags | Retained observed / final |
|---|---:|---:|
| older_parent | 159/256 | 1 / 1 |
| candidate | 192/256 | 1 / 1 |

candidate versus older_parent: net +33 flags; exact paired p=0.000810009.

Locked candidate passed the fresh old-flag confirmation.

development (paired nominal contexts):

| Model | Old flags | Retained observed / final |
|---|---:|---:|
| baseline | 95/128 | 0 / 0 |
| A_20261111 | 0/128 | 0 / 0 |
| A_20261112 | 0/128 | 0 / 0 |
| B_20261111 | 0/128 | 0 / 0 |
| B_20261112 | 0/128 | 0 / 0 |

A_20261111 versus baseline: net -95 flags; exact paired p=5.04871e-29.
A_20261112 versus baseline: net -95 flags; exact paired p=5.04871e-29.
B_20261111 versus baseline: net -95 flags; exact paired p=5.04871e-29.
B_20261112 versus baseline: net -95 flags; exact paired p=5.04871e-29.

final-confirmation: no completed comparison; partial cases are preserved in the run folder.

Completed fits: 4/4; actual model/policy Adam steps by fit: A_20261111 1500/1500, A_20261112 1500/1500, B_20261111 1500/1500, B_20261112 1500/1500.

No new first-hit model passed the complete predeclared improvement/confirmation rule. Preserve the current reference and inspect failure/prediction diagnostics before further collection.

The first launch stopped during checkpoint qualification (device type conversion), before any physical case or real fit. Five CUDA probe updates were discarded. Corrected qualification passed; original14:22 China-time deadline was preserved. Historical privileged-teacher ancestry remains disclosed; no new privileged targets or coded task controller.

[Full protocol and results](OLD_FLAG_CAMPAIGN_20261019.md).

<!-- old-flag-first-20261019:final-numbers:end -->


## 2026-10-19 — Native ACT final campaign and pi0.5 capacity test

[Certain] Started fresh ACT evaluation:3 trained seeds ×128 context IDs, with historical QAWM reference. Full results pending; source/checkpoint/namespace guards frozen. In parallel, started bounded two-A100 native pi0.5 update/save/restore qualification, batch2 integration only; full native batch256/30k not yet launched. TD-MPC2 and DP remain deferred. See [dated record](ACT_FINAL_PI05_QUALIFICATION_20261019.md) and baseline/runs/act-final-20261019/plan.json.

<!-- today-suite-20261019:start -->

## 46. Conservative WAM improvement, compression and budget suite, 19 October2026

Status **complete**; 4/4 full-WAM fits; 6/6 dynamics fits. Reference remains192/256 old flags (75.0%), retained observed/final1/1; first-hit replacements0/128 rejected. reference: 88/128 old flags, retained 3/1; C_20261121: 82/128 old flags, retained 0/0; C_20261122: 77/128 old flags, retained 0/0; D_20261121: 76/128 old flags, retained 0/0; D_20261122: 80/128 old flags, retained 0/0; FP16: 81/128 old flags, retained 0/0; PTQ: 87/128 old flags, retained 0/0; FP_refine_20261122: 84/128 old flags, retained 0/0; QAT_20261122: 81/128 old flags, retained 2/1; QAWM_20261122: 94/128 old flags, retained 0/0; FP32_high: 96/128 old flags, retained 2/0; FP32_low: 90/128 old flags, retained 1/0; FP_selector: 99/128 old flags, retained 1/1. No independently confirmed full-WAM replacement from this suite; keep the75.0% confirmed reference. Compression/allocation comparisons are exploratory and separately reported. No coded task controller or new privileged targets; noisy socket position/orientation and derived goal fixed. Historical teacher lineage disclosed. [Frozen plan, live progress and results](TODAY_MODEL_QUANT_BUDGET_20261019.md).

<!-- today-suite-20261019:end -->

Evening interpretation,19 October2026: suite completed18:46. QAWM's94/128 versus
88/128 gave net+6 and paired exact p=.377; the FP selector's99/128 versus96/128
gave net+3 and p=.678. Both are exploratory, not confirmed gains. INT8 packages
did not beat FP32 planning p95 in the measured standalone profile; joint
precision/search allocation was therefore not triggered. All four full-WAM
continuations lost to their paired reference. The confirmed75.0% noisy-pose model
remains the reference for that input condition.

<!-- clean-robot-20261019:start -->

## 47. Queued clean-start RGB/robot-only WAM,19 October2026

Status **complete**; 2/2 clean-start fits complete. Random initialization, no privileged-teacher ancestor/demonstrations/old-model data; object position/orientation/goal absent. Robot telemetry and simulator environment rewards remain disclosed. initial_20261201: 0/128 old flags, retained 0/0; trained_20261201: 48/128 old flags, retained 0/0; initial_20261202: 4/128 old flags, retained 0/0; trained_20261202: 2/128 old flags, retained 0/0. [Queue, protocol and results](CLEAN_ROBOT_ONLY_QUEUED_20261019.md).

<!-- clean-robot-20261019:end -->

Evening interpretation,19 October2026: clean pilot completed20:02. The primary
seed was chosen by prediction holdout before physical outcomes:48/128=37.5%
(Wilson95%29.59–46.14%), against its own0/128 untrained initialization. Second seed
2/128=1.56% against4/128 shows poor fitting-seed robustness. Both retained metrics
were0 for both trained seeds. All eight evaluation input/socket audits passed.
No object pose/goal inputs or privileged-teacher lineage; exact robot telemetry
and simulator-derived environment rewards remain disclosed. This information
condition differs from the75% noisy-pose reference. No further job was launched
by the21:13 status review; the local GPU was idle.

User clarification,19 October2026: the intended clean start retains the same
RGB +42D effective state as the other current models, with noisy socket position
AND orientation and a consistently estimated goal, while removing privileged
training ancestry. The assistant's robot-only32D choice did not match that intent;
experiment47 remains a separate ablation. No corrected input-matched clean model
has been trained. The user selected detailed results only; no new run was launched.
[Expanded QAWM/selector SR, pairing, timing and corrected input contract](INT8_QAWM_BUDGET_SR_DETAILS_20261019.md).

<!-- joint-int8-budget-20261019:start -->

## Combined INT8 + budget selector and isolated resource measurement,19 October2026

Status **complete**; 24/24 resource profiles; 2/2 selector fits. Wait for shared lease and idle GPU; do not interrupt existing work. One shared QAWM INT8 engine plus a newly trained episode-level high/low selector; same noisy42D sensing, historical teacher lineage disclosed, no coded task assistance. FP32_high: 91/128 old flags; FP_selector: 93/128 old flags; INT8_high: 93/128 old flags; INT8_selector: 99/128 old flags. [Protocol, RAM/parameters/latency and progress](INT8_BUDGET_COMBINED_20261019.md).

<!-- joint-int8-budget-20261019:end -->

Architecture documentation added: [simple input-to-output flow and detailed INT8 QAWM + budget design](INT8_BUDGET_QAWM_ARCHITECTURE.md). This is documentation only; the current queued experiment continues unchanged.

<!-- clean-noisy42-20261019:start -->

## Intended clean-start RGB/noisy42 WAM,19 October2026

Status **complete**; 640/640 collected episodes; 2/2 completed fits. Same permitted noisy position/orientation/estimated-goal inputs as current models; fresh tensors, no privileged-teacher ancestry/demonstrations/old-policy data. Robot telemetry and simulator environment rewards remain disclosed. Wait behind INT8/budget work and shared GPU lease; two5000-step full-WAM fits and fresh paired evaluation. ancestral_reference: 83/128 old flags; initial_20261221: 0/128 old flags; trained_20261221: 0/128 old flags; initial_20261222: 0/128 old flags; trained_20261222: 0/128 old flags. [Queue, protocol and results](CLEAN_START_NOISY42_20261019.md).

<!-- clean-noisy42-20261019:end -->

## 19 October 2026 — online/offline comparison design and pi0.5 allocator investigation

[Certain] The user asked how to address pi0.5 OOM and compare continual QAWM/online RL, which can use both outcomes, against offline imitation. A draft protocol now separates fixed-data comparison, equal-interaction learning curves, and failure-data/QAWM mechanism controls. Native SmolVLA has no inherent success-only restriction; its ordinary action imitation objective does not turn unsuccessful actions into negative supervision. Current recovered data has1,435 old-flag-selected imitation train episodes versus3,072 all-outcome replay train episodes. Historical richer state/exact-goal conditions remain distinct from new noisy-state training. See Mini/doc/ONLINE_OFFLINE_COMPARISON_PROPOSAL_20261019.md. No comparison campaign or deferred TD/DP run launched.

[Certain] pi0.5 full batch256 failed a48.69GiBtemporary allocation on bothA100s. A proposed preallocation test revealed sharedrun_env.sh overrides the setting tofalse; the ineffective test was stopped through its ownedguard (OwnedStopRequest). Repairedrun pi05-batch256-prealloc-runtime-20261019 guard71540 applies true before JAXimports, retaining95%GPU/80GiBRSS/96GiBcontainer safeguards and fresh fullparameter/nativebatch256 setup. This remains a two-update qualification, not fulltraining. QAWM shared4090 work is untouched.

<!-- evaluation-metrics-requirement-20261019 -->
## Evaluation inference milliseconds and parameter recording,19 October2026

User requires inference ms and parameter counts for every evaluated model.
Implemented a shared recorder and versioned clean42 queue amendment, preserving
its original protocol, prepared random weights, actions/RNG and fitting plan.
Only the waiting queue processes were relaunched; the active INT8 evaluation
finished untouched. Clean42 subsequently acquired the lease and began collection.
New sidecars record per-action ms, mean/p50/p95/p99, first/steady timing, batch,
hardware/software and logical core/selector/total versus resident Torch counts.
Six CPU checks passed, including action/RNG preservation, timing synchronization,
parameter accounting and worker-only routing. Checkpoint inventory also preserves
Torch/NumPy/Python RNGs and does not initialize CUDA.

A CPU-only ledger recovered410 evaluation-cohort records, with371 historical
timing summaries initially available. Missing timings/means/raw samples and
unresolved historical parameter mappings remain unavailable. Historical coded/
privileged conditions are not new compliant model rankings. Default worker hooks
and the persistent AGENTS rule are staged after all frozen jobs finish. No old
protocol/raw report/source snapshot is rewritten, and no new SR rollout is launched
by backfilling. [Live ledger](EVALUATION_INFERENCE_PARAMETERS_20261019.md).


## 20 October 00:08 CST — preallocation failed; accumulation semantic checks passed

[Certain] Verified-preallocation run pi05-batch256-prealloc-runtime-20261019 failed its firstupdate with the same52,280,293,832-byte temporary allocation on bothA100s. Runtime preallocate=true and80,725,526,528-byte pools were verified. Guardexit1/reasonnull after130.259s; peakownedRSS28,675,665,920bytes,container85,975,662,592bytes. Zero optimizerupdates; owned71540/71542gone andbothGPUsidle1MiB. No fulltraining/checkpoint written. Preallocation alone does not resolve thisconfiguration.

[Certain] Prepared an explicit accumulation adapter using native model.compute_loss/trainablefilter, nativeAdamW/clipping/schedule and nativeEMA. A full256sample batch from the unchanged native loader is split into8global32microbatches (16 perGPU). Rawgradient means are accumulated, then clipping/AdamW/schedule/EMA are applied once perlogical256sampleupdate. PersistentTrainState schema is unchanged; checkpoint only atcompletedlogicalboundaries. IndependentmicrobatchRNG draws and summationorder differ frommonolithic256; no claim ofbitwiseequivalent stochastictraining.

[Certain] CPU semantic controls passed against actual pinned native train_step, using a small deterministic BaseModel: K8 full-batch parity for trainable/frozen-parameter cases, K1 stochastic parity, and K8 twoCPUdevice sharding cases, each3logicalupdates. Model/Adam/EMA/step differences were atmost1.12e-8; optimizer andschedule counters advanced exactlyonce perlogicalupdate. This is CPUsemantic evidence, not fullpi05GPU/checkpoint evidence. V1 and two-deviceV2 results preserved.

[Certain] Launched one bounded accumulation GPUqualification at baseline/runs/pi05-accumulation-20261020, guard72259. Fresh releasedpi05_base; two plannedlogicalupdates, nofulltraining/checkpoint. Preflight bothA100sidle,container58,006,683,648bytes,sourcepinsverified;86compilationcachefilescopied and byte-checked. Same95%GPUallocation,80GiBRSS/96GiBcontainer,1200seconds,oneCPUthread,nice0. Inspect actualresult beforepromotion. ACT triggernotmet;TD/DPremain deferred andQAWM4090untouched.

## 20 October — accumulated updates passed; reproduction scope audited

[Certain] Two effectivebatch256 updates passed in pi05-accumulation-20261020, guardexit0, losses0.1885664463/0.1997421384. PeakJAXin-use45.4GiB perGPU, separatefromreservedpool; peakownedRSS28,695,584,768bytes/container86,087,954,432bytes. Fulltraining hasnotstarted. Checkpoint/resume qualifier ispreparedlocally andnotyetlaunched.

[Certain] Useraskedwhetheradjustmentschangecoremethod. NativePi05 architecture, fullparameter initialization, flowmatchingobjective, AdamW andEMA remain; accumulationpreserves effective256 and30000logicalupdates butchangesexactRNGdraws/reductionorder. A materialearlierinputdifference isdiscrete_state_input=True inMiniadapterversusFalseinpi05_libero;TrueisgeneralPi05native default butaddsstate tokens. Labelasstate-conditionedMiniadaptation, notidenticalLIBEROpreset. Earlier'unchanged'wordingwastoo broad. Detailedfaithfulness-audit.jsonsavedlocally; no silentinputconfigchange.

<!-- process-status-20261020-0054 -->
## Process snapshot,20 October2026

At 2026-10-20T00:54:21+08:00: INT8 + selector complete,99/128 old flags (77.34%) versus91/128 FP32 high; exploratory paired p=.256. Combined package7,434,796 logical parameters; actual batch64 planning p50 98.00–106.79ms versus188.06–190.06ms. Both clean-noisy42 fits completed5000 updates, but trained seeds currently score 0/64 and 0/128. Fresh evaluation remains running (7/10 cases); this recipe has not improved SR. Inference/parameter sidecars and CPU ledger active; default hooks wait for frozen jobs. No jobs interrupted or new training launched. [Detailed snapshot and next decision](PROCESS_STATUS_20261020.md).

<!-- clean42-final-diagnosis-20261020 -->
## Final clean-start results and failure diagnosis,20 October2026

Completed01:06:20; both clean-noisy42 seeds0/128 old flags, matched ancestral reference83/128 (64.84%); all retained metrics0. Both5000-update fits finished; holdout selected3000. The fixed random dataset contained512 training+128 holdout episodes, zero successes, and no training state with absolute axial error below60.92µm. Easy resets changed XY noise only. Trained policies descended but drifted laterally to median90.08/85.81µm, versus1.63µm reference. These observations favor improved task coverage and iterative own-policy collection before longer fixed-data fitting; causal attribution is not isolated. INT8+selector remains99/128 on its separate matched suite, exploratory. Metrics defaults installed01:06:55. No new training launched. [Final results, inference/parameters, measured evidence and next design](CLEAN_START_FAILURE_DIAGNOSIS_20261020.md).

<!-- mini-doc-consolidation-20261020 -->
## Documentation consolidation and99/128 lineage,20 October2026

Moved17 root documentation files into `Mini/doc/`; the original scene README is `MINI_SCENE.md` to preserve the existing documentation index. Kept `Mini/AGENTS.md` for instruction discovery. Rebased342 Markdown links with zero regressions among previously valid links, and updated future result/history exporters to the new paths. Existing frozen run protocols, source snapshots and checkpoints remain untouched; migration backups/map are in `runs/mini-doc-migration-20261020/manifest.json`.

[New99/128 data/training lineage](INT8_SELECTOR_99_OF_128_DATA_TRAINING_LINEAGE.md) verifies the exact base/engine/selector hashes, distinguishes prior privileged ancestry from current noisy inference, and records the successful-data exposure: full-WAM341/512 train successes, compression373/512, then192 paired INT8 selector training contexts plus64 holdout. Selected QAWM and selector artifacts are each250-step checkpoints from longer completed fits. The separate clean-start failure-only data was never used by this package. No training or simulator evaluation was launched.


<!-- offline-baseline-noisy-input-audit-20261020 -->
## Offline baseline noisy-pose input audit,20 October2026

[Certain] Current ACT/DP/SmolVLA/pi0.5 use seven joints and omit socket estimates; offline TD-MPC2 uses historical42D state with exact orientation/goal. Fresh audit: all3840 episodes and387840 observations have socket quaternions equal to truth. User now requires noisy position AND orientation for every offline baseline during training and evaluation. Held new pi0.5 launches pending corrected data/input/normalization and requalification; preserved historical checkpoints and frozen sources. Recorded noisy-policy corpus candidates and ancestry/data-exposure caveats; no corrected-input training or simulator rollout launched. [Full audit and next admission criteria](OFFLINE_BASELINE_NOISY_INPUT_AUDIT_20261020.md).

<!-- oct20-serial-ablation-sr-20261020 -->
## 20 October — verified final results and sequential latency requirement

Completed combined common128 panel: FP32 high91/128 (71.09%), FP selector93/128 (72.66%), INT8 high93/128 (72.66%), INT8+selector99/128 (77.34%). Combined retained observed/final1/1; paired old-flag p=.256 versus FP32 and .392 versus INT8 high, exploratory. Both intended clean-noisy42 fits finished5000 updates and scored0/128 each; paired ancestral reference83/128. No automatic promotion. Existing raw protocols/results remain frozen.

Scheduling audit confirms the combined experiment's24 resource profiles ran sequentially in fresh processes; physical comparisons likewise waited for each model and simulator to exit. The combined package shared FP tensors and one INT8 context across budget views. Some earlier today-suite measurements used multiple resident configuration copies and remain a separate condition. New latency/resource work must record one package at a time, synchronized calls, PID/start/end, memory/utilization preflight, parameters, first/steady p50/p95/p99 and batch size. No unnecessary repeat of the completed combined512-episode evaluation.

Authorized follow-up: one bounded sequential campaign with compact fresh paired ablations, reward/prior-module INT8 pilots, and two conservative prior-only SR fits. Existing noisy sensing/goal, native servo and ancestry disclosures persist. No new privileged teacher or coded task controller. [Plan and live results](SERIAL_ABLATION_SR_PLAN_20261020.md).

<!-- paper-sr-presentation-20261020 -->
## Conference-paper methods and SR presentation,20 October2026

At 2026-10-20T01:47:21+08:00, the user requested paper wording for the99/128 INT8+selector package and specified that the original task-detector metric should be called **success rate(SR)**, with no retained-insertion results in the paper draft. [New methods/results/appendix draft](INT8_SELECTOR_CONFERENCE_PAPER_DRAFT.md) separates inherited WAM adaptation, QAWM dynamics refinement and episode-level selector fitting; defines SR once; preserves noisy inputs, privileged training ancestry, train/holdout/evaluation separation and completed-versus-selected update counts. The exploratory99/128 result and paired comparison uncertainty remain explicit. Existing raw metrics/protocols/checkpoints are unchanged; no training or evaluation launched.

<!-- oct20-serial-campaign-live-20261020:start -->

## Sequential compression/selector ablations and SR-prior fits,20 October2026

Status **complete**; 2/2 prior fits, 6 serial standalone profiles, 11 completed fresh cases. The prior combined99/128 and clean0/128 results are recorded in prior-results-audit.json and remain frozen. Single-package latency profiling, missing dynamics loss terms, selector information/cost ablations and reward/prior INT8 pilots; native noisy-input WAM SR fits use successful learned-policy prefixes with frozen non-policy weights. No coded task controller or new privileged teacher; historical ancestry disclosed. FP32_high: 44/64; INT8_high: 47/64; INT8_low: 45/64; INT8_selector: 48/64; PTQ: 45/64; QAT_20261122: 40/64; selector_no_cost: 36/64; rollout: 44/64; ranking: 45/64; latent_only: 47/64; state_only: 39/64. [Frozen plan, live results and limits](SERIAL_ABLATION_SR_PLAN_20261020.md).

<!-- oct20-serial-campaign-live-20261020:end -->

<!-- oct20-stronger-prior-anchor:start -->

## Stronger policy-anchor SR follow-up,20 October2026

Status **complete**; 2/2 fits, 3 physical comparison cases. The first0.1-KL prior recipe was rejected by prediction-only drift checks; new1.0-KL/LR3e-6 recipe uses the same successful noisy-input data, frozen non-policy weights and unchanged0.05 KL guard. Wait behind the current campaign; fresh nominal comparisons only for eligible candidates; one model at a time. Historical ancestry remains disclosed. [Protocol/progress/results](SR_STRONGER_PRIOR_ANCHOR_20261020.md).

<!-- oct20-stronger-prior-anchor:end -->

<!-- int8-selector-confirmation-proposal-20261020 -->
## Independent confirmation proposal,20 October2026

Verified that the original99/128 versus91/128 SR comparison already used fresh paired contexts, separate from selector train/holdout, with selection locked before evaluation. It remains a128-context/two-reset-group pilot (paired p=.256). Proposed an untouched1,024-context-per-package confirmation with frozen artifacts, four packages evaluated sequentially, noisy-input audits, SR definition, inference/parameter recording and fixed primary comparison. This is a recommendation, not a new result; **no training/evaluation launched**. [Concrete proposed protocol](INT8_SELECTOR_FRESH_CONFIRMATION_PROPOSAL_20261020.md).

<!-- oct20-other-module-int8-v2:start -->

## Reward/prior INT8 full-linear export retry,20 October2026

Status **complete**. First module engines failed all-matrix INT8 verification because custom NormedLinear operations were not decomposed. Queue a separate corrected adapter using float-parity-preserving existing decomposition; leave running jobs/source guards intact. Train-only calibration, real TensorRT kernel checks, exclusive batch1/batch64 profiles and at most3×64 fresh episodes. [Protocol/status/results](OTHER_MODULE_INT8_RETRY_20261020.md).

<!-- oct20-other-module-int8-v2:end -->

<!-- oct20-serial-latency-measured -->
## 20 October — new exclusive latency measurements and first fitting outcomes

Six fresh-process standalone profiles completed sequentially, with non-overlapping recorded intervals and memory/utilization/PID preflight. Batch1 p50/p95 ms: FP32 high36.39/50.14, INT8 high37.69/50.39, INT8+selector15.44/16.77 (the repeated observation chose low). Batch64:184.75/193.32,163.17/178.59,78.92/113.52 respectively; selector6 high/58 low on the profiling observations. Logical counts7,399,018 base and7,434,796 combined. [Complete measured resources/scope](SERIAL_LATENCY_RESULTS_20261020.md). No general single-robot INT8 speedup is established.

Both first prior-only seeds completed1000 updates. Heldout NLL improved from0.81656 to about0.58, but saved checkpoints exceeded the unchanged0.05 KL guard; neither is admitted to SR evaluation. This is a prediction-only rejection, not a measured0% SR. Two selector information ablations completed1500 updates each; both selected250. Missing rollout-only/ranking-only dynamics fits completed500 updates each and both compiled/qualified for actual INT8. Fresh development is running; no new SR claim yet.

Reward/prior module conversion built engines but failed full-matrix INT8 verification: custom NormedLinear hidden layers had not been decomposed. Failed artifacts remain preserved. A corrected full-linear retry is queued after the [stronger-anchor SR follow-up](SR_STRONGER_PRIOR_ANCHOR_20261020.md), which itself waits behind the current campaign. No current source guard or GPU process was interrupted. [Corrected module retry](OTHER_MODULE_INT8_RETRY_20261020.md).

<!-- baseline-data-comparison-advice-20261020 -->
## Baseline dataset and online/offline comparison advice,20 October2026

At 2026-10-20T02:04:24+08:00, verified the completed audited noisy-data export:1024/256 all-outcome train/holdout episodes and714/180 successful imitation episodes from the two current noisy-policy corpora. Recommended this for initial pi0/pi0.5 and SmolVLA fine-tuning, with historical privileged collector ancestry disclosed and no test leakage. The prepared VLA state is14D versus the99/128 QAWM's42D; an additional input-matched WAM/adapter track is needed for method-level attribution. Distinguished fixed-data fitting from equal-additional-interaction curves, since the current QAWM's latest refinement/selector stages were offline. Checked InsertionWM's paper-level noisy6D pose observations and documented unverified numerical/code details. No models, adapters, datasets or training jobs changed. [Detailed recommendation and sources](BASELINE_DATA_AND_FAIR_COMPARISON_20261020.md).

<!-- standalone-latency-no-isaac-confirmation-20261020 -->
## 20 October — simulator-free inference timing clarified

The user clarified that latency-only measurements should load one model and use prerecorded inputs, with Isaac Sim stopped. The six recorded standalone profiles already follow this setup and remain valid; no additional SR episodes or duplicate latency campaign is needed. Batch1 is the primary single-robot timing; encoder/native MPC and applicable initial selector are included. SR-rollout timing remains a separate diagnostic because the simulator shares GPU resources. Current SR/ablation jobs and queued training are unchanged. [Benchmark requirements](EVALUATION_METRICS_REQUIREMENTS.md), [measured standalone results](SERIAL_LATENCY_RESULTS_20261020.md).

<!-- oct20-continue-progress-audit-20261020 -->
## Continued sequential campaign: partial fresh SR and output audit,20 October2026

At 2026-10-20T02:17:14.052302+08:00, completed 4/11 frozen development packages: FP32_high 44/64 (68.75%); INT8_high 47/64 (73.44%); INT8_low 45/64 (70.31%); INT8_selector 48/64 (75.00%). All completed cases passed effective-input/stationary-socket checks and recorded100 synchronized finite timings, parameters and zero failed calls. CPU audit checked171 frozen source hashes and nonoverlapping GPU stages. Primary standalone latency completed before any simulator evaluation; no benchmark or training was added while SR work runs. These64-context results remain exploratory, separate from the previous99/128 panel. Current ablations continue; stronger-anchor prior training and corrected reward/prior INT8 remain queued. [Detailed progress/audit](SERIAL_ABLATION_PROGRESS_AUDIT_20261020.md).

<!-- oct20-ablation128:start -->

## User-requested128-context ablation extension,20 October2026

Status **complete**; 11/11 added64-context cases. Reuse the original64 plus64 fresh paired contexts for all11 locked packages (704 new episodes). Wait behind all three existing campaigns and the shared GPU lease; existing jobs, checkpoints and protocols remain unchanged. No fitting or outcome-dependent model selection; preserve noisy inputs, stationary socket audits and inference/parameter sidecars. This extension was requested after partial first-panel outcomes and remains exploratory. FP32_high: 88/128; INT8_high: 95/128; INT8_low: 88/128; INT8_selector: 97/128; PTQ: 94/128; QAT_20261122: 76/128; selector_no_cost: 84/128; rollout: 84/128; ranking: 88/128; latent_only: 95/128; state_only: 85/128. [Plan/live results](ABLATION_128_EXTENSION_20261020.md).

<!-- oct20-ablation128:end -->

<!-- conference-fair-corpus-protocol-20261020 -->
## Conference comparison: full task-data access and controlled noisy corpus,20 October2026

At 2026-10-20T02:22:50+08:00, wrote the requested [fair dataset/model comparison protocol](CONFERENCE_FAIR_COMPARISON_PROTOCOL_20261020.md). Manifest accounting finds5312 historical learner episodes (including the original3456, not added twice),512 noisy-WAM train,512 compression train and384 paired selector train:6720 recoverable training entries,3357 successful candidates before any new audit exclusions. The complete recent noisy pool A+B+C is1408 train/384 holdout, with990/271 successful episodes; existing714/180 imitation export covers A+B only. The protocol separates comparison against the pretrained historical99/128 package from controlled shared downstream-data/input arms, preserves privileged ancestry and historical split disclosures, uses SR, and specifies fresh paired evaluation plus standalone sequential inference/parameter/resource reporting. Counts are manifest/label accounting, not a completed new export audit. No training, active source guard, existing dataset or running process changed.

<!-- oct20-other-module-and-next-sr-check -->
## Other-module INT8 queue verified and next SR diagnosis,20 October2026

At 2026-10-20T02:25:07.412167+08:00, verified corrected reward/prior INT8 queue alive (watchdog65383/coordinator65384), waiting behind ablations and stronger-anchor training. The first conversion attempted both modules but failed all-matrix INT8 verification; no reward/prior INT8 SR result is claimed. No duplicate GPU job launched. CPU-only development audit found median final axial/lateral errors53.16/7.70µm for20 FP32 failures and53.08/8.15µm for16 INT8-selector failures, versus2.74/1.15µm and2.63/1.17µm in successful groups. Exact geometry is diagnostic only; all inspected episodes remain excluded from training. Recommend queued conservative prior fitting first, then new own-policy data/full-WAM updates and a matched recovery-reset curriculum. These latter experiments are proposed, not newly queued here. [Status, evidence and concrete next experiments](SR_IMPROVEMENT_NEXT_EXPERIMENTS_20261020.md).

<!-- detailed-training-methods-20261020 -->
## Detailed conference-paper training methods,20 October2026

Created a source-verified methods/appendix document covering the99/128 package's initialization and inherited training, RGB/effective42D inputs, pose-noise/goal transformations, network dimensions, full-WAM/actor/TD losses, actual QAWM calibration/ranking/refinement, selector BCE/cost rule, optimizer settings, per-stage seeds/splits/selection, deployment hashes and SR evaluation. The report uses SR only in its results table as requested. Verified four artifact hashes, six completed-run scientific snapshots,46 local links and balanced math/code delimiters. Saved [audit evidence](../../runs/mini-int8-selector-methods-audit-20261020/evidence.json).

Clarifications from the actual source: compression LR is1e-5 despite inherited YAML3e-6; selector LR is3e-4; RGB ranking uses one recorded, seven prior and eight uniform candidate sequences and the first64 eligible pairs; the six-value Mini action interface executes XYZ/yaw and preserves reset tilt. The deployed dynamics and selector checkpoints each contain250 updates, from longer completed fits. Current teacher/input assumptions and historical privileged encoder/assisted ancestry remain explicit. No training, simulator evaluation or model inference launched. [Detailed training methods](INT8_SELECTOR_DETAILED_TRAINING_METHODS_20261020.md).

<!-- insertionwm-positioning-20261020 -->
## InsertionWM comparison and contribution positioning,20 October2026

Reviewed the primary InsertionWM paper and the completed local SR/resource artifacts. Current additions are planning-aware INT8 dynamics, learned episode-level budget allocation and shared deployment. Local paired rollout p50 speedups are1.92×/1.78× versus our FP32 high baseline; separate fixed-observation profiles show42.9% lower batch64 GPU usage and335.4MiB higher host RSS. These are not direct measurements against InsertionWM. The99/128 SR remains exploratory; the paper's multi-assembly results and our single-assembly pilot are not interchangeable. [Comparison, supported claims and proposed controls](COMPARISON_WITH_INSERTIONWM_20261020.md). No experiment launched.

<!-- oct20-triple-int8-v3:start -->

## Joint three-module INT8 experiment,20 October2026

Status **complete**. Versioned missing-json export repair plus the requested INT8 dynamics+reward+action-prior combination, with original and transferred-selector controls. Up to6 qualified packages×128 fresh episodes; isolated simulator-free latency/host/GPU memory and per-evaluation parameter/timing records. Previous failed exports preserved. [Protocol/live results](TRIPLE_INT8_AND_RECOVERY_STATUS_20261020.md). INT8_high: 91/128; INT8_selector: 95/128; INT8_dynamics_prior: 98/128.

<!-- oct20-triple-int8-v3:end -->

<!-- oct20-triple-int8-v4:start -->

## Joint three-module INT8 experiment,20 October2026

Status **complete**. Versioned FP32 auxiliary-operation fidelity pilot plus the requested INT8 dynamics+reward+action-prior combination, with original and transferred-selector controls. Up to6 qualified packages×128 fresh episodes; isolated simulator-free latency/host/GPU memory and per-evaluation parameter/timing records. Previous failed exports preserved. [Protocol/live results](TRIPLE_INT8_FP32_AUXILIARY_OPS_20261020.md). INT8_high: 100/128; INT8_selector: 89/128; INT8_dynamics_prior: 96/128.

<!-- oct20-triple-int8-v4:end -->

<!-- oct20-learned-recovery-pilot:start -->

## Learned recovery-proposal architecture pilot,20 October2026

Status **complete**, 4/4 fits. Current-only versus two-observation history mixture proposal heads, two fitting seeds,1500 head-only updates each. Always-present32 learned3-action proposals replace random samples under unchanged native K/H/I and scoring; no coded recovery controller/trigger or new GT supervision. Existing train/holdout successful learned-policy prefixes only; fresh128 SR tests per admitted package, plus isolated latency/parameters/memory. Wait behind INT8 jobs and the shared GPU lease. Historical ancestry disclosed. [Architecture, data, protocol and live results](LEARNED_RECOVERY_PROPOSAL_PILOT_20261020.md). FP32_high: 93/128; INT8_high: 95/128; recovery_current_20262211: 86/128; recovery_current_20262212: 89/128; recovery_history_20262211: 92/128; recovery_history_20262212: 94/128; INT8_recovery_history: 98/128.

<!-- oct20-learned-recovery-pilot:end -->

<!-- oct20-final128-and-new-recovery-admission -->
## Completed128 ablations and admitted module/recovery jobs,20 October2026

At2026-10-20T08:05:07.517798+08:00, the128-context screen is complete: FP32_high 88/128; INT8_high 95/128; INT8_low 88/128; INT8_selector 97/128; PTQ 94/128; QAT_20261122 76/128; selector_no_cost 84/128; rollout 84/128; ranking 88/128; latent_only 95/128; state_only 85/128. INT8-selector versus FP32 paired p=.16276; this remains exploratory and does not replace the previous99/128 panel. Stronger-anchor prior seeds43/64 and44/64 matched/no gain against44/64; no confirmation or promotion.

The corrected module export initially failed due to a missing json import. A versioned repair now qualifies prior INT8 (3 matrices; compiled/fake max0.03344), while reward max0.12466 fails the unchanged0.05 guard despite3 INT8 matrices. The active module comparison continues; a separately queued FP32 auxiliary-operation variant retains INT8 matrices and unchanged guards, and adds dynamics+reward+prior and selector-transfer packages only if both modules qualify.

The learned recovery-proposal job is queued behind these module experiments. Two architectures/two fitting seeds,1500 head-only updates each, unchanged native WAM and32 candidate slots per iteration. It trains on17,784 permitted successful-prefix training windows with4,633 separate holdout windows; no inspected development episodes, privileged targets or coded recovery actions. Seven CPU checks passed, including native/disabled-bank parity, GT-field exclusion and full7,511,806 parameter accounting. Actual-corpus CPU gradient/ordering qualification passed. New jobs and previous sources are intact; all evaluated packages get128 fresh episodes and separate standalone inference resources. [Joint INT8 status](TRIPLE_INT8_AND_RECOVERY_STATUS_20261020.md), [FP32 auxiliary retry](TRIPLE_INT8_FP32_AUXILIARY_OPS_20261020.md), [recovery plan/live results](LEARNED_RECOVERY_PROPOSAL_PILOT_20261020.md).


<!-- baseline-recommendations-literature-20261020:start -->
## Baseline recommendation and literature evidence map, 20 October 2026

[Certain] Documentation-only addition: [baseline recommendations and reference cases](BASELINE_RECOMMENDATIONS_WITH_REFERENCES_20261020.md). Records proposed deployment baselines, candidate corpus views, QAWM mechanism controls, and six primary-source reference cases with exact section/figure/table locations and evidence limits. Distinguishes published precedent from project-specific recommendations; preserves historical training/input disclosures and the current conference SR presentation. No training, evaluation, dataset export, adapter change, or job action was launched by this documentation task. Next decision: choose the comparison claim and versioned corpus before separately bounded execution.
<!-- baseline-recommendations-literature-20261020:end -->

<!-- ablation-assessment-and-recovery-status-20261020 -->
## Ablation evidence review and recovery progress,20 October2026

Checked2026-10-20T09:26:23.506811+08:00. The eleven-arm128 panel is a pilot: QAWM95/128 versus PTQ94/128 (paired p=1.0) and ordinary QAT76/128 (unadjusted p=.01097); selector97/128 versus fixed-high95/128 (p=.8601). Verified identical package/configuration identities across four disjoint panels: selector380/512 (74.22%) versus fixed-high379/512 (74.02%), +1/512, paired p=1.0. This post-hoc aggregate does not support a robust selector SR gain. Across the two module panels, dynamics+prior194/256 versus dynamics-only191/256; reward still fails the0.05 fidelity gate. The auxiliary-flag retry produced byte-identical engines, so it is repeat evaluation rather than a distinct precision ablation.

All4 recovery fits completed1500 updates, all selected750; current128-context SR evaluation continues. Initial64-context current heads41/64 and42/64 and first history head43/64 compare to45/64 FP32 reference. Proposal traces verify32 slots but about1.2% elite mass and1–1.5% action matches. No new training/evaluation launched, no active source changed or model promoted. [Full assessment, snapshots and paper gaps](ABLATION_ASSESSMENT_20261020.md).

<!-- sr-panel-active-parameters-clarified-20261020 -->
## SR panel identities and quantization resource columns,20 October2026

At2026-10-20T09:49:04.039634+08:00, verified identical INT8-selector model descriptor/configuration and checkpoint/selector hashes: original99/128 (77.34%), later97/128 (75.78%), different fresh reset groups and sensor errors. Neither panel overwrites the other. Added comparison requirements for standalone ms, total logical/unique-executed initial and steady parameters, INT8 matrix weights, resident parameters, host/GPU memory and repeated search work. Existing batch1 p50/p95 ms are FP32 high36.39/50.14, INT8 high37.69/50.39 and INT8-selector15.44/16.77 (low on the repeated observation). All use7,399,018 steady unique weights; selector adds35,778 initially. Updated stale architecture text that had still described SR as pending. A matched24-process/batch1 latency-only sweep is prepared behind recovery, without new SR episodes or source edits to active workers. [Clarification and measured comparison](SR_PANEL_AND_PARAMETER_CLARIFICATION_20261020.md).

<!-- oct20-quant-latency-active-parameters:start -->

## Matched quantization latency and executed-parameter comparison,20 October2026

Status **complete**; 24/24 standalone batch1 profiles. Two fresh processes per12 frozen packages, no Isaac Sim or SR episodes; wait behind recovery and the shared GPU lease. Compare inference ms, first/steady unique executed weights, INT8 matrix weights, resident parameters, host/GPU memory and search work. No weight deactivation is implied by lower K/I or INT8. [Protocol/live comparison](QUANTIZATION_LATENCY_ACTIVE_PARAMETERS_20261020.md).

<!-- oct20-quant-latency-active-parameters:end -->


<!-- four-way-fair-latency-protocol-20261020 -->
## Four-way comparison and representative inference protocol, 20 October 2026

At 2026-10-20T10:07:53+08:00, verified the historical common four-arm panel: FP32 high 91/128, INT8 high 93/128, FP32-selector 93/128, INT8-selector 99/128. Preserved its measured batch-1 resources as a single-observation pilot; INT8-selector selected low and INT8 deployment used more total memory than FP32. Wrote a proposed common-sequence full-planner benchmark: batch 1, no Isaac Sim, isolated fresh processes, warm-up, synchronized timing, at least three repetitions, initial/steady ms and budget fractions, with separate RAM/VRAM profiling. Recorded selector-fitting and refined-weight/backend confounds for causal claims. Recovery completed and the existing frozen latency sweep is profiling; no jobs or guarded sources were changed and no new GPU job was launched. [Protocol and historical table](FOUR_WAY_COMPARISON_AND_FAIR_LATENCY_20261020.md).

<!-- four-way-replay-actual-20261020:start -->

## Four saved packages: representative latency/resources and fresh paired SR,20 October2026

Status **complete**; 12/12 simulator-free latency profiles, 4/4 separate memory profiles and 8/8 fresh SR cases. Same16 complete sequences across FP32/INT8/FP32-selector/INT8-selector,3 process repetitions; no resource sampler during latency. Fresh128 episodes/package; no model training or replacement. No exact socket pose/goal/controller assistance; historical supervision, exact robot telemetry, ideal servo and backend/fitting differences disclosed. [Live comparison](FOUR_WAY_REPLAY_RESULTS_20261020.md).

<!-- four-way-replay-actual-20261020:end -->

<!-- four-way-replay-completed-assessment-20261020:start -->

## Completed four-way SR, representative latency and memory results,20 October2026

Finished14:40:56 Shanghai; verified at 2026-10-20T14:47:08+08:00. All12 latency processes (19,200 calls),4 separate memory profiles and8 fresh SR cases (512 episodes) completed with frozen-source, input/socket/controller/metric checks passing. GPU idle at status check.

| Model | Fresh SR | Mean / p95 ms | Warm host / GPU MiB |
|---|---:|---:|---:|
| FP32_high | 91/128 (71.09%) | 25.68 / 32.23 | 1376.7 / 1062.9 |
| INT8_high | 100/128 (78.12%) | 25.50 / 28.82 | 1613.8 / 1206.9 |
| FP_selector | 89/128 (69.53%) | 17.61 / 28.34 | 1450.0 / 1062.9 |
| INT8_selector | 94/128 (73.44%) | 16.48 / 26.42 | 1693.8 / 1206.9 |

INT8 fixed-high has highest panel SR; INT8-selector has lowest mean latency (35.84% less than FP32). INT8 alone gives essentially no mean speedup and increases total warmed host/GPU memory. Paired unadjusted SR tests: INT8 versus FP32 p=.1360; INT8-selector versus INT8 fixed-high p=.3269. This pilot does not establish robust SR gains. Original99/128 remains a separate historical panel. No training, model replacement or further job was launched. [Full results and completion audit](FOUR_WAY_REPLAY_RESULTS_20261020.md).

<!-- four-way-replay-completed-assessment-20261020:end -->

<!-- four-way-int8-memory-explanation-20261020:start -->

## INT8 memory explanation from measured load/warm stages,20 October2026

Only789,504 dynamics matrix weights are quantized (ideal saving2.259MiB). Fixed-high INT8 adds215.8MiB host RSS at load,237.1MiB warmed host RSS and144MiB total device memory, while warmed PyTorch allocated memory decreases2.02MiB. The hybrid PyTorch/TensorRT runtime and external allocations outweigh the small weight saving; exact backend suballocations remain unmeasured. Existing sharing removes unused float dynamics and uses one engine. A32,768-row engine profile may add avoidable batch1 context cost, but narrower-profile savings are not tested. No new training/profile run or guarded source edit. [Explanation and measured breakdown](FOUR_WAY_REPLAY_RESULTS_20261020.md).

<!-- four-way-int8-memory-explanation-20261020:end -->

<!-- recovery-completed-review-next-plan-20261020:start -->

## Recovery experiment audit and staged model-improvement plan,20 October2026

Checked 2026-10-20T15:06:12+08:00. Four learned proposal fits completed1,500 updates each (6,000 head steps;0 WAM steps), selecting750 by holdout. Same-panel SR: FP32 native93/128; INT8 native95/128; current heads86/128 and89/128; history heads92/128 and94/128; INT8 history98/128. INT8 history rescues13 and loses10 versus INT8 native, net+3, unadjusted exact p=.6776. All14 cases and full traces audited. Proposal elite mass is0.994–1.187%, with1.070–1.227% exact executed-action matches; useful proposal quality versus scorer error is unresolved. No new recovery data was collected in that pilot. Wrote a proposed plan for512/128 new learned-policy attempts, old/mixed head and native-prior controls with3 fitting seeds, then conditional history/gate/outcome-scoring experiments and fresh confirmation. No new GPU job or source edits. [Results and concrete plan](RECOVERY_RESULTS_AND_NEXT_EXPERIMENTS_20261020.md).

<!-- recovery-completed-review-next-plan-20261020:end -->

<!-- four-way-fresh1024-20261020:start -->

## Four-package expanded evaluation: user-stopped20 October2026

User explicitly stopped at 2026-10-20T19:19:39+08:00, after 53/64 accepted cases (3392 episodes). There are 13 complete paired reset groups: FP32_high: 610/832; INT8_high: 612/832; FP_selector: 597/832; INT8_selector: 604/832. Original1,024/model confirmation incomplete; no final fixed-sample inference or automatic promotion. All completed data/checkpoints/sources and unfinished-case files preserved. Queue dependency released after owned-process cleanup. [Results and stop amendment](FOUR_WAY_1024_CONFIRMATION_20261020.md).

<!-- four-way-fresh1024-20261020:end -->

<!-- quantization-review-next-plan-20261020:start -->

## Quantization results beyond the main four models and next experiments,20 October2026

Checked 2026-10-20T15:28:38+08:00. Verified19 October FP16/PTQ/FP-refinement/QAT/QAWM controls and6 completed500-step dynamics fits (3,000 updates), plus20 October rollout/ranking500-step fits. The paired128 ablation gives QAWM95, PTQ94, QAT76, rollout84 and ranking88; QAWM versus PTQ p=1.0, versus ordinary QAT unadjusted p=.01097. Prior INT8 qualifies and scores194/256 versus191/256 dynamics-only across two panels (p=.7493), with no demonstrated speed/memory gain. Reward compiled/fake error.12466 fails.05 despite3 INT8 GEMMs; all-three has no SR. The auxiliary-flag retry generated identical engines. Wrote a staged plan for same-backend/narrow-profile resources,3-seed fitting controls, candidate calibration, gap/elite losses and gated module expansion. Active1,024-context main-four evaluation remains untouched; no new GPU job or source edit. [Results and proposed experiments](QUANTIZATION_RESULTS_AND_NEXT_EXPERIMENTS_20261020.md).

<!-- quantization-review-next-plan-20261020:end -->

<!-- followup-quantization-20261020:start -->

## Quantization follow-up: queued recovery/data and quantization studies,20 October2026

Status **complete**; 4 fit records, 63 profiles, 0 newly collected episodes; 1408 completed development episodes. Current four-model evaluation remains unchanged. [Protocol and live results](RECOVERY_QUANTIZATION_FOLLOWUP_20261020.md).

<!-- followup-quantization-20261020:end -->

<!-- followup-recovery-20261020:start -->

## Recovery follow-up: queued recovery/data and quantization studies,20 October2026

Status **complete**; 9 fit records, 28 profiles, 640 newly collected episodes; 896 completed development episodes. Current four-model evaluation remains unchanged. [Protocol and live results](RECOVERY_QUANTIZATION_FOLLOWUP_20261020.md).

<!-- followup-recovery-20261020:end -->

<!-- four-way-user-stop-reprioritize-20261020:start -->

## User prioritizes quantization and recovery,20 October2026

At 2026-10-20T19:20:07+08:00, user requested stopping the four-model evaluation for now and proceeding with the rest. Stopped only the owned four-model process tree; GPU reached idle. Quantization remains next, recovery depends on quantization. No training/test groups or frozen model parameters changed. [Follow-up live progress](RECOVERY_QUANTIZATION_FOLLOWUP_20261020.md).

<!-- four-way-user-stop-reprioritize-20261020:end -->

<!-- selector-precision-budget9-20261020:start -->

## Precision / three-budget / joint selectors,20 October2026

Status **complete**; 72/72 collection cases, 28/28 evaluation cases, 13500/13,500 selector updates. Three requested families (FP32/FP16/INT8 at fixed high, INT8 low/medium/high, joint9-way); three fitting seeds/family, common learned dynamics weights, no WAM updates. Nine named table rows reuse5 unique fixed controls plus9 selector checkpoints;128 episodes/checkpoint. Queued after quantization and recovery. New paired384/128 train/holdout contexts and128 fresh test contexts/model; all inference/resource/parameter measurements saved. [Protocol and live results](SELECTOR_PRECISION_BUDGET9_20261020.md).

<!-- selector-precision-budget9-20261020:end -->

<!-- selector-comparison-revision2-20261020:start -->

## User-defined nine-row comparison:128 episodes/checkpoint,20 October2026

Queued protocol revised before any GPU admission at 2026-10-20T19:38:54+08:00. Budget controls are INT8 high/medium/low; precision controls are high-budget INT8/FP16/FP32. INT8-high is shared by rows1/4. Three selector families each retain three fitting seeds;128 common fresh episodes per checkpoint,14 unique checkpoints/1,792 evaluation episodes. Removed the extra binary selector and four unrequested fixed configurations from fresh SR evaluation; all9 static configurations remain in training-label acquisition. Training collection stays4,608 episodes; full job cap6,400 physical episodes/13,500 selector updates. Revision1 protocol/sources preserved; current quantization/recovery jobs untouched. [Comparison protocol](SELECTOR_PRECISION_BUDGET9_20261020.md).

<!-- selector-comparison-revision2-20261020:end -->

<!-- post-four-model-status-review-20261020:start -->

## Experiment inventory since four-model evaluation,20 October2026

Checked 2026-10-20T19:49:51+08:00. Expanded four-way remains user-stopped with832 paired contexts/model: FP32 610, INT8 612, FP-selector597, INT8-selector604. Three new seed20261125 dynamics fits completed500 updates each; selected holdout scores FP-refine0.70055, QAT0.70056, QAWM0.74034 are not SR. Four precision/profile engine exports passed numerical qualification; 25/64 new profiles completed, no new physical SR case. Recovery and all three new selector families remain queued with zero new fitting/evaluation results. [Dated results inventory](EXPERIMENT_STATUS_SINCE_FOUR_MODEL_20261020.md).

<!-- post-four-model-status-review-20261020:end -->

<!-- evaluation-protocol-128-and-latency-20261020 -->
## Evaluation documentation: 128 SR trials and conference efficiency priorities, 20 October 2026

At 2026-10-20T19:58:33+08:00, user requested updating the evaluation guides to 128 episodes per model and documenting every latency method with paper priorities. Replaced [EVALUATION.md](EVALUATION.md) with the current noisy-pose/estimated-goal, original-detector SR protocol: two paired 64-clone groups per frozen checkpoint,100 decisions, zero updates, separate case/seed accounting and preserved historical panels. Added [the comprehensive efficiency protocol](LATENCY_MEMORY_PARAMETER_PROTOCOL_20261020.md): primary simulator-free representative batch 1 full-policy timing; separate memory and logical/executed/resident inventories; first/steady/selector/cold/chunk definitions; secondary host/service, batch 64, SR-rollout and component measurements. Prioritizes the completed 16×100-call/three-process four-way benchmark over older repeated-observation/sampler-enabled pilots. Follow-up 10-warmup and prior 50-warmup protocols remain separate. Updated related current guides and linked historical studies without rewriting frozen measured outputs. Active source-guard files, processes and queues are untouched; no new evaluation/profile/training launched. Backups/checks are in runs/mini-evaluation-docs-update-20261020.

<!-- current-best-model-training-guide-20261020:start -->

## Current QAWM reference: source-verified training guide, 20 October 2026

Documentation-only update at 2026-10-20T21:22:47+08:00. Added [the current model training recipe](BEST_MODEL_TRAINING_20261020.md) and a current-guide pointer in TRAINING.md. Records full-size/depth/RGB ancestry, inherited privileged encoder supervision, separate 512/128 full-WAM and compression datasets, Stage 1 seed20261101 selected3000, QAWM seed20261122 selected250 of500 completed, and optional selector seed20261212 selected250 of1500 completed. Rechecked SHA256 for the baseline, selected dynamics, compiled engine and selector. Distinguishes the fixed-high SR reference (612/832) from the faster selector (604/832) on the common user-stopped panel, the completed100/128 versus94/128 panel, and original99/128. No universal SR winner, new checkpoint selection, promotion, source change, GPU work or queue change is claimed. Next use: reproduce only from a new frozen protocol/output directory under the noisy-input boundary and current128-episode evaluation guide.

<!-- current-best-model-training-guide-20261020:end -->

<!-- post-four-model-latest-results-20261020:start -->

## Latest results from the original four-model pilot onward,20 October2026

Checked 2026-10-20T21:27:42+08:00. Refreshed [the complete experiment/results inventory](EXPERIMENT_STATUS_SINCE_FOUR_MODEL_20261020.md): original99/128 selector pilot, later94/128 repeat, user-stopped604/832 common selector expansion versus612/832 INT8-high remain distinct. Re-recorded completed loss ablations, dynamics+prior194/256 versus191/256 and learned INT8-history98/128 versus95/128, all exploratory. New three-seed compression study has10/22 completed SR cases (640/1,408 episodes), activeQAWM_20261125;48/48 timing and15/16 memory profiles complete. Q0 narrow INT8 warmGPU1066.9MiB versus PyTorchFP32 1062.9MiB, with no mean latency gain established; direct wide/narrow memory comparison remains unavailable because the wide-INT8 memory worker hit a file-read EIO. Recovery follow-up and precision/search/joint selectors remain queued with zero new fits. Prior snapshot archived; raw artifacts, source guards, running processes and queue order untouched. No new GPU work or model promotion.

<!-- post-four-model-latest-results-20261020:end -->

<!-- current-best-model-review-latest128-20261020 -->
## Current best-model review, 20 October 2026

Checked 2026-10-20T22:00:14+08:00. All three QAWM fitting seeds completed 128 episodes on the new compression panel: 20261121 90/128, existing 20261122 98/128, new 20261125 97/128; paired FP32 93/128. Keep existing fixed-high 20261122 as working SR reference and its high/low selector as the speed option, without claiming robust SR superiority or promoting a test-selected seed. Existing representative mean latency remains 25.50 ms fixed-high /16.48 ms selector, from a separate benchmark; its SR 100/128 /94/128, original selector99/128 and stopped paired612/832 /604/832 remain separate. [Current choices and evidence](CURRENT_BEST_MODELS_20261020.md). No GPU work, source changes, job interruption or queue changes.

<!-- quantization-three-seed-completed-recovery-active-20261020:start -->

## Three-seed quantization SR completed; recovery collection active,20 October2026

Checked 2026-10-20T22:33:12+08:00. Quantization finished22:19:12 (watchdog22:19:14,exit0):22 cases/1,408 episodes,128 per each11 frozen checkpoints; all completed case input/stationary-socket audits pass and evaluation optimizer updates are0. Same-panel FP32 93/128 (72.66%), PTQ97/128 (75.78%); FP-refinement seeds20261121/22/25 score86/82/84, ordinary QAT80/82/81, QAWM90/98/97. Mean SR across the three shared-foundation fitting seeds:65.63%,63.28%,74.22%, respectively; no independent384-trial pooling or reliable gain over PTQ claimed. Resource evidence remains48/48 timing and15/16 memory workers; wide-INT8 memory unavailable due filesystem readEIO. Recovery admitted22:19:25; 128/640 new learned-policy attempts completed, no new recovery fit or test SR yet. Precision/search/joint selectors remain queued behind recovery. No automatic model promotion or status-review GPU work. [Updated inventory](EXPERIMENT_STATUS_SINCE_FOUR_MODEL_20261020.md), [live studies](RECOVERY_QUANTIZATION_FOLLOWUP_20261020.md).

<!-- quantization-three-seed-completed-recovery-active-20261020:end -->

<!-- fixed-high-baseline-corpus-clarification-20261020 -->
## Baseline corpus clarified for fixed-high versus selector QAWM, 20 October 2026

Checked 2026-10-20T22:33:32+08:00. Recomputed original-manifest counts: fixed-high inherits H+A+B, 6,336 candidate task-training entries /3,081 successful entries; optional selector adds C, making H+A+B+C 6,720 /3,357. C is selector-only training, not a fixed-high WAM update. Existing audited export remains A+B, 1,024/256 all-outcome and 714/180 successful train/validation; not a complete lifetime training match. Added a prominent decision section to [the fair-comparison protocol](CONFERENCE_FAIR_COMPARISON_PROTOCOL_20261020.md): full-history access for comparison against saved pretrained systems; A+B+C 1,408/384 with new controlled arms for shared recent-data experiments; audit/exclusion, privileged ancestry and 42D/14D information differences remain explicit. No new dataset export, fitting, evaluation, source change, process interruption or queue change.

<!-- recovery-complete-latency-selector-active-20261021:start -->

## Recovery completed, SR/latency audit and selector profiling active,21 October2026

Checked 2026-10-21T01:15:02+08:00. Added [full latest SR/latency results](LATEST_RESULTS_SR_LATENCY_20261021.md), including all11 completed quantization checkpoints and7 recovery packages with batch1 mean/p50/p95/p99, RAM/VRAM and parameter counts. Recovery collected640 new attempts, completed9x1500 updates (9,000 head plus4,500 prior), and14 fresh SR cases/896 episodes. Native94/128; H-old seeds20262211/12/13 score93/97/95, mean74.22%; H-mixed98/91/92, mean73.18%. Native/head mean/p95 latency is24.32/24.80ms versus approximately25.58–26.07/26.23–26.74ms. All prior fits failed KL<=0.05 despite improved NLL, so no P-mixed SR/latency is claimed. All640 attempts satisfy the broad low-progress event; gate success is not verified jamming. Quantization remains completed (QAWM90/98/97, ordinary QAT80/82/81, PTQ97, native93 of128). Selector study admitted00:59:50 and is profiling static options; no new selector SR or fitting yet. Source guards, running processes and queue unchanged; no new status-review GPU work or promotion. Quantization/recovery panels remain separate.

<!-- recovery-complete-latency-selector-active-20261021:end -->

<!-- selector-nine-static-profiles-collection-active-20261021:start -->

## Nine precision/search static profiles complete; paired acquisition active,21 October2026

Checked 2026-10-21T02:11:44+08:00. Selector study completed27 standalone timing processes and9 separate memory processes: all9 fixed FP32/FP16/INT8 x low/medium/high options. Mean/p95ms: FP32 low10.98/12.27, medium18.00/18.91, high25.60/27.20; FP16 low10.90/11.43, medium17.89/19.06, high26.95/34.38; INT8 low10.87/13.38, medium17.66/19.38, high25.65/29.70. Same learned dynamics weights/backend; dynamics precision only,7,399,018 logical/unique executed core parameters. INT8-high warmGPU1206.9MiB versus FP32-high1196.9MiB, no INT8 total-memory benefit. Paired-label acquisition8/72 cases (512/4,608 complete trajectories); zero selector optimizer updates and zero fresh selector SR cases. Completed quantization/recovery outcomes are unchanged. Updated [latest SR/latency](LATEST_RESULTS_SR_LATENCY_20261021.md) and archived the previous snapshot. No source/worker/queue change, new GPU job or promotion.

<!-- selector-nine-static-profiles-collection-active-20261021:end -->

<!-- best-model-architecture-guide-20261021 -->
## Current best-model architecture documented, 21 October 2026

Checked 2026-10-21T02:14:55+08:00. Added [the current architecture guide](BEST_MODEL_ARCHITECTURE_20261021.md), with a simple RGB/noisy42 -> latent512 -> native learned-model MPC -> six-value translation/yaw action diagram and a detailed layer/parameter/INT8/planner/selector account. Verified the saved baseline configuration and core component counts on CPU (7,399,018 total), selector554->64->2 and35,778 weights, and all four artifact SHA256 values. Keeps fixed-high QAWM20261122 as working SR reference, optional selector as speed variant, completed recovery heads as separate candidates and the collecting precision/budget9 selectors outside the saved architecture. Latest98/128 and older100/128 versus94/128 selector panel remain separate, as do10/50-warmup benchmarks. Documents noisy position/orientation and consistent goals, supplied telemetry/servo, latent-only prediction and privileged historical ancestry. Linked the older architecture guide and doc index. No GPU job, source change, model promotion, training, evaluation, profiling or queue change. [Verification](../../runs/mini-best-model-architecture-doc-20261021/verification.json).

<!-- selector-provisional-top3-next-model-plan-20261021:start -->

## Selector SR underway: provisional completed128 ranking and next-model proposal,21 October2026

Checked 2026-10-21T08:12:49+08:00. Selector acquisition72/72 cases/4,608 trajectories and ninefits/13,500 selector Adam steps complete,0 WAM updates. Fresh evaluation19/28 cases/1216/1,792 episodes. Provisional ranking among completed128 checkpoints in this same panel: budget_selector_20265213 102/128; joint_selector_20265212 102/128; joint_selector_20265211 100/128. Partial precision-only55/64,53/64,55/64 remains separate from full128 results and paired against52/64 fixedINT8 in the first group. New selector standalone latency/memory is pending; batch64 simulator timings are not substituted. [Rankings and next model plan](TOP3_AND_NEXT_MODEL_PLAN_20261021.md) proposes a native-prior-only constrained fit (LR1e-6,KL weight1,500 steps x3 seeds, same KL<=0.05 gate,max512 fresh SR episodes), followed conditionally by train-only data expansion. Records broad recovery-event selectivity and prior-drift limitations. This is a plan only; no new training/queue/source change or promotion. Existing job continues.

<!-- selector-provisional-top3-next-model-plan-20261021:end -->

<!-- task-pretraining-random-origin-20261021 -->
## Task-pretrained foundation traced to local random initialization, 21 October 2026

Verified 2026-10-21T09:11:47+08:00. Initial OAVT config has no initial checkpoint; local online training used random weights, seed1,25,000 simulator decisions /22,400 updates. Selected D1 copies that local25k model then adapts20,000 decisions /18,000 updates, giving45,000 decisions in the selected lineage. The later+25k D1 run is a different checkpoint. Earlier full-size inputs contained exact socket orientation and simulator-derived goal; D1 mixed collection included coded assistance. Clarified in [TASK_PRETRAINING_LINEAGE_20261021.md](TASK_PRETRAINING_LINEAGE_20261021.md) and linked current architecture/training guides. A fully all-noisy rerun must restart the earliest learning stage; merely loading D1 does not remove its history. This provenance audit starts no GPU job and changes no model, data source or queue.

<!-- all-noisy-random-retrain-20261021:start -->

## All-noisy random-weight RGB WAM retraining,21 October2026

Status **stopped_by_user**. Data: complete, 6976/6976 source episodes; active fit stopped_by_user 4100/5000. Every exported socket position/orientation and goal uses the same noisy estimate. New model random/fresh; historical richer-input collector ancestry is disclosed, and direct scripted/assisted demonstrations are excluded. Existing best remains unchanged. [Plan, complete training paths and results](ALL_NOISY_RETRAINING_20261021.md).

<!-- all-noisy-random-retrain-20261021:end -->

<!-- selector-complete-full-SR-missing-primary-profiles-20261021:start -->

## Completed selector full SR results and profiling integrity-gap audit,21 October2026

Checked 2026-10-21T09:35:35+08:00; SR completed08:49:35,watchdog exited0 at08:49:38. Acquisition72cases/4,608 trajectories; fitting13,500 selector steps,0 WAM steps; final28cases/1,792 episodes,128 each14 checkpoints. Fixed controls:INT8-high105,medium101,low93,FP16-high101,FP32-high99. Precision seeds20265211/12/13 score108/105/109 (mean83.85%,SD1.63pp); budget105/97/102 (79.17%,3.16pp); joint100/102/94 (77.08%,3.25pp). Precision13 is highest observed109/128; no promotion or robust two-group superiority claim. All100 stored collection/evaluation cases pass input/socket/zero-update/100-inference-call audits; all231 active guards match. Static27timing+9memory profiles complete. All36 new-selector standalone attempts failed the original-protocol stale locked-models.json hash, while SR used the updated active hash. Missing primary selector latency/RAM/VRAM is unavailable, not0; batch64 simulator timing is secondary. [Full tables and manifest diagnosis](FULL_SELECTOR_RESULTS_20261021.md). Prior pending-profile wording is corrected; earlier raw failures/panels preserved. Processes exited and GPU idle at review; no new profiling/training job or code change in this report. Next required efficiency work is a verified post-fit-manifest isolated profiling-only run.

<!-- selector-complete-full-SR-missing-primary-profiles-20261021:end -->

<!-- all-noisy-workflow-clarification-20261021:start -->

## All-noisy workflow comparison clarification,21 October2026

The running all-noisy job is a random-initialized offline replay baseline, not an orientation-noise-only rerun of the historical best workflow. It omits earlier online/depth, anchored Q/prior and privileged encoder-distillation stages, mixes data differently and changes optimizer settings. Existing best inference already uses noisy socket orientation. Do not attribute future SR differences solely to orientation noise. [Explicit stage-by-stage differences](ALL_NOISY_VS_BEST_WORKFLOW_20261021.md). Frozen running sources/protocols were not changed; no additional job was launched.

<!-- all-noisy-workflow-clarification-20261021:end -->

<!-- chronological-pilot-to-final-selector-results-20261021:start -->

## Chronological results inventory from original four-model pilot through selector completion,21 October2026

Checked 2026-10-21T09:52:15+08:00. Rebuilt [the full pilot-to-current timeline](EXPERIMENT_STATUS_SINCE_FOUR_MODEL_20261020.md) using original/repeat/ablation raw panels, stopped expansion record, completed three-seed quantization/recovery outcomes and all14 final selector rows. Original INT8+binary-selector99/128, repeat94/128 and stopped604/832 remain separate. Latest precision selectors108/105/109 of128, mean83.85%; budget105/97/102,79.17%; joint100/102/94,77.08%; staticINT8-high105/128. Final standalone selector latency/memory remains unavailable due36 stale-manifest-check failures, while static costs and secondary batch64 traces are preserved. Completed studies exited; GPU idle; no new SR since08:49 completion. Prior snapshot archived, past protocols unchanged, no code/job/promotion. The native-prior proposal remains unlaunched.

<!-- chronological-pilot-to-final-selector-results-20261021:end -->

<!-- rgbd-qawm-guide-20261021:start -->

## RGB-D QAWM input and training clarification,21 October2026

Verified that the earlier visual ancestor used depth + state and the saved QAWM uses RGB + state. Documented a separate RGB-D adaptation route and an all-noisy staged retraining route. Encoder supports four-channel RGB-D, but replay/runtime/efficiency/profiling paths require modality-aware extensions. The current noisy export omits depth; six read-only source samples contain paired RGB/depth and timestamps, not a complete RGB-D audit. No new RGB-D fit or GPU job was launched; the existing RGB training remains unchanged. [Guide and data requirements](RGBD_QAWM_TRAINING_GUIDE_20261021.md).

<!-- rgbd-qawm-guide-20261021:end -->

<!-- rgb-state-lineage-target-20261021:start -->

## Confirmed RGB/state QAWM target and depth ancestry,21 October2026

User confirmed following the trained RGB + state QAWM. Its RGB foundation transfers nonvisual weights/Q scale from the locally trained depth + state source a100-plus500.pt (62e794ec...), while resetting the whole visual CNN and using fresh optimizers. Final inference does not consume depth. A matched all-noisy rerun requires recreating the early depth/state stages under noisy sensing before this transfer, with explicit replacements for historical assistance/privileged teaching. Existing random-RGB baseline remains a separate experiment; no new GPU job launched. [Confirmed target and workflow](ALL_NOISY_VS_BEST_WORKFLOW_20261021.md).

<!-- rgb-state-lineage-target-20261021:end -->

<!-- all-noisy-user-stop-20261021:start -->

## User stopped random-RGB retraining; historical QAWM pipeline listed,21 October2026

Stopped at 2026-10-21T10:03:34.852807+08:00; watchdog19846,coordinator19847,worker20032 all exited with PID+creation-time ownership checks. Last reported foundation step4100/5000 is a lower bound; no exact termination optimizer dump. Preserved initialization and+1000/+3000 checkpoints, optimizer sidecars, and all6,976 noisy exports. No continuation, compression, selector or fresh evaluation was reached in this run; no automatic restart and existing trained QAWM unchanged. [Stop evidence](../../runs/mini-all-noisy-retrain-20261021/user-stop-report.json). [Complete historical trained-model pipeline](TRAINED_QAWM_PIPELINE_20261021.md).

<!-- all-noisy-user-stop-20261021:end -->

<!-- rgb-state-from-first-stage-plan-20261021:start -->

## RGB + noisy state from the first training stage: proposed pipeline,21 October2026

User clarified RGB + state from the beginning. Documented replacing early depth task/adaptation stages with RGB stages and fresh random tensors, preserving substantive WAM learning before Q/prior repair, QAWM and selector. Distinguished input/weight ancestry from acquisition history: the existing6,336/640 export is RGB/noisy-state but includes depth/richer-input collectors. Strict all-RGB acquisition needs new native RGB-policy data and a physically valid training reset curriculum; the old640-random-failure recipe is not repeated. The previous run remains stopped; no new training was launched. [Detailed proposed plan](RGB_STATE_FROM_START_TRAINING_PLAN_20261021.md).

<!-- rgb-state-from-first-stage-plan-20261021:end -->

<!-- mini-only-rgb-plan-20261021:start -->

## Updated Mini-only random RGB/state training plan,21 October2026

User requested starting directly in Mini and allowing more updates, then asked for the updated plan. Proposed fresh own-policy acquisition and an axial+lateral training reset curriculum,30k foundation model/prior updates with conditional extension to60k, followed by Q/prior500, prior-likelihood3000, full-WAM3000, QAWM500 and selector1500 per fit. Floating competence must precede compression. Strict RGB/noisy-state inputs and no historical weights/collector data in the main proposed run. New reset profiles require physical qualification.8h active/24h queue cap proposed; no training or collection launched and the earlier run remains stopped. [Updated detailed plan](MINI_RGB_STATE_FROM_SCRATCH_PLAN_20261021.md).

<!-- mini-only-rgb-plan-20261021:end -->

<!-- common-D-offline-to-online-plan-20261021:start -->

## Shared-D offline initialization followed by online adaptation: proposed plan,21 October2026

User requested common dataset D for offline/online models, followed by offline-to-online adaptation and similar data/update budgets. Proposed audited D-v1:6,336 train/640 validation; successful imitation views3,081/363. All models30k offline algorithm steps; online arms another30k over8 rounds with2,048 new training/256 validation episodes. Add D-only60k compute controls and baselines receiving the exact DeltaD snapshots. QAWM uses random RGB/state weights directly in Mini; no depth/full-size tensor initialization. Auxiliary QAWM500 dynamics updates and selector1,500 updates/512 acquisition episodes are explicitly separate; selector collection prevents a pure-D-only label unless its data budget is accounted for. No new fitting/collection/evaluation launched; existing pilot remains stopped. [Full plan](COMMON_D_OFFLINE_TO_ONLINE_QAWM_PLAN_20261021.md).

<!-- common-D-offline-to-online-plan-20261021:end -->

<!-- fresh-rgb-common-D-collection-plan-20261021:start -->

## Fresh RGB/state task pretraining and shared-D collection plan,21 October2026

User requested success/failure membership, verified data amount and RGB/state task pretraining from the beginning. Rechecked historical export:6,336 train=3,081 successful+3,255 failed;640 validation=363+277. Its depth/richer-input collectors remain historical, not fresh RGB-only acquisition. Proposed fresh D:6,400 train/768 nominal validation; preserve all outcomes, publish successful-prefix BC views and a strict common-prefix WAM control. Proposed collector30k task-pretraining steps with1,792 eligible training acquisitions, then4,608 bulk acquisitions;70/20/10 nominal/intermediate/near train mixture and physical qualification required. Collector weights are archived before fresh comparison-QAWM initialization; generation cost is separate from30k offline+30k online model budgets. Readiness/data-scale criteria and extensions are proposed, not validated sufficiency. Revised D+online totals8,448/1,024; optional selector acquisition8,832/1,152. No collection/fit/evaluation launched; old pilot remains stopped. [Updated collection and quantity plan](RGB_STATE_PRETRAINING_AND_COMMON_D_COLLECTION_20261021.md).

<!-- fresh-rgb-common-D-collection-plan-20261021:end -->

<!-- fresh-mini-five-hour-data-20261021:start -->

## Fresh Mini RGB/state data collection,21 October2026

Status paused_by_user; fresh random RGB/noisy42 collector, five-hour cap, deadline 2026-10-21T17:03:56+08:00. Train 3456 (548 successes/2908 failures), validation 448; collector updates 30000. All outcomes retained; no coded controller, old weights or truth input bypass. Mixed training-reset acquisition outcomes are not nominal test SR. [Protocol, progress and collection details](NEW_DATA_COLLECTION_5H_20261021.md).

<!-- fresh-mini-five-hour-data-20261021:end -->

<!-- mini-new-data-hourly-monitor-20261021:start -->

## Hourly monitoring of fresh Mini collection,21 October2026

Latest hourly/baseline check 2026-10-21T15:03:56.692243+08:00: phase collecting, healthy=True, training 2368 (304 successes/2064 failures), validation 320, collector updates 30000. Next 2026-10-21T16:03:56.692147+08:00; deadline 2026-10-21T17:03:56+08:00. Separate CPU monitor, no collector modifications/restarts. [Monitoring records](NEW_DATA_HOURLY_MONITOR_20261021.md).

<!-- mini-new-data-hourly-monitor-20261021:end -->

<!-- mini-new-data-user-health-check-20261021:start -->

## Fresh Mini collection user-requested health check,21 October2026

Checked 2026-10-21T14:46:13.812679+08:00: live process/data health=True, 2368 completed episodes. Training 256/2112 successful; nominal validation 2/256. Latest saved collector 29000 actual model/prior updates each. Fresh independent saved-input audits passed=True; socket/noise/goal and split checks passed. Nominal success yield remains low and is not a final-model SR claim. Five-hour cap and hourly monitor unchanged. [Detailed check](NEW_DATA_HEALTH_CHECK_20261021.md).

<!-- mini-new-data-user-health-check-20261021:end -->

<!-- old-qawm-frozen-collector-pilot-20261021:start -->

## Paused fresh collection and frozen historical QAWM pilot,21 October2026

Updated 2026-10-21T16:14:42.289286+08:00: fresh collector paused at3904 complete episodes/30000 updates; original remaining budget preserved. Old INT8 QAWM fixed high H3/K512/I6 tested on128 fresh nominal noisy-position/orientation episodes, zero updates, no coded controller. Pilot phase complete; result **104/128 (81.25%) SR**. Development/test files excluded from common D and old depth/privileged ancestry disclosed. No automatic bulk switch/resume. [Pilot details/results](OLD_QAWM_FROZEN_COLLECTOR_PILOT_20261021.md).

<!-- old-qawm-frozen-collector-pilot-20261021:end -->

<!-- old-qawm-frozen-collector-completed-20261021:start -->

## Frozen old QAWM collector test completed,21 October2026

Completed/verified 2026-10-21T16:16:11.362270+08:00:104/128 SR (81.25%),24 failures; groups51/64 and53/64. Old INT8 QAWM fixed-high H3/K512/I6, no selector, zero optimizer updates, same noisy position/orientation distributions and estimated goals, socket stationary. All128 flat exports independently audited; hashes unchanged. Fresh final30000-update collector collection-validation42/192 (21.88%) is an unpaired context comparison. Recommend a new separately versioned frozen-old-collector shared D, with ancestry disclosed and pilot episodes excluded from training; no bulk collection/resume launched. Fresh run paused at3904 complete episodes. Timing/parameter records preserved. [Results and decision](OLD_QAWM_FROZEN_COLLECTOR_PILOT_20261021.md).

<!-- old-qawm-frozen-collector-completed-20261021:end -->

<!-- frozen-qawm-shared-D-collection-20261021:start -->

## Frozen old QAWM shared-D collection,21 October2026

Updated 2026-10-21T22:14:14.824025+08:00: phase failed; 5504 train (4198 successes/1306 failures), 704 validation. New five-hour budget, deadline 2026-10-21T22:28:23+08:00, previous deadline already passed on user start request. Frozen INT8 high H3/K512/I6, zero updates, noisy socket position/orientation and consistent estimated goal, stationary socket. All nominal, successes/failures preserved; collector historical ancestry disclosed. Fresh3904 and inspected pilot128 remain separate. [Live collection and data protocol](FROZEN_QAWM_COLLECTION_20261021.md).

<!-- frozen-qawm-shared-D-collection-20261021:end -->

<!-- frozen-qawm-data-hourly-monitor-20261021:start -->

## Hourly monitoring of frozen QAWM collection,21 October2026

Latest hourly/baseline check 2026-10-21T22:28:23.134265+08:00: phase failed, healthy=False, training 5504 (4198 successes/1306 failures), validation 704, collector updates 0. Next finished; deadline 2026-10-21T22:28:23+08:00. Separate CPU monitor, no collector modifications/restarts. [Monitoring records](FROZEN_QAWM_HOURLY_MONITOR_20261021.md).

<!-- frozen-qawm-data-hourly-monitor-20261021:end -->

<!-- frozen-qawm-reset-diversity-check-20261021:start -->

## Physical start-position diversity verified,21 October2026

Read-only audit of first128 saved frozen-QAWM collection episodes:128 distinct physical EE-relative positions and initial joint vectors. Nominal lateral reset bound±33.145micrometres/axis; measured X[-32.532,33.051],Y[-33.083,32.938]micrometres. Relative EE height nearly fixed (std0.158micrometres); this is EE-to-socket separation, not plug-tip clearance. Sensor noise is additional and socket stationary within episodes. No running configuration changed. [Reset evidence](COLLECTION_RESET_DIVERSITY_20261021.md).

<!-- frozen-qawm-reset-diversity-check-20261021:end -->

<!-- AI-research-review-prompt-C1-C2-C3-20261021:start -->

## Copyable AI research-review prompt for C1/C2/C3,21 October2026

Prepared 2026-10-21T17:59:07+08:00. Added [the self-contained research-review prompt](AI_RESEARCH_REVIEW_PROMPT_20261021.md), covering decision-preserving quantization,C2 precision/search allocation and C3 learned recovery/validation. Preserves completed pilot/ablation/three-seed/recovery/selector outcomes, manifest-check profiling failure, local nominal-reset limits and historical privileged collector/model ancestry. Requests critical novelty/evidence review and three bounded controlled next experiments; C3 is not assumed to be an established separate methods contribution. Current common-D acquisition and planned fresh-weight comparison are distinguished from completed historical model results. Documentation only; no code,job or process change and no new result claimed.

<!-- AI-research-review-prompt-C1-C2-C3-20261021:end -->


<!-- int8-memory-bilingual-explanation-20261021:start -->

## INT8 RAM/VRAM breakdown in English and Chinese,21 October2026

Prepared 2026-10-21T18:07:10+08:00. [Bilingual measured explanation](INT8_MEMORY_EXPLANATION_EN_ZH_20261021.md) verifies the historical four-way INT8-high increase of237.09 MiB RAM /144 MiB GPU against PyTorch FP32, versus the later same-weight TensorRT comparison of10.99 MiB less RAM /10 MiB more GPU. Only789,504 matrix weights are INT8, ideal saving2.259 MiB. Includes load/warmup and PyTorch-versus-total-device accounting, shared-engine/no-pruning selector behavior, separate narrow-profile evidence and the unavailable new-selector memory profiles. Exact library/context/scratch allocation breakdown remains unmeasured. Documentation only; no GPU job, source or active-process change. [Verification](../../runs/mini-int8-memory-explanation-20261021/verification.json).

<!-- int8-memory-bilingual-explanation-20261021:end -->

<!-- random-rgb-shared-D-mixing-plan-20261021:start -->

## 21 October2026: random RGB/state training, data mixing and five-hour adequacy plan

User asks whether to mix data, whether five hours is enough to match the saved model from random weights, and for a training plan. **Documentation only: no new training, queue or GPU worker; existing frozen collection remains active under its22:28:23 deadline.**

Source-manifest snapshot18:38:46, independent successful-file metadata scan completed18:41:10: **1,344 training episodes =1,025 successes +319 failures**, and **192 validation =140 successes +52 failures**. Training successful prefixes contain **48,791 eligible actions** (median44; range27–100), validation6,793. No initial-success episodes among these successful files; collector optimizer updates remain zero. This is a running snapshot, not the final five-hour yield or a new trained-model SR. [Count/hash evidence](../new_data/planning-snapshots/random-rgb-state-20261021-readiness.json).

Recommendation: keep successful and failed episodes in common D; plain imitation uses declared successful prefixes. First train on the new frozen-collector corpus **D0** only. Optional Dmix adds audited paused-fresh **nominal training** data (1,856 episodes,284 successful /1,572 failed), initially80/20 replay anchors as a proposed ablation. Preserve all original splits; exclude the inspected128 pilot episodes, paused holdouts and unannounced historical replay. Do not dilute the first main corpus with near/approach resets or give only QAWM extra data.

New proposed schedule: **10k supervised RGB/state/dynamics/reward/prior warm-up +17k BC-regularized full WAM +3k low-rate consolidation =30k offline**, effective batch128 shared anchors, followed by8 rounds×3,750 =**30k online** with2,048 training /256 separate validation episodes. This explicitly replaces the earlier23.5k+0.5k+3k+3k proposal to put encoder/prior action supervision at the beginning. Settings need implementation/qualification; a matching launcher is not claimed to exist. New models initialize all weights/optimizers/Q scale freshly and do not load the collector. Historical collector ancestry remains disclosed; preserve existing strict clean-lineage replay guards and use an honestly labelled new loader/checkpoint lineage.

Five hours is a pilot acquisition budget, not evidence of sufficient sample size or an80–85% guarantee. Freeze actual final counts, success-prefix targets and coverage, then use held-out/development behavior to distinguish data/support from optimization limitations. Main comparisons include30k D-only models,60k D-only compute controls and60k D+published-DeltaD controls. Compression(+500 dynamics steps) and selector fitting(+1,500;512 separately budgeted paired trajectories) follow core-model qualification. Final SR uses128 fresh common nominal contexts per frozen checkpoint; record latency/resources/parameters and use3 fitting seeds for main paper claims.

[Authoritative plan](RANDOM_RGB_STATE_QAWM_TRAINING_AND_DATA_MIXING_20261021.md). Older proposals and all frozen experiments remain preserved.

<!-- random-rgb-shared-D-mixing-plan-20261021:end -->

<!-- episode-projection-old-qawm-20261021:start -->

## 21 October2026,19:32: projected training count versus old QAWM

User names the saved trained model **old QAWM** and asks expected final collection size versus its training episodes. Current manifest:2,432 train (1,856 successful /576 failed),320 validation (233/87). Completed-group intervals project about5,900 train +768 validation by the unchanged22:28:23 deadline; recent10/20/all-group point estimates5,888/5,952/5,952 train. This is an estimate, not final acquisition or an SR result. A planning range of5,800–6,100 train permits modest speed variation; around4,500 successes assumes the present76.3% yield persists.

Verified old-core H+A+B source-path union has6,336 unique entries:3,456 foundation +1,856 learner +512 noisy WAM +512 compression; documented successful subset3,081. Original budget selector adds384 trajectories from192 paired training contexts, for6,720 entries in that package. Exclude holdouts/tests and avoid double-counting reused recordings. Earlier full-size/depth/pretraining and privileged/assisted ancestry are additional history; these counts are not complete lifetime experience. Later selector-family branches remain separate. Similar new corpus size alone cannot guarantee matching the old core.

[Plan and current estimate](RANDOM_RGB_STATE_QAWM_TRAINING_AND_DATA_MIXING_20261021.md), [machine-readable evidence](../new_data/planning-snapshots/old-qawm-episode-comparison-20261021.json). No new training/GPU workers; current collection unmodified.

<!-- episode-projection-old-qawm-20261021:end -->

<!-- conference-data-collection-wording-20261021:start -->

## 21 October2026: conference wording for shared-D collection

User requests how to describe current data collection in a conference paper. Added [a source-checked methods template](CONFERENCE_DATA_COLLECTION_METHODS_20261021.md) with main-text acquisition/sensing paragraphs, collector ancestry disclosure, successful-prefix versus all-outcome views, split rules and a reproducibility appendix. Describe D as policy-generated offline data from a **frozen, task-trained WAM with native MPC**, not human demonstrations or unaided scratch acquisition. New comparison-model parameters can initialize randomly without importing the behavior model's tensors; the generator's earlier full-size/depth, exact/richer-state, privileged-supervision and assisted ancestry remains disclosed.

Collection-time settings verified against protocol: RGB/noisy42D inputs,3.314507µm/axis socket translation noise and world rotation-vector[0.25,0.25,1]degree noise, episode-persistent bias and consistent estimated goals; fixed-highH3/K512/I6,INT8 dynamics,no selector,zero optimizer updates,64 nominal environments,100 actions at10Hz. Preserve both outcomes and full rollouts; separate whole reset groups and exclude inspected pilot/final contexts. Robot simulator telemetry, synthetic sensing and ideal servo remain assumptions. Rewards/labels are feedback, not inference inputs.

Progress snapshot20:38:30:3,584 training (2,744 successful /840 failed),448 validation (332/116). The paper keeps final counts as placeholders until collection closes and final membership/hashes are frozen; projected quantities are not reported as acquired data. Fair-comparison and new-training-plan docs link to this template. **Documentation only; existing collection continues and no new training, GPU process or dataset merge is launched.**

<!-- conference-data-collection-wording-20261021:end -->

<!-- post-collection-current-training-plan-20261021:start -->

## 21 October2026,22:18: post-collection QAWM training plan and data readiness

User requests the QAWM training plan. Collector status is **failed**, reset batch97 at22:13:58 with `Invalid Mini reset: IK error or already-retained insertion`; existing error does not distinguish the condition.97 groups completed and were admitted before that reset. Watchdog ended at22:14:14, coordinator/server exited; GPU preflight0%/2MiB. CPU hourly monitor28119 remains alive with22:28 check pending. No automatic restart, training or GPU worker launched.

Actual data: **5,504 training episodes =4,198 successful +1,306 failed**, **704 validation =525+179**. Full actions550,400/70,400. Independent scan of all6,208 HDF5 metadata/shapes/declared inputs/detector traces passed, with zero initial-success episodes and86/11 disjoint reset groups. Successful-prefix actions **202,029 train /24,967 validation** (train median45, range27–100). Numeric pose/goal reconstruction/content hashing were not repeated by this scan; preserve the collector's per-episode numeric audits and qualify/freeze final D0 before fitting. [Audit](../new_data/planning-snapshots/post-collection-training-readiness-20261021.json).

Recommend the existing random RGB+noisy42D Mini plan:10k early encoder/dynamics/reward/successful-action learning +17k BC-regularized full WAM +3k consolidation =30k offline, effective batch128. Then8×3,750 online steps with2,048 new training /256 validation episodes and50/50 D/accumulated-DeltaD replay. Current data exceeds pilot quantity gates; no extra collection solely to reach6,400 training is required. Diagnose/reset-qualify before online rollouts, preserving original validity guards and declared evaluation retry rules. Native telemetry/synthetic sensing/ideal servo and the old collector's privileged/assisted ancestry remain disclosed. No historical weights, privileged targets or coded task controller in the new fit.

Compression follows core qualification(+500 dynamics updates); optional selector+1,500 updates and512 separately budgeted paired trajectories. Final128 paired fresh nominal episodes/checkpoint, inference-ms/resource/parameter records,3 fitting seeds for the paper and matched D-only/shared-DeltaD controls. Current trainer/loader needs the previously documented provenance-safe warm-up/BC implementation and qualification; no ready or running campaign is claimed. Updated training plan and current-status links in related docs; frozen run/protocol/source artifacts remain unchanged.

<!-- post-collection-current-training-plan-20261021:end -->

<!-- random-RGB-shared-D-offline-start-20261021:start -->

## Random RGB/state shared-D offline training,21 October2026

Updated 2026-10-22T01:45:28.841442+08:00: campaign offline_complete; worker offline_complete, step30000/30000. D0=5504train/704holdout,202029prefix actions; random weights/no old tensors, collector ancestry disclosed.10k early encoder/BC/world/reward +17k full WAM +3k consolidation; batch128, no extra reward bonus. Actual counters{"BC_empty_batches": 0, "Q_parameter_Adam": 20000, "algorithm_steps": 30000, "anchors_sampled": 3840000, "model_Adam": 30000, "prior_Adam": 30000, "target_Q_EMA": 20000, "valid_BC_targets": 11788694}. Active cap8h, deadline2026-10-22T06:58:08+08:00; offline phase only. Five discarded qualification updates separately logged;20k/30k development SR deferred until reset qualification. No new SR claim. [Run and provenance](RGB_STATE_SHARED_D_TRAINING_20261021.md).

<!-- random-RGB-shared-D-offline-start-20261021:end -->

<!-- random-shared-D-offline-launched-20261021:start -->

## 21 October2026: user-authorized random RGB/shared-D offline launch

User authorizes training when acquisition is done, then requests dataset paths and continuation. Acquisition ended on invalid reset with6,208 admitted episodes; CPU monitor final check22:28 and all collector workers exited. GPU idle/lease preflight passed. Implemented `mini_shared_d_rgb_training.py`, bounded `start_mini_shared_d_rgb_training.py` and7 invariant tests. **24 targeted tests passed** (new trainer plus existing clean-lineage, likelihood and noisy-export checks). Tests exercise BC gradients into RGB/state encoder with Q frozen, native full-WAM objective equivalence whenBC disabled, input/goal/hash rejection, first-hit entering-action masks, and exact next-update checkpoint/RNG/optimizer/anchor recovery.

First preparation225449 failed because my independent auditor regenerated rotation noise using a variable clone count rather than the collector's64-clone RNG draw. Corrected only the auditor, preserved that preflight failure and left all data unchanged. The second preparation **225613** independently hashed all6,208 learning files, reconstructed **627,008 effective states** from raw sensor-side audit records, and checked executed actions/rewards unchanged. All passed; minimum orientation error0.045203degrees, maximum goal consistency error4.56e-10m, socket change0. Truth remained confined to the CPU auditor and is not exported or read by the GPU learner.

Frozen D0:5,504 train (4,198 successes /1,306 failures),704 holdout (525/179);202,029/24,967 successful-prefix actions. Per-file paths/hashes/splits/prefix indices saved under `runs/mini-rgb-state-shared-D-20261021-225613`; actual HDF5 files stay at `Mini/new_data/frozen-qawm-collection-20261021-172810/data/train` and `data/validation`. No paused-fresh/pilot/historical replay merged.

Watchdog35081/coordinator35082 launched22:58; learner35090 loading replay at initial verification. Active GPU lease start22:58:08, hard cap22 October06:58:08 (8h); queue cap24h, ownedPID cleanup, immutable source/input guards, automatic restart disabled. **30k offline only**,10k early RGB/state/world/reward/BC with Q frozen,17k full WAM+BC0.1,3k consolidation with own-priorKL0.1; batch128, unchanged environment reward/no extra bonus. Five discarded-model qualification updates are separately logged before fresh production reseeding; actual optimizer/module counters and resumable state/checkpoints every1k. New parameters/scale/optimizers random; historical collector ancestry retained. No full-size/depth weights, exact-state targets or coded task controller imported.20k/30k development SR deferred until reset qualification; no new SR result claimed.

Follow-on online30k/2,048train/256validation,compression500 and optional selector1500/512paired trajectories remain separate stages. Diagnose/qualify invalid reset before online rollout; do not relax guards. [Live run](RGB_STATE_SHARED_D_TRAINING_20261021.md), [updated full plan](RANDOM_RGB_STATE_QAWM_TRAINING_AND_DATA_MIXING_20261021.md).

<!-- random-shared-D-offline-launched-20261021:end -->

<!-- random-shared-D-production-verified-20261021:start -->

## Random RGB/shared-D production updates verified,21 October2026

Verified 2026-10-21T23:06:02.754043+08:00: production worker35090 is training stageA1 at375/30000, with375 model and375 prior Adam steps. Q/target-Q updates remain0 duringA1, as planned. Initialization audit confirms fresh random weights/optimizers and no imported task tensors; all184 frozen source/input guards match. GPU discarded-model qualification passed before production reseeding; those5 updates are separate. Frozen5504train/704validation file lists verified. [Live run](RGB_STATE_SHARED_D_TRAINING_20261021.md), [startup verification](../../runs/mini-rgb-state-shared-D-20261021-225613/training-start-verification.json). No SR has been measured; online/INT8/selector follow later.

<!-- random-shared-D-production-verified-20261021:end -->

<!-- periodic-checkpoints-SR-queue-20261021:start -->

## Periodic checkpoints verified and checkpoint SR evaluation queued,21 October2026

User requests regular saving/evaluation. Existing checkpoints every1,000 updates verified: latest9000 at/opt/data/private/qawm_assembly/runs/mini-rgb-state-shared-D-20261021-225613/training/checkpoint-009000-periodic.pt; training continues stageA1 at9225/30000. The running trainer/protocol/source snapshots are unchanged; all184 source/input guards match. Full optimizer/Qscale/global+replay RNG state is saved. Prediction/action validation remains5k/10k/20k/27k/28k/29k/30k.

Created `mini-rgb-shared-D-checkpoint-eval-20261021-235215` with watchdog36092, verified waiting for training completion and GPU lease. Development:10k/20k/30k floating checkpoints plus old INT8-high reference,128 paired nominal contexts/checkpoint. Final: prediction-selected parent+old reference on a separate fresh128-context panel; selection locked before any SR.10k has untrainedQ and is a labelled warm-up diagnostic. At most768 scored episodes; up to24 physical case attempts including a single identical-context reset/pairing-infrastructure retry, never easier seed selection or outcome-based retry. Cold reset/input/socket checks remain unchanged; invalid contexts remain incomplete if repeated.

All SR cases use existing audited noisy-position/orientation/consistent-goal runtime, full100 decisions, zero updates, native MPC and original-detector SR. Synchronized per-action ms/mean/p50/p95/p99/first/steady plus parameters required per case. Selected parent/reference also get3 isolated standalone batch1 timing workers each(16x100 train-observation replay calls,10 warmups/budget), plus separate memory workers. Future model/profile manifests are frozen after parent selection to avoid stale-manifest profiling guards. Queue24h/active4h, ownedPID cleanup, no automatic restart.

Three new scoring/incompleteness tests passed. Existing5k deployment passed CPU noisy-input adapter/parameter inventory(7,399,018 parameters). No concurrent GPU evaluation launched and no new SR measured yet. [Queue and schedule](RGB_STATE_CHECKPOINT_EVALUATION_20261021.md), [observational training amendment](../../runs/mini-rgb-state-shared-D-20261021-225613/checkpoint-evaluation-schedule.json).

<!-- periodic-checkpoints-SR-queue-20261021:end -->

<!-- random-shared-D-progress-20261022:start -->

## 22 October 2026 — RGB/state training progress; SR pending

Status checked 2026-10-22T00:45:52.087038+08:00 (Asia/Shanghai): random RGB + noisy 42D state offline fit is actively training, 17,825/30,000 algorithm updates (59.42%), stage A2. A1 warm-up is complete; Q/target-Q updates: 7,825. Latest resumable checkpoint: `/opt/data/private/qawm_assembly/runs/mini-rgb-state-shared-D-20261021-225613/training/checkpoint-017000-periodic.pt` at 17,000 updates. Recent reported losses are finite; this does not establish physical success rate. Evaluation phase: `waiting_for_dependencies_and_GPU`; no new rollout SR or standalone inference measurements yet. The existing queue waits for training and GPU release before 128-episode checkpoint evaluations and the separate fresh final comparison. Per-action timing and parameter recording remain required. No training process, guarded source, or frozen protocol was changed. Next decision: inspect completed prediction milestones and queued rollout results before proposing online adaptation or compression/selector training. Live experiment documents: [training](RGB_STATE_SHARED_D_TRAINING_20261021.md) and [evaluation queue](RGB_STATE_CHECKPOINT_EVALUATION_20261021.md).

<!-- random-shared-D-progress-20261022:end -->

<!-- all-checkpoints-128-20261022:start -->

## 22 October 2026 — every saved checkpoint queued for 128 episodes

User requested every checkpoint. Extension launched at `/opt/data/private/qawm_assembly/runs/mini-rgb-all-checkpoints-128-20261022-013621`; phase `waiting_for_dependencies_and_GPU`. It waits for both the active training and original evaluation queue and then takes the exclusive GPU lease. All 30 trained saves (1k through30k), the random initial reference and old-QAWM reference get128 common development episodes each; validated original development cases are reused. Training currently 26,325/30,000, latest save 26,000. No new SR yet. Every case records synchronized inference-ms and logical/resident/head parameters. Original prediction-selected fresh final comparison and standalone timing/memory profiles remain unchanged. Eight targeted tests passed; the real25k checkpoint passed CPU-only runtime/export qualification with identical tensors, scale and input contract, zero updates and no CUDA initialization. All original training/evaluation source guards remain unchanged. [Live protocol and results](ALL_CHECKPOINTS_128_EVALUATION_20261022.md).

<!-- all-checkpoints-128-20261022:end -->

<!-- new-qawm-results-location-20261022:start -->

## 22 October 2026 — new QAWM results Markdown destination

User requested this new model's results in Mini/new_data/qawm_experiment/. Created [QAWM_RGB_STATE_RESULTS_20261022.md](../new_data/qawm_experiment/QAWM_RGB_STATE_RESULTS_20261022.md), with training status, all31 saved-initial/trained checkpoint rows, old reference,128-episode SR, rollout inference mean/p50/p95/p99 and logical/resident/selector parameters, and the separate fresh final comparison. A CPU-only read-only observer updates every60s, exits when all source jobs are terminal, and has a72h reporting cap. Pending results remain pending. Original jobs, raw artifacts, checkpoints and source guards are unchanged. Reporter: /opt/data/private/qawm_assembly/runs/mini-qawm-markdown-results-20261022-014000.

<!-- new-qawm-results-location-20261022:end -->

<!-- shared-D-online-queued-20261022:start -->

## 22 October 2026 — online continuation queued after offline checkpoint evaluation

Offline30k completed; prediction-selected own parent is30k. User authorized next stage after all existing evaluations. Queued `/opt/data/private/qawm_assembly/runs/mini-rgb-shared-D-online-20261022-021336`; current phase `waiting_for_dependencies_and_GPU`, no online data or production optimizer updates yet. Parent remains prediction-selected before SR, with complete audited128-context parent panels required; no highest-SR checkpoint substitution. First qualify unchanged resets, including cold zero-action probe of the old rejected seed with separate IK/retained/old-flag diagnostics; no relaxed thresholds or solved-history claim. Then8 rounds ×256 new train ×3,750 updates,256 separate validation overall, exact64 D0/64 accumulated-own anchors per batch, own optimizer/Q-scale/RNG continuation and fixed own-W0 prior anchor. Save every1k and round end; every saved online checkpoint gets128 fresh development episodes, followed by separate locked final comparison and standalone profiles. No compression/selector started. Six new boundary/resume tests and10 existing offline/evaluation checks passed; CPU exact-next-update resume verified. All four jobs' frozen guards unchanged. [Plan and live results](../new_data/qawm_experiment/QAWM_ONLINE_ADAPTATION_20261022.md).

<!-- shared-D-online-queued-20261022:end -->

<!-- new-QAWM-completed-results-diagnosis-20261022:start -->

## 22 October 2026 — new QAWM30k fails SR; critic/planner and reset diagnosis

All30 trained checkpoints +random reference completed128 development episodes each. New9k2/128 and10k1/128; all28 other trained saves0/128. Prediction-selected30k final0/128 versus old101/128(78.91%) on matched fresh final contexts. Final new policy moves upward in126/128 episodes (median+118.86µm), old downward in128/128 (median−152.62µm). CPU128-sample successful-prefix probe:30k prior points down on all samples, MSE0.1077; new Q prefers up103/128 versus old1/128, a critic/planner-extrapolation hypothesis rather than proven full-horizon cause. Online stopped at cold reset: clone53 IK12.987mm versus0.5µm limit, no initial success, zero online actions/data/updates. No jobs currently running; GPU idle. Standalone batch1 means new24.76ms/old25.67ms; logical params7,399,018 each. Recommend same-target reset repair,128-context prior-vs-MPC-vs-no-terminal-Q diagnostics, small model/value repair study, then online pilot before full continuation; compression/selector deferred. No new GPU experiment or training launched by this status diagnosis. [Full results and revised plan](../new_data/qawm_experiment/RESULTS_ANALYSIS_AND_NEXT_PLAN_20261022.md).

<!-- new-QAWM-completed-results-diagnosis-20261022:end -->

<!-- mini-reset-and-component-repair-20261022:start -->

## 22 October2026: reset IK and learned-component repair

Updated 2026-10-22T11:42:49.755899+08:00. Reset probe192/192 passed, worst0.178µm vs unchanged0.5µm; no initial successes or policy actions. [Reset evidence](RESET_IK_REPAIR_20261022.md).

Three-condition phase: **complete**. Completed128 results: prior 110/128 (85.94%); mpc 0/128 (0.00%); reward_only 6/128 (4.69%). Same30k weights/noisy inputs and versioned cold reset protocol. Q-only phase: **failed**; actual optimizer updates 3000/3000. First-group partial counts do not replace complete128 results.

[Combined SR, inference-ms, parameter inventory and next decisions](COMPONENT_REPAIR_STATUS_20261022.md); [three conditions](IK_AND_THREE_CONDITION_REPAIR_20261022.md); [Q-only method/results](Q_ONLY_COMPONENT_REPAIR_20261022.md). No automatic promotion or old privileged-tensor import.

<!-- mini-reset-and-component-repair-20261022:end -->

<!-- mini-offline-online-advice-20261022:start -->

## 22 October2026: clarify new learned prior and offline-to-online recommendation

Learned prior is the NEW random-initialized RGB/state30k model policy,110/128 development SR; old QAWM supplied the behavior dataset, not weights. Full MPC0/128 and no-terminal-Q6/128. Q-only repair development panels:1k57/128 (44.53%),2k23/128 (17.97%),3k9/128 (7.03%), despite improving prediction loss. Fresh final remains locked and running.

Recommend NEW offline30k -> bounded online pilot, preserving encoder/prior initially,256 fresh own-policy training episodes/3,750 world/value updates,50/50 D0/own replay and128 per evaluated checkpoint. Do not restart random online learning or resume the unchanged failed MPC job. This advice does not launch an additional job. [Lineage, failure interpretation and proposed pilot](OFFLINE_TO_ONLINE_DECISION_20261022.md).

<!-- mini-offline-online-advice-20261022:end -->

<!-- mini-scoring-first-plan-20261022:start -->

## 22 October2026: prioritize learned-world-model scoring before long online training

Completed development: direct prior110/128 (85.94%), original MPC0/128, no terminal-Q6/128; Q-only1k57/128,2k23/128,3k9/128 despite lower prediction loss. Fresh final is incomplete: old INT8 reference hit a fingerprint comparison across intentional backend conversion; worker/watchdog stopped. Preserve artifacts and repair backend-aware audit before a bounded same-context continuation. No new GPU job launched in this advice turn.

Recommended order: complete evaluation audit/continuation, inspect reward/Q/prior-support score components and rollout errors, compare direct policy vs two learned-prior-supported MPC conditions128 EACH with frozen scales/budgets/new dev groups, then bounded256-episode/3,750-update offline-to-online pilot if needed. Start online from NEW offline30k, preserve successful policy initially; INT8/selector after floating-core qualification. [Detailed scoring-first plan](WORLD_MODEL_SCORING_NEXT_PLAN_20261022.md).

<!-- mini-scoring-first-plan-20261022:end -->

<!-- mini-final-audit-continuation-20261022:start -->

## 22 October2026: INT8 audit-corrected final continuation

Phase **complete**. Graph preparation precedes fingerprinting; engine files and all remaining tensors/scale/backend identity remain guarded. Original failures unchanged. Same reserved final groups and preselected3k repair, two valid64-episode cases reused; four remaining cases bounded under shared lease, no learning. old_QAWM 97/128 (75.78%); Q_repair_selected 7/128 (5.47%); parent_prior 94/128 (73.44%) [Results and evidence](Q_REPAIR_FINAL_CONTINUATION_20261022.md).

<!-- mini-final-audit-continuation-20261022:end -->

<!-- mini-prior-supported-scoring-20261022:start -->

## 22 October2026: learned-prior-supported scoring study

Phase **complete**. Same own1k Q-repair tensors; zero training updates. Training-only median/IQR calibration, fixed lambda1, beta0/1, native H3/K512/I6. Direct prior/support-reward/support-value each128 paired fresh development episodes; conditional fresh confirmation, no automatic promotion or training. Full latency/parameter/noisy-input/socket audits. development/direct_prior 102/128 (79.69%); development/supported_reward 105/128 (82.03%); development/supported_value 98/128 (76.56%); final/direct_prior 103/128 (80.47%); final/supported_reward 107/128 (83.59%) [Live protocol and results](PRIOR_SUPPORTED_SCORING_STUDY_20261022.md).

<!-- mini-prior-supported-scoring-20261022:end -->

<!-- mini-prior-supported-scoring-complete-20261022:start -->

## 22 October2026: scoring repair completed and independently confirmed

INT8 audit repair and original final continuation completed: old fixed-high INT8 reference97/128 (75.78%), parent direct prior94/128 (73.44%), locked3k Q-repair MPC7/128 (5.47%). Separate scoring study uses identical own1k Q-repair tensors across conditions, zero training updates, training-only median/IQR calibration and learned-prior likelihood support. Development: direct102/128 (79.69%), supported reward105/128 (82.03%), supported Q98/128 (76.56%). Selected reward-only terminal-score variant before fresh outcomes; fresh supported reward107/128 (83.59%) vs matched direct103/128 (80.47%). Gain4 successes (3.125pp), modest and not statistically established; no automatic promotion. All10 cases/audits completed,13 CPU tests passed; no jobs remain from these runs.

[Complete SR, inference-ms, parameters, deployment files and limitations](PRIOR_SUPPORTED_SCORING_RESULTS_20261022.md). Runtime requires checkpoint + calibration + supplied score settings. Native MPC/learned likelihood only, noisy socket position AND orientation; no task-coded controller. No further training launched.

<!-- mini-prior-supported-scoring-complete-20261022:end -->

<!-- mini-results-consolidation-next-20261022:start -->

## 22 October 2026 — consolidated new-model results and next-stage priority

Updated 2026-10-22T16:50:36+08:00. Latest same-weight scoring study complete, zero neural updates: development direct102/128, supported reward105/128, supported value98/128. Locked reward-supported MPC fresh107/128 (83.59%) vs paired direct103/128 (80.47%): +4 successes/+3.125pp, modest and not statistically established. Fresh p50 whole-batch64 latency221.336ms vs2.546ms; logical/resident7,399,018 each, executedMPC7,399,018 vsdirect3,111,436. No standalone batch1/RAM saving or new-model INT8/selector measured. Q compute remains in the zero-Q-score controlled runtime. Earlier old INT8 reference97/128 belongs to a different final panel.

Created [consolidated dataset/updates/SR/timing/parameters/deployment/next plan](../new_data/QAWM_EXPERIMENT_RESULTS_AND_NEXT_STEPS_20261022.md) and [documentation mirror](QAWM_EXPERIMENT_RESULTS_AND_NEXT_STEPS_20261022.md). Recommendation: small frozen direct/low/high budget and batch1 resource comparison; bounded own-offline-to-online256-episode/3,750-update pilot for higher SR; then new selector and new INT8/combined package after the floating core is chosen. Preserve noisy socket position AND orientation, consistent goals, model-only actions, data/eval separation and128 episodes per evaluated package. At the documentation check the GPU was idle and no Mini workers were active. This update launched no training, evaluation or collection job; historical protocols/artifacts are unchanged.

<!-- mini-results-consolidation-next-20261022:end -->

<!-- mini-three-contribution-plan-20261022:start -->

## 22 October 2026 — short and long plan centered on C1/C2/C3

Reviewed the new-data results, raw supported-scoring comparison and original contribution map at the user's request, including explanations. Added [the short and long contribution plan](THREE_CONTRIBUTION_SHORT_LONG_PLAN_20261022.md). Current paired final evidence remains supported MPC107/128 versus direct103/128, gains22/losses18, no established superiority; new-model INT8/selector and completed online learning remain absent. Historical compression, selector and recovery panels are kept separate.

Proposed a matched scoring/search qualification before expansion; C1 physical-decision-preserving compression with PTQ/QAT/FP controls; C2 learned compute allocation conditional on measured opportunity; C3 selective recovery diagnosis and a separate mechanism only if repeatable evidence supports it. Includes bounded pilot budgets, explanations, advance/stop criteria, fresh-data separation and batch1 latency/memory requirements. Planning/documentation only: no new GPU job, model/source modification or deployment. Historical protocols and artifacts preserved.

<!-- mini-three-contribution-plan-20261022:end -->

<!-- mini-new-budget-online-int8-campaign-20261022:start -->

## 22 October2026 — authorized budget -> online -> new INT8/selector campaign launched

Snapshot 2026-10-22T21:38:49+08:00. A fixed-budget qualification is running; completed paired DEVELOPMENT low101/128 (78.91%),high103/128 (80.47%),batch64 steady50.956/233.546ms. Direct and fresh panels pending. B queued:own frozen-prior256 TRAINING episodes,3,750 dynamics/reward/Q updates,encoder/prior/scale frozen,50/50 D0/own; saves1k/2k/3k/3750 with128 per evaluated package. C queued after floating selection:training-only PTQ INT8 dynamics,new FP32/INT8 budget selectors from192 train/64 holdout contexts,1,500 updates each if a useful tradeoff exists; combined INT8+selector included. No old selector/engine import; PTQ explicitly not QAT. All3 owned watchdogs verified alive,24 CPU checks passed,stage caps4/6/8h,exclusive GPU lease and no automatic restart. Every evaluation records SR,per-action timing and full parameter inventory; isolated batch1 latency and separate RAM/VRAM processes. No exact socket pose/goal at the model boundary; no task-coded controller. Fresh groups never enter training or compression calibration.

[Campaign and exact run paths](../new_data/QAWM_SEQUENTIAL_CAMPAIGN_20261022.md); [budget live results](BUDGET_QUALIFICATION_20261022.md); [online live results](WORLD_ONLINE_PILOT_20261022.md); [new INT8/selector live results](NEW_INT8_SELECTOR_20261022.md).

<!-- mini-new-budget-online-int8-campaign-20261022:end -->

<!-- mini-new-budget-online-int8-campaign-live-20261022:start -->

## Sequential new-QAWM campaign live results

Updated 2026-10-23T04:09:55+08:00. A: complete; B: complete; C: complete. A/development/direct_prior:114/128; A/development/supported_low:101/128; A/development/supported_high:103/128; A/final/direct_prior:107/128; A/final/supported_low:106/128; B/development/offline_MPC:102/128; B/development/offline_prior:102/128; B/development/pilot_001000:95/128; B/development/pilot_002000:92/128; B/development/pilot_003000:103/128; B/development/pilot_003750:94/128; B/final/offline_prior:107/128; B/final/offline_MPC:108/128; B/final/pilot_003000:107/128; C/development/FP32_high:105/128; C/development/INT8_high:107/128; C/development/FP32_selector_202610273:101/128; C/development/INT8_selector_202610273:101/128; C/final/FP32_high:112/128; C/final/INT8_high:110/128; C/final/FP32_selector_202610273:109/128; C/final/INT8_selector_202610273:108/128 No automatic promotion; batch64 call timing is separate from batch1 profiling. [Full results, counters, budgets and raw artifacts](../new_data/QAWM_SEQUENTIAL_CAMPAIGN_20261022.md).

<!-- mini-new-budget-online-int8-campaign-live-20261022:end -->

<!-- mini-three-contribution-progress-20261023:start -->

## 23 October2026 — completed pilot and contribution-focused next decisions

Snapshot 2026-10-23T02:16:51+08:00. A complete:low106/128 vsdirect107/128 fresh; standalone batch1 means15.000ms low/37.957ms high/1.299ms direct. B complete:256 own episodes (201 successful/55 failed),3,750 world/Q updates;selected3k fresh107/128 vsparent108/128 anddirect107/128. No demonstrated online SR improvement; no automatic promotion or unchanged large online continuation. C active,new PTQ INT8 engine qualified,14/16 selector-data cases saved;no new selector/INT8 fresh SR yet. Same-source C batch1 means FP32/INT8 high37.580/37.630ms,low15.102/15.106ms;sampled whole-device GPU peak rises144MiB withINT8 despite reduced Torch weights. No total-memory saving or broad speedup claim. PTQ is a baseline,not C1 decision-aware training. Broader plan still lacks scoring ablations,D0-only control,QAT/physical-outcome controls,three-arm allocation/mixture and recovery diagnosis.

[Updated short/long contribution plan and full efficiency numbers](../new_data/THREE_CONTRIBUTION_PROGRESS_NEXT_PLAN_20261023.md). Recommendation:finish current C without interruption;then matched-backend/decision-preserving C1 controls;C2 includes direct/low/high on new training contexts;C3 remains conditional on valid recovery-event diagnosis. This status turn launches no extra GPU work and preserves all frozen sources/protocols.

<!-- mini-three-contribution-progress-20261023:end -->

<!-- mini-qawm-tdmpc2-review-20261023:start -->

## 23 October 2026 — latest results review and QAWM versus TD-MPC2 paper plan

Reviewed saved A/B reports, C engine/static profiles, pinned TD-MPC2 code and primary literature. Snapshot02:15:46+08:00: A final direct107/128 versus low106/128; B final parent108/128 versus preselected3k107/128 and direct107/128. A batch1 direct/low/high means1.329/15.085/38.130ms. C static FP32/INT8 high37.759/37.730ms, low15.167/15.221ms; INT8 warm wholeGPU+144MiB. C PTQ has three verified INT8 GEMMs and zero compression updates; selector fitting/final SR absent at the snapshot, collection running. No established online-pilot gain or new INT8 mean-latency/memory advantage. Identified legacy reward+Q ranking supervision versus deployed reward/prior-support beta0 mismatch for future C1 work.

Created [conference comparison and evidence assessment](../new_data/QAWM_VS_TDMPC2_CONFERENCE_ASSESSMENT_20261023.md), [hashed evidence snapshot](../new_data/QAWM_REVIEW_EVIDENCE_20261023.json), and [revised short/long contribution plan](THREE_CONTRIBUTION_SHORT_LONG_PLAN_20261023.md); added a superseding-plan link to the22October proposal. Prioritize completion review, missing direct/fixed-low/native-score controls and deployed-score-compatible QAT; no unchanged online expansion. C1/C2 remain conditional methodological claims, C3 validation pending mechanism evidence. No training, profiling, evaluation, model/runtime change or process control performed; ongoing stage C and historical protocols preserved.

<!-- mini-qawm-tdmpc2-review-20261023:end -->

<!-- mini-q-usefulness-review-20261023:start -->

## 23 October 2026 — Q usefulness diagnosis and targeted repair proposal

Reviewed finite-recording behavior-return Q targets, observed/logged-imagined inputs and the alternative-above-logged penalty. Identified policy/target and planner-distribution mismatch, possible cutoff/time ambiguity, and suppression of better alternatives as hypotheses requiring controls. Existing evidence remains Q-repair57/23/9 per128 and separate supported beta0/beta1 development105/98 per128; no blanket claim that Q is useless. Proposed endpoint-ranking diagnostics, versioned small-beta comparisons, and bounded critic-only learning for a declared continuation before further expansion. [Detailed Q diagnosis and plan](Q_USEFULNESS_AND_REPAIR_PLAN_20261023.md). No jobs, runtime changes or process control; active C now has fitted selectors and is evaluating development, without testing Q because beta stays0.

<!-- mini-q-usefulness-review-20261023:end -->

<!-- mini-Q-value-diagnosis-plan-20261023:start -->

## 23 October2026 — Q-value interpretation and targeted improvement advice

Updated 2026-10-23T02:38:49+08:00. Current terminal-Q contribution has no demonstrated benefit:matched supported-score development weight0=105/128 versusweight1=98/128. Selected deployment usesweight0 but retainsQ compute/RNG; historical full-WAM prior training did useQ, so deployment ablation does not proveQ unnecessary in training. Latest world/value pilot updatedQ despitezero deployed weight;recommend freezing it in newzero-Q dynamics/reward controls. Plausible failures include unsupported candidate/imagined-state rankings,behavior-versus-deployment continuation mismatch,finite-recording zero-tail targets without explicit remaining-time state,and penalizing alternatives above nonoptimal logged actions. These are hypotheses/target audits,not isolated causes. Recommend keepzero-Q reference,controlledworld/reward study,then bounded1k critic repair only aftertarget/ranking qualification;fractional-Q-weight comparisons requirea newversioned runtime. No extra GPU job launched oractive source changed.

[Detailed diagnosis and improvement gates](../new_data/Q_VALUE_DIAGNOSIS_AND_IMPROVEMENT_PLAN_20261023.md). Quantization is a separate issue;current PTQ hasnot demonstratedmean-latency/total-memory savings.

<!-- mini-Q-value-diagnosis-plan-20261023:end -->

<!-- mini-completed-abc-review-20261023:start -->

## 23 October2026 — completed A/B/C results and updated contribution plan

Stage C completed04:09:50+08:00. Fresh matched128 SR: FP32-high112,INT8-high110,FP32-selector109,INT8-selector108. Actual selector profiles completed in selector-profiling/standalone/profiles; batch1 means26.511/23.580ms versus fixed-high37.759/37.730ms,29.79%/37.50% reductions, with3/2 fewer successes. Paired gains/losses10/13 for FP32 selector versus FP32 high and15/17 for INT8 selector versus INT8 high. Final low/high choices76/52 and77/51; profiling choices differ and are disclosed. Static and selector replay hashes match. No INT8 mean-latency or total-memory advantage; warm GPU+144MiB. New compression is zero-update PTQ; selector fits1500 updates each selected250 from holdout, one seed.

Added [completed results and revised priorities](../new_data/QAWM_COMPLETED_RESULTS_UPDATE_20261023.md) and [hashed evidence](../new_data/QAWM_COMPLETED_CAMPAIGN_EVIDENCE_20261023.json); amended current plan and paper assessment to supersede pending-C status while preserving historical snapshots. Next: missing direct/fixed-low/cost-matched controls, deployed-score/Q ranking diagnosis and bounded C1 comparison. No new Q usefulness or recovery result; no automatic promotion. Read-only analysis/documentation, no jobs or model/runtime changes.

<!-- mini-completed-abc-review-20261023:end -->

<!-- mini-next-short-long-plan-20261023:start -->

## 23 October2026 — consolidated next-action short and long plan

Created the user-requested [new_data short and long plan](../new_data/NEXT_STEPS_SHORT_AND_LONG_PLAN_20261023.md) from completed A/B/C evidence and linked it from the current Mini/doc plan. First proposed experiment: frozen FP32 direct/low/high/selector/cost-matched-mixture comparison,128 paired development episodes each,640 total,zero neural updates; lock before separate confirmation. Next learning priority: RGB/state deployed-score-compatible C1 comparison against PTQ,ordinary QAT and matched FP refinements. Q endpoint/target diagnosis is separate and does not block beta0 compression; C3 remains conditional recovery validation. Includes explanations,budgets,advance/stop criteria,fair TD-MPC2 baseline and measurement/input constraints. No training,evaluation,profiling or runtime change launched; historical protocols preserved.

<!-- mini-next-short-long-plan-20261023:end -->

<!-- mini-completed-campaign-next-decisions-20261023:start -->

## 23 October2026 — complete campaign and next contribution decisions

Updated 2026-10-23T07:26:33+08:00. All3 stages complete. Latest matched freshFP32 high112/128 (87.50%),INT8 high110/128 (85.94%),FP32 selector109/128 (85.16%),INT8 selector108/128 (84.38%). Standalone batch1 steady means37.580/37.630/26.315/23.403ms;selector mean-cost reductions areobserved tradeoffs,not provencontextual benefit withoutcost-matched mixture. INT8 whole-device sampled peak+144MiB;no meanspeed/totalmemory benefit. CurrentpassPTQ,notQAT. Onlinepilot hadno demonstratedfreshgain107/128 vsparent108/128. Recommendfreeze references,C1matched-backend/bottleneck and matchedQAT/QAWM/FPrefinement controls,C2direct/low/high plusfixed/mixture controls,C3recoverydiagnosis beforehistoryfit. No newGPU joblaunched bythisadvice.

[Completed results and bounded next plan](../new_data/COMPLETED_CAMPAIGN_RESULTS_NEXT_STEPS_20261023.md). Small differences/two resetgroups/single fittingseed do notestablishsuperiorityorautomaticpromotion.

<!-- mini-completed-campaign-next-decisions-20261023:end -->

<!-- mini-frozen-six-way-Q-20261023:start -->

## 23 October 2026 — authorized six-way comparison and Q diagnosis

Updated 2026-10-23T09:37:35.561888+08:00; phase complete; 12/12 cases. Zero optimizer updates. Q observational audit complete=True. direct_prior 110/128, low_Q0 101/128, high_Q0 104/128, high_Q1 100/128, locked_selector 99/128, random_mixture 92/128. Same frozen stage-C source and calibrated support, locked selector, training-only cost-matched state-independent mixture, two fresh common development groups,128 per arm/768 total. Q0/Q1 isolate score contribution with unchanged work/RNG. Separate observed/imagined behavior-return and common-bank sensitivity diagnostics; no counterfactual-outcome claim or automatic promotion. [Protocol, live results and limits](FROZEN_SIX_WAY_Q_DIAGNOSIS_20261023.md).

<!-- mini-frozen-six-way-Q-20261023:end -->

<!-- mini-Q-all-iterations-20261023:start -->

## 23 October 2026 — all-search-iteration Q diagnostic

Updated 2026-10-23T09:38:07.429320+08:00, phase complete. Separate frozen extension queued after the six-way study;64 reused permitted logged contexts, Q0/Q1 native H3/K512/I6, all iterations. Zero new physical episodes/optimizer steps; same-bank sensitivity and first-bank/RNG audits, no physical counterfactual claim. [Results and scope](Q_SEARCH_ITERATION_AUDIT_20261023.md).

<!-- mini-Q-all-iterations-20261023:end -->

<!-- mini-six-way-Q-final-decisions-20261023:start -->

## 23 October 2026 — completed six-way/Q audits and revised paper decisions

Updated 2026-10-23T13:45:35.282384+08:00. Completed768 episodes/76,800 executed actions,24 isolated profile workers and38 sequential GPU workers including diagnostics;zero optimizer updates. Final artifact audit verified243 main/262 profiling/245 extension guard entries,unchanged checkpoint/source hashes,100 positive CUDA-synchronized timing samples per physical case,effective noisy input audits and stationary sockets. No coded task controller or workspace clipping. Direct110/128 at1.587ms;low-Q0 101/128 at14.946ms;high-Q0 104/128 at38.014ms;high-Q1 100/128 at38.289ms;selector99/128 at26.790ms;random mixture92/128 at24.267ms. Times are steady batch1 means from3 fresh timing workers per package;memory measured separately.

Direct has the highest observed SR and lowest latency;native planning benefit is not demonstrated on this panel. Selector does not improve on the fixed-low point estimate;its99 versus random92 comes with63 versus47 high allocations,so no equal-realized-cost advantage claim. Q1 gains14/loses18 versusQ0;no demonstrated benefit,inferiority or equivalence. All-search-iteration audit covers64 logged contexts,2 score-guided searches×6 iterations:mean Q/base candidate-IQR ratios0.091–0.141,no Q-IQR domination,top1 changes8–11/64;first-bank equality,RNG parity and unchanged weights pass. Final sampled normalized-action L2 changes average0.987,so small weighted-mean sensitivity does not imply negligible action effects. Logged holdout Q/return correlation0.945 drops to0.523 after phase demeaning;finite behavior-target/current-prior continuation mismatch is a concrete concern,not an isolated cause. No alternative physical-return labels or qualified full branch restoration.

Keep direct/fixed-low controls;reduce C2 claim until a declared regime shows useful,predictable planning variation. Define Q continuation/cutoff semantics and validate candidate rankings before a separate bounded repair;do not repeat unchanged Q-only fitting. C1 still needs deployed-score-compatible learning and measured backend savings;C3 needs recovery-event evidence. Two64-clone development cohorts/one fitting seed are exploratory;no automatic promotion or fresh-final claim. Preserved initial completed derived analysis before adding final interpretation;frozen runtime/protocol snapshots remain unchanged. [Latest findings and figures](FROZEN_SIX_WAY_Q_FINDINGS_20261023.md);[all-iteration audit](Q_SEARCH_ITERATION_AUDIT_20261023.md);[revised next plan](../new_data/NEXT_STEPS_SHORT_AND_LONG_PLAN_20261023.md).

<!-- mini-six-way-Q-final-decisions-20261023:end -->

<!-- mini-Q-fixed-policy-trial-20261023:start -->

## 23 October2026 — user-authorized bounded Q training first

Updated 2026-10-23T15:39:36.697031+08:00;phase complete;actual Q updates 1000/1000. Frozen encoder/dynamics/reward/prior/scale;native stochastic-prior Bellman continuation, recording-cutoff bootstrap,true-termination mask,no conservative alternative suppression. 1024 outcome-independent D0+256 own training episodes;128 prediction holdout;step1000 preselected before training/SR. Four paired128-episode development arms plus isolated latency/memory profiles;no automatic promotion. [Live protocol and results](Q_FIXED_POLICY_TRAINING_TRIAL_20261023.md).

<!-- mini-Q-fixed-policy-trial-20261023:end -->

<!-- mini-Q-fixed-policy-final-findings-20261023:start -->

## 23 October2026 — fixed-policy Q trial completed findings

Actual1000 Q-only updates;all noncritic/scale hashes unchanged. TrainedQ1 110/128;parentQ1 98/128;parentQ0 101/128;direct 102/128. Completion audit:512 episodes/16 profiles/25 sequential workers;no automatic promotion. [Findings,limits and next decision](Q_FIXED_POLICY_TRAINING_FINDINGS_20261023.md).

<!-- mini-Q-fixed-policy-final-findings-20261023:end -->

<!-- mini-Q-eval-next-decision-20261023:start -->

## 23 October2026 — completed Q evaluation, full costs and next decision

Updated 2026-10-23T15:41:54.111505+08:00. All512 simulator episodes/51,200 actions and16 isolated profiles complete;25 sequential GPU workers,262 guarded files and all deployment/resume hashes passed. Exactly1000 Q-only updates;encoder,dynamics,reward,prior,normalization unchanged. Same-source common128-context SR:trainedQ1 110/128 (85.94%),direct102/128 (79.69%),Q0 101/128 (78.91%),parentQ1 98/128 (76.56%). Steady batch1 means38.283/1.573/37.285/38.280ms respectively;trainedQ1 p95/p99 39.825/83.571ms. Three fresh timing workers/package,4752 steady samples each;separate resource workers. All packages retain7,399,018 logical/resident core parameters;trained2,911,225 Q weights only. High-budget total sampled GPU peak1062.94MiB,unchanged by the repair;direct1036.94MiB retains the full model and executes3,111,436 weights.

Paired trained-Q gains/losses:21/9 versusparentQ1 (+12),21/12 versusQ0 (+9),19/11 versusdirect (+8). Net cohort effectsrespectively+10/+2,+4/+5,+7/+1. Positive exploratory point estimates with one critic fitting seed/two dependent64-clone groups;no statistical-superiority,fresh-final,lasting-insertion,real-world or automatic-promotion claim. The combined critic recipe changes continuation targets,data sampling and the former support penalty,so no ingredient-specific causal claim. Heldout CPU own-bootstrap Bellman RMSE falls6.998→2.252 observed and9.269→3.144 imagined;self consistency is not physical alternative-action ranking accuracy.

Keep the preselected1000-step candidate frozen. Proposed next:two independent fitting restarts from the same pre-trial3k parent,fresh Adam/RNG,identical1000-step recipe and data (2000 additional Q updates,zero new training interactions);lock all three critics and unchanged Q-on/Q-off/direct before six-package×128=768 fresh confirmation episodes. Report all fitting seeds,not best seed;reuse identical-package profiles only,8 fresh profiling workers for the2 new critics. This turn completes evaluation and planning;no extra fitting launched. After replication,return to C1 matched-backend/deployed-score QAT controls,C2 including direct/fixed-low/cost-matched allocation,and conditional C3 recovery evidence. [Full findings and figures](Q_FIXED_POLICY_TRAINING_FINDINGS_20261023.md);[concrete next experiment](Q_TRAINING_EVALUATION_NEXT_STEPS_20261023.md).

<!-- mini-Q-eval-next-decision-20261023:end -->

<!-- mini-repaired-Q-joint-selector-20261023:start -->

## 23 October2026 — repaired-Q low/medium/high and learned precision/budget comparison

Updated 2026-10-23T16:45:50.000392+08:00; phase deferred_by_user; selector collection 0/72; evaluation 0/46; actual selector updates 0/13,500, WAM updates0. Repaired Q1000 frozen; fresh TensorRT FP32/FP16/PTQ-INT8 dynamics;9 static choices, 3 learned families×3 seeds, native/direct controls and3 training-matched mixtures. 384/128 training/holdout contexts;128 fresh evaluation episodes per23 frozen packages. All primary timing/resource workers serialized; no ground-truth action input or model promotion. [Live protocol/results](REPAIRED_Q_PRECISION_BUDGET_SELECTORS_20261023.md).

<!-- mini-repaired-Q-joint-selector-20261023:end -->

<!-- mini-repaired-Q-selector-validation-wrapper-failure-20261023:start -->

## 23 October2026 — selector engine-validation wrapper failure, no physical rollouts

Initial run mini-repaired-Q-joint-selector-20261023-162339 stopped during qualification. Fresh INT8 export compiled; FP32 and FP16 each confirmed3 requested-precision GEMMs and passed numerical checks. The normalized-score validator incorrectly passed a fake-quant training/export agent directly to BatchedMPPI, whose guard rejects quant_state metadata. Zero physical episodes and zero selector/WAM optimizer updates. Correct the validator to use the same inference-only model/cfg/device/discount view as the deployed shared planner; keep the fake-quant reference graph and all precision/numerical gates unchanged. Preserve the failed protocol, source snapshots and logs; restart manually in a new run with a fresh reset namespace. [Failed status](/opt/data/private/qawm_assembly/runs/mini-repaired-Q-joint-selector-20261023-162339/status.json).

<!-- mini-repaired-Q-selector-validation-wrapper-failure-20261023:end -->

<!-- mini-C1-prioritized-before-selectors-20261023:start -->

## 23 October2026 — user prioritizes C1 deployed-score QAT before selector training/evaluation

Updated 2026-10-23T22:09:49.636842+08:00; phase complete; main optimizer updates 18000/18,000; evaluation 32/32 cases. Selector run deferred after16 saved profiles, zero training/physical episodes. Four matched FP/INT8 × ordinary/decision objectives, three seeds each, frozen repaired Q and all non-dynamics modules; source RGB/noisy-state latent caches, raw rewards, exact deployed support/Q score, preselected1500. PTQ/unchanged/native/direct controls;128 per16 frozen packages, isolated timing/memory workers. [Live protocol/results](C1_DEPLOYED_SCORE_QAT_20261023.md).

<!-- mini-C1-prioritized-before-selectors-20261023:end -->

<!-- recovery-history-selector-sequence-preparation-20261023:start -->

## 23 October2026 — final selector last; stages2/3 prepared without changing C1

User requested the sequence/reasons in Markdown and preparation of recovery diagnosis and a conditional history proposal study while C1 continued. Current order: standalone C1 → fixed-FP32/high recovery data/diagnosis → history proposal only if supported → freeze controller/requalify compression → final budget/precision selector → independent confirmation. Earlier selector-first advice was a feasibility-pilot order; final allocation labels/costs depend on the completed controller.

Prepared package runs/mini-recovery-history-preparation-20261023-215931: source remains unchanged native repaired-Q1000, not a C1 best seed; fresh512/128 train/holdout plan and reserved groups; unit-aware proposed2µm/10-decision offline progress diagnostic; causal history/target contracts; current-only/same-architecture/capacity/history comparison, three seeds, fixedH3/K512/I6 and32 replacement proposal slots. Runtime adapter/collector/trainer remain future execution work. No new job launched or queued, no checkpoint or episode arrays read. Ten stdlib-only tests passed; all284 active guarded inputs retained size/mtime and active-protocol hash; no GPU/simulator imports or process-control calls.

C1 completed normally at22:09:47+08:00 during preparation:12 fits/18,000 main updates +8 smoke updates;2,048 physical episodes;64 resource workers/16 packages. Ordinary QAT105/99/104 (mean80.21%); decision QAT103/102/97 (78.65%). FP ordinary103/105/107 (82.03%); FP decision93/97/100 (75.52%). No SR benefit established by the decision loss; no model promotion. Mean decision-QAT latency37.64ms versus ordinary38.94ms and nativeFP32 37.61ms; INT8 total sampled GPU memory remains higher than floating references. Three fitting seeds share one foundation/two cohorts.

[Current sequence, reasons, actual progress and prepared contracts](RECOVERY_HISTORY_SELECTOR_SEQUENCE_20261023.md).

<!-- recovery-history-selector-sequence-preparation-20261023:end -->

<!-- recovery-collection-execution-20261023:start -->

## Repaired-Q recovery collection,23 October2026

User authorized execution. Phase complete; 512/512 train +128/128 holdout. No WAM/head updates during collection. Same frozen repaired-Q native FP32; diagnostic C1 data excluded from fitting. [Execution record](RECOVERY_COLLECTION_EXECUTION_20261023.md). Run `/opt/data/private/qawm_assembly/runs/mini-recovery-collection-20261023-225802`.

<!-- recovery-collection-execution-20261023:end -->

<!-- recovery-history-execution-20261023:start -->

## Conditional history-proposal study,23 October2026

Phase complete_temporal_gate_failed; actual head steps 0, WAM steps0. Data ready=True, temporal gate=False; 0/20 conditional nominal cases. Three controls×three seeds, fixed1,500-step heads and unchanged repaired-Q FP32 planner. [Live protocol/results](RECOVERY_HISTORY_EXECUTION_20261023.md). Run `/opt/data/private/qawm_assembly/runs/mini-recovery-history-study-20261023-231330`.

<!-- recovery-history-execution-20261023:end -->


<!-- three-contribution-next-decisions-20261023-2327:start -->

## 23 October 2026 — latest short/long plan across three contributions

Reviewed completed C1 and raw recovery/history progress at 23:27 Asia/Shanghai.
C1 remains unproven: ordinary QAT mean SR80.21% versus decision QAT78.65%;
floating decision refinement also trails its ordinary control, and INT8 has no
established whole-policy latency/memory advantage. Collection has256/512 training
and0/128 holdout episodes; queued history study has0 actual head/WAM updates.
[Next decisions for C1 compression, C2 allocation and C3 learned recovery](THREE_CONTRIBUTION_NEXT_DECISIONS_20261023.md)
retain the existing conditional gates and order: controller/recovery decision,
compression qualification, final selector, independent confirmation. Failed
history gates skip fitting; future C1 diagnosis should isolate the added losses
and full-policy costs before expansion. C2 requires direct/fixed/matched-cost
controls; C3 needs qualified challenge evidence to become a methods claim.
Documentation only; no launch, process control, model promotion or frozen
protocol/source modification. Existing authorized jobs continue unchanged.

<!-- three-contribution-next-decisions-20261023-2327:end -->


<!-- qawm-training-architecture-documentation-20261023:start -->

## 23 October2026 — user-requested training process and latest architecture

Added [consolidated training process](../new_data/QAWM_TRAINING_PROCESS.md),
[latest architecture](../new_data/QAWM_LATEST_ARCHITECTURE.md), a folder index and
[hashed evidence snapshot](../new_data/QAWM_TRAINING_ARCHITECTURE_SNAPSHOT_20261023.json).
[Documentation audit](QAWM_TRAINING_ARCHITECTURE_DOCUMENTATION_20261023.md).
Verified four checkpoint hashes and module/head parameter totals; local links
and Markdown fences pass. The record distinguishes actual completed budgets
from lineage milestones and planned work: offline30k, earlier critic3k with1k
used downstream, world/value3,750 with3k used downstream, fixed-policy critic1k,
C1 18,000 main dynamics updates, historical two1,500-step selectors, current
conditional head0 and deferred repaired-Q selector0. Current reference remains
native FP32 repaired-Q1000, Q weight1, no head/selector. At23:38:14 collection
had320/512 train and0/128 holdout episodes; history study was waiting.
Random model tensors and historical privileged collector-data ancestry are
explicitly distinguished. No experiment, process or frozen artifact changed.

<!-- qawm-training-architecture-documentation-20261023:end -->

<!-- recovery-history-findings-20261024:start -->

## 24 October2026 — recovery collection complete; temporal screen rejected

Both jobs completed normally at00:06–00:08+08.512 training+128 prediction-holdout episodes; data gate passed with62/14 successful event episodes carrying H3 labels. History made heldout action MSE0.248% worse overall and0.175% worse on events, rather than the predeclared2% improvement, with worsening in both groups. All nine conditional head fits and their physical evaluations were skipped: head/WAM optimizer steps0, head evaluation episodes0. This is a negative linear prediction screen, not a physical history/recovery SR trial. Frozen source/cache/data hashes verified; unchanged repaired-Q1000 native FP32 remains the reference. Next recommendation: fixed native FP32 low/medium/high and direct-policy SR/cost qualification, then three-seed budget selection if useful, followed by precision/joint allocation. No new GPU job launched; original selector campaign remains deferred. [Results, limitations and next decision](RECOVERY_HISTORY_FINDINGS_NEXT_STEPS_20261024.md).

<!-- recovery-history-findings-20261024:end -->


<!-- qawm-conference-paper-details-20261024:start -->

## 24 October2026 — conference-paper details and filled evidence checklist

Created [paper details/checklist](../new_data/QAWM_CONFERENCE_PAPER_DETAILS.md)
with available methods, C1/C2/C3 evidence,16-package C1 SR/resource table,
separate critic/allocation panels, task/reward/sensing disclosures, hardware,
reproducibility, missing controls and figure/appendix requirements.
[Documentation record](QAWM_CONFERENCE_PAPER_DETAILS_20261024.md).
Recovery collection completed512 train/128 holdout; temporal gate failed
(overall−0.2484%, events−0.1755% relative MSE reduction), so zero proposal-head
fits/evaluations occurred. Current FP32 repaired-Q reference remains unchanged.
Preserved historical snapshots and added dated status amendments; clarified
C1's one selected-anchor bank/up-to64 pairs per update. Explicitly disclosed
the environment reward's seating term without adding retained-result tables.
Checked local links, Markdown fences and every C1 table field against raw
artifacts; primary TD-MPC2/InsertionWM/AutoMate reference pages verified.
No experiment launch, process control, code/model or frozen-artifact mutation.

<!-- qawm-conference-paper-details-20261024:end -->

<!-- recovery-head-trial-20261024:start -->

## 24 October2026 — user-authorized exploratory head trial

Phase complete; 9/9 fits, 13500/13,500 head steps, WAM steps0; 20/20 fresh nominal cases. User explicitly requested training/evaluation despite the negative temporal-prediction screen. Original gate remains failed; separate frozen trial compares three conditions×three seeds at step1,500 plus native FP32,128 fresh episodes/package. Unchanged H3/K512/I6, strict noisy input boundary and native supported score. [Live record](RECOVERY_HEAD_TRIAL_20261024.md). Run `/opt/data/private/qawm_assembly/runs/mini-recovery-head-trial-20261024-003632`.

<!-- recovery-head-trial-20261024:end -->

<!-- recovery-head-fit-diagnostics-20261024:start -->

## 24 October2026 — all nine exploratory heads fitted

All9 heads completed1,500 steps each,13,500 actual head Adam updates total, WAM updates0. All selected step1,500 checkpoints passed the source/hash/finite/parameter/Adam-counter audit. All-prefix holdout NLL improved in every seed, but event-only holdout NLL worsened in every seed. No checkpoint was filtered or changed; fresh nominal SR evaluation is running and will determine physical behavior. [Fit diagnostics and limits](RECOVERY_HEAD_FIT_FINDINGS_20261024.md).

<!-- recovery-head-fit-diagnostics-20261024:end -->

<!-- qawm-critical-review-20261024:start -->

## 24 October2026 — model improvements, missing evidence and experiment review

Created [critical review and bounded experiment queue](../new_data/QAWM_CRITICAL_REVIEW_AND_EXPERIMENT_PLAN_20261024.md)
and [documentation audit](QAWM_CRITICAL_REVIEW_20261024.md). Retains C1 compression,
C2 learned allocation and C3 recovery/robustness as hypotheses with distinct
controls. C1 teacher agreement improves while SR falls, and its decision
diagnostics use only four banks/checkpoint. Priorities: interpret the existing
head trial, qualify fixed FP32 budgets, diagnose full-call costs and C1 losses,
then conditional selector/recovery studies and independent confirmation.
Latest separate head fits:9/9,13,500 head updates, WAM0; physical comparison
in progress,1/20 cases at00:45:27. Event holdout NLL worsened in every fitting seed; this is
not a physical recovery result. Updated index and dated consolidated-document
status, preserving the original failed temporal screen and frozen artifacts.
Validated local links/numerical summaries. Documentation only; no new job,
process control, source mutation or model promotion.

<!-- qawm-critical-review-20261024:end -->

<!-- recovery-head-SR-results-review-20261024:start -->

## 24 October2026 — all exploratory head SR evaluations complete

All20 cases/1,280 episodes completed,128 per package; all input/socket/immutability/100 synchronized-call/parameter audits passed, zero case failures. Baseline104/128 (81.25%); current-only masked107/111/102 (83.33% mean), capacity100/103/103 (79.69%), history104/106/97 (79.95%). History loses to masked current-only in all three matched seeds (net−3,−5,−5), with no reliable advantage over the capacity control. Current-only masked baseline net+3,+7,−2 is a confirmation candidate, not a promoted model or established broad improvement. Resource profiles complete for9/10 packages at review. Recommend finishing resources, then baseline/all-three-masked confirmation on four fresh64-episode groups (256/package,1,024 total), followed by freezing the controller before compression/selector labels. Confirmation is proposed, not launched; no best-seed promotion. [Results, limits and next sequence](RECOVERY_HEAD_SR_FINDINGS_NEXT_STEPS_20261024.md).

<!-- recovery-head-SR-results-review-20261024:end -->

<!-- recovery-head-final-completion-20261024:start -->

## 24 October2026 — head campaign and resource audits complete

Completed normally03:32:36+08:00:9 fits/13,500 head updates,WAM updates0;20 physical cases/1,280 episodes; 10 resource packages/40 fresh workers;267 guards verified. Post-completion review verified61 successful nonoverlapping worker intervals with idle-GPU admission. Native FP32 baseline81.25%/39.45ms; masked current-only 83.33% mean/39.72ms; capacity79.69%/39.86ms; history79.95%/40.15ms. No demonstrated history, latency or memory advantage. Current-only masked is a modest and seed-inconsistent confirmation candidate, not a promoted checkpoint. Next recommendation: baseline versus all three current-only heads on four fresh64-episode groups (256/package,1,024 total), then decide/freeze the controller before selector labels. GPU idle; confirmation and selector are not launched. [Final results and next sequence](RECOVERY_HEAD_SR_FINDINGS_NEXT_STEPS_20261024.md).

<!-- recovery-head-final-completion-20261024:end -->

<!-- frozen-controller-selectors-20261024:start -->

## 24 October2026 — controller frozen; selector campaign

Phase complete; collection72/72, fresh evaluation46/46, selector steps13500/13,500, WAM/head/compression updates0. User froze the unchanged repaired-Q1000 reference without an unconfirmed head and authorized budget/precision/joint selector training. Fresh384/128 paired contexts and128 test episodes per23 packages; three fit seeds/family. Qualified engines and compatible complete historical profiles reused read-only. [Live campaign](FROZEN_CONTROLLER_SELECTORS_20261024.md). Run `runs/mini-frozen-controller-selectors-20261024-040407`.

<!-- frozen-controller-selectors-20261024:end -->

<!-- frozen-selector-renderer-recovery-20261024:start -->

## 24 October2026 — selector supervisor repaired; completed work preserved

A broad [Error] log matcher interrupted INT8-low training acquisition at decision100 before finalization. Only the exact renderer frame-discard diagnostic is exempted in a versioned supervisor wrapper; all recorder validity checks remain. Twelve completed cases/768 episodes, 11 static packages and locked costs are preserved. One bounded same-group infrastructure retry; original deadline and frozen controller unchanged. Phase:complete. [Live campaign](FROZEN_CONTROLLER_SELECTORS_20261024.md).

<!-- frozen-selector-renderer-recovery-20261024:end -->

<!-- frozen-selector-completed-findings-20261024:start -->

## 24 October2026 — selector campaign complete; no learned-allocation advantage established

Completed19:03:31+08:00:9 fits/13,500 selector Adam updates,4,608 collection episodes,2,944 fresh SR episodes,23 packages/92 profile records; WAM/head/compression updates0. Native FP32-high111/128(86.72%,38.80ms), fixed FP16-low107/128 (83.59%,14.99ms), direct prior103/128(80.47%,1.74ms). Budget seeds100/103/102 (mean79.43%,28.10ms), precision104/99/102(79.43%,38.28ms), joint99/101/100 (78.13%,27.07ms). Matched mixtures98/106/105; no clear learned-allocation benefit. Three fits share one foundation/two test cohorts; no pooled independence or SR-equivalence claim. All300 guards/118 cases/92 profiles/197 sequential worker intervals verified. Keep the controller; diagnose selector/backend sensitivity and propose fresh fixed-baseline confirmation. No new job launched. [Findings and next decision](FROZEN_SELECTOR_FINDINGS_NEXT_STEPS_20261024.md).

<!-- frozen-selector-completed-findings-20261024:end -->

<!-- selector-variant-checkpoint-scope-correction-20261024:start -->

## 24 October2026 — selector variant and checkpoint scope correction

The user clarified the intended fixed-INT8 learned-budget family. The original deferred protocol had INT8-low/medium/high, but the assistant substituted FP32 in the completed frozen-controller campaign. Preserve FP32 as an extra arm; INT8-budget-only remains missing. All9 fixed combinations, precision/joint families,3 mixtures and2 reference controls did run(23 packages). All27 saved selector checkpoints at250/750/1500 have verified hashes and holdout BCE; only9 selected250 checkpoints received physical SR. Each fit still executed 1,500 updates. Proposed next: missing INT8 budget arm from existing train/holdout data, followed by a predeclared checkpoint ablation with untouched final confirmation. No new training/evaluation launched by this inventory. [Inventory](SELECTOR_VARIANTS_CHECKPOINT_INVENTORY_20261024.md).

<!-- selector-variant-checkpoint-scope-correction-20261024:end -->

<!-- int8-selector-checkpoint-study-20261024:start -->

## 24 October2026 — missing INT8 budget arm and checkpoint ablation

Phase isolated_profile; new selector steps4500/4,500; profiles20/59; development0/118; final0/108. Four families and all three seeds at250/750/1500. Reuse original training/holdout data and27 saved checkpoints; controller unchanged. Two fresh development groups and four reserved final groups; common-update selection locked before final. [Live study](INT8_SELECTOR_CHECKPOINT_STUDY_20261024.md). Run:`/opt/data/private/qawm_assembly/runs/mini-int8-selector-checkpoints-20261024-202226`.

<!-- int8-selector-checkpoint-study-20261024:end -->

<!-- joint-light-selector-comparison-20261024:start -->

## 24 October2026 — Joint selector light;128 episodes in each stage

Phase profiling_early250_750; Joint-light updates4500/4,500; INT8-budget4,500 updates preserved. Five families×3 seeds×3 updates:45 selector checkpoints, 15 mixtures,11 fixed/reference controls. Profiles21/71; development0/142;final0/62. Both panels use128 episodes/package. User-requested six-option low/high joint family; assistant-added256-final plan superseded before any SR. Source worker drained and completed progress preserved. Controller frozen. [Live comparison](JOINT_LIGHT_SELECTOR_COMPARISON_20261024.md). Run:`/opt/data/private/qawm_assembly/runs/mini-joint-light-selector-20261024-211256`.

<!-- joint-light-selector-comparison-20261024:end -->

<!-- early-checkpoint-order-20261024:start -->

## 24 October 2026 — all 250/750 evaluations before 1,500

User requested a global early-checkpoint barrier. The five-family Joint-light successor completes all51 controls/early packages on both development groups (102 cases/6,528 episodes) before the20 late packages (40 cases/2,560 episodes). Both development and independent final use128 episodes/package. All45 scope, barrier, provenance and recovery checks passed. Joint light completed4,500 new selector updates; completed INT8-budget4,500 updates and source profiles remain preserved. Controller frozen. [Live comparison](JOINT_LIGHT_SELECTOR_COMPARISON_20261024.md).

<!-- early-checkpoint-order-20261024:end -->

<!-- selector-reuse-completed-evaluations-20261024:start -->

## 24 October2026 — reuse23 completed packages; evaluate only48 missing packages

Phase paused_by_user; training complete, zero further updates. Reuse46 cases/2,944 episodes; new development58/96 cases; independent final0/62. Historical test groups become inspected development, with matched raw-reset references; fitting remains training-only. Complete28 missing250/750 packages before20 at1500. Both stages128/package. [Live comparison](JOINT_LIGHT_SELECTOR_COMPARISON_20261024.md).

<!-- selector-reuse-completed-evaluations-20261024:end -->


## 24 October 2026: new-model architecture/training documentation and results consolidation

Documentation-only review at 2026-10-24T21:50:47+08:00 (Asia/Shanghai), requested by the user. Updated
[architecture](../new_data/QAWM_LATEST_ARCHITECTURE.md),
[training details](../new_data/QAWM_TRAINING_PROCESS.md) and
[paper checklist](../new_data/QAWM_CONFERENCE_PAPER_DETAILS.md). The
[organized results ledger](QAWM_NEW_MODEL_RESULTS_LEDGER_20261024.md) consolidates14 studies,
129 SR rows and71 exact-package standalone profiles, with every three-seed SR and mean,
separate B1/B64 timing scopes and507 original source artifacts (plus fit/code provenance).
Older document versions are preserved in `Mini/new_data/planning-snapshots/documentation-refresh-20261024-215047`.

Reference remains repaired-Q1000 native FP32/no head: latest selector-panel111/128;
FP16-low107/128 and direct103/128. All15 current selector fits/22,500 updates/45 saves
are complete; current amended71-package development reuses23 completed results, then
plans31 fresh final packages×128. Completed C1/head/original-selector outcomes and
failed earlier recipes stay visible. No model/process/protocol/source/checkpoint was
changed and no GPU work launched by this documentation update.

<!-- user-stop-action-chunk-selector-20261025:start -->

## 25 October2026 — all running/queued experiments stopped; action/chunk selector proposal

User requested list and stop of all running/waiting workspace experiment jobs. Stopped selector watchdog/coordinator/case/Isaac/actor, queued Smol baseline, and five terminal monitors using PID+creation-time identities. No automatic restart. GPU has no compute clients and0% utilization; shared lease is free. Preserved45 selector checkpoints, all71 resource packages/284 records,58 completed new development cases plus46 reused cases. All250/750 cases completed;two1500 cases completed;38 new development and62 final cases remain paused. Interrupted1500 case retained/excluded. Proposed fixed-INT8 budget allocation every5 actions first,then every action,with new causal features and training-only sequential actor/critic data; old episode labels do not train arbitrary mid-episode budget decisions. No new job launched. [Plan and stop record](ACTION_CHUNK_BUDGET_SELECTOR_PLAN_20261025.md). Stop audit:/opt/data/private/qawm_assembly/runs/mini-user-stop-20261025-063922/audit.json

<!-- user-stop-action-chunk-selector-20261025:end -->

<!-- sequential-budget-PPO-20261025:start -->

## 25 October2026 — sequential INT8 allocation; reuse controls,skip episode PPO

Phase complete;PPO768/768;controller0. Only5/1-action allocation×three seeds. Six identical controls/768 episodes reused;12 new packages×128=1,536 SR episodes on the same inspected development groups. New cohorts{'normalization': 2, 'holdout_diagnostic': 2, 'PPO_training': 24, 'evaluation': 24};no new refresh100 PPO. Smol gated after complete study. [Live study](SEQUENTIAL_BUDGET_PPO_20261025.md).

<!-- sequential-budget-PPO-20261025:end -->

<!-- smol-deferred-after-sequential-20261025:start -->

## 25 October2026 — Smol deferred behind the entire sequential study

User requested no interference with current PPO. The original service waiter was retired without starting a simulator. Its replacement reads completion/status/PID records only while PPO is active,holds no GPU lease,and makes no policy or GPU probe. Actual Smol starts only after complete study audit,watchdog completion,owned process exit,idle GPU and qualified external policy. Native supervisor rechecks the shared lease and idle GPU before start. Study failure/pause never releases Smol. [Revised experiment](SEQUENTIAL_BUDGET_REUSE_REVISION_20261025.md).

<!-- smol-deferred-after-sequential-20261025:end -->

<!-- baseline-four-model-recovery-20261025:start -->

## 25 October 2026 — four-baseline queue replaces the Smol-only waiter

At 13:09, the user-authorized Smol-only waiter cancellation was verified. Its records were preserved; the active sequential study was untouched. A new CPU-only four-model queue is live behind that study, with the original two paired reset groups and balanced order. Local inference now has separate kernel memory limits and serialized admission. Zero baseline SR episodes are complete. Pi0/Pi0.5 RPC qualification, all SR results, standalone profiles and the final Feishu update remain pending. [Recovery scope and evidence](BASELINE_FOUR_MODEL_RECOVERY_20261025.md).

<!-- baseline-four-model-recovery-20261025:end -->


## 25 October2026: refreshed new-model documentation and results ledger

Documentation-only continuation at 2026-10-25T13:30:47+08:00. Updated architecture/training/paper checklist
and [organized results ledger](QAWM_NEW_MODEL_RESULTS_LEDGER_20261024.md) with all completed250/750 episode-selector
results, two partial1500 cohorts, and the completed portion of sequential cadence5/1 PPO.
Episode study remains paused_by_user; no resume is triggered. All six sequential
PPO fits/768 Adam steps and all18 resources are complete; inspected development
evaluation continues. Full128-episode rows and partial64-episode cohorts stay separate;
all three seeds/mean SR and matching B1/B64 scopes are retained. Earlier24 October
document versions are archived under `Mini/new_data/planning-snapshots/documentation-refresh-20261025-133047`. This change launches
no GPU work and modifies no runtime, checkpoint, frozen protocol or active guard source.

<!-- sequential-budget-PPO-results-20261025:start -->

## 25 October2026 — sequential PPO complete;previous episode allocation remains stronger

Completed2026-10-25T13:54:58.438093+08:00. PPO5 SR79.69% at28.11ms;PPO1 SR80.73% at32.97ms;three-seed means,128 episodes per fit. Existing INT8 episode250:81.77%/24.77ms;750:83.85%/25.56ms. All timings are standalone batch1 steady full calls. Six new fits/768 updates,12 new SR packages/1,536 episodes;six controls/768 episodes reused. No mean SR/latency improvement,previously inspected development groups,no promotion. [Full comparison](SEQUENTIAL_BUDGET_RESULTS_COMPARISON_20261025.md).

<!-- sequential-budget-PPO-results-20261025:end -->


## baseline-machinelearning-serving-20261025

At the user request, Pi evaluation serving moved from Product to MachineLearning. Both frozen checkpoints and native source hashes were verified there. The new queue waits for an idle MachineLearning GPU under existing leases and uses AIMAX only for simulation. Prior first-case startup failure and its 16 GiB RSS guard are preserved; the versioned retry uses 24 GiB owned RSS with 8 GiB protected-memory headroom. No scored cohort is complete. See [MachineLearning serving and recovery](BASELINE_MACHINELEARNING_SERVING_20261025.md) for checkpoint paths, actual order, guard details and remaining work.


## baseline-product-serving-restored-20261025

The user chose Product inference while MachineLearning continues training. The ML waiting queue was stopped without launching inference; product-v3 now performs fresh RPC qualification before the same AIMAX simulator cases. Existing training and frozen snapshots are preserved. See the latest section of [the serving record](BASELINE_MACHINELEARNING_SERVING_20261025.md). No scored result yet.

<!-- sequential-selector-next-diagnosis-20261025:start -->

## 25 October2026 — near-uniform PPO actor;training qualification before expansion

Read-only final-actor CPU inference on last TRAINING rollout features showed entropy1.0848–1.0977 versus uniform1.0986 and mean maximum budget probability0.348–0.396. The32×64 minibatch visits/round cover1.6 nominal passes at cadence5 but0.32 at cadence1. These observations motivate optimization/decision-rule diagnosis;they do not establish a bug or convergence. Proposed sequence:training/holdout audit,one bounded stronger5-action pilot,conditional three-seed replication,then precision-only/joint studies. Reuse unchanged fixed references,no new100-action PPO and no automatic launch. [Diagnosis and plan](SEQUENTIAL_SELECTOR_TRAINING_DIAGNOSIS_NEXT_STEPS_20261025.md).

<!-- sequential-selector-next-diagnosis-20261025:end -->

<!-- budget-full-epoch-pilot-20261025:start -->

## 25 October2026 — stronger five-action PPO,conditional replication

Phasecomplete;PPO1280/1280;controller0. Separate bounded1,024-episode pilot,four full epochs/round,new validation sampled/greedy audit;replication depends only on predeclared holdout utility/learning screen. Completed cohorts{'PPO_training': 16, 'pilot_validation': 10, 'evaluation': 2}. Old results and paused Smol unchanged. [Live pilot](BUDGET_FULL_EPOCH_PPO_PILOT_20261025.md).

<!-- budget-full-epoch-pilot-20261025:end -->

<!-- budget-full-epoch-findings-20261025:start -->

## 25 October 2026 — full-epoch PPO pilot complete, expansion gate failed

Completed at18:30 Shanghai:1,024 training episodes,1,280 actual Adam updates,640 validation episodes,128 development episodes,four profiles andzero controller updates. New five-action INT8 PPO:101/128 SR(78.91%),23.69ms mean,39.19ms p95. Validation greedy104/128 versus uniform106/128 with4.49% more normalized compute,so conditional replicas and precision/joint expansion were not launched. Eleven unchanged controls reused; no prior episodes repeated. GPU idle and SmolVLA remains paused. [Results and interpretation](BUDGET_FULL_EPOCH_PPO_FINDINGS_20261025.md).

<!-- budget-full-epoch-findings-20261025:end -->

<!-- sequential-budget-mean-table-presentation-20261025:start -->

## 25 October2026 — requested SR/latency table now uses PPO means only

Updated the Mini/new_data comparison and Mini/doc mirror to11 fixed/reference rows plus2 PPO means. Previous episode-budget selectors and individual seed rows are excluded from this presentation. PPO every5:79.69%/28.11ms mean/38.22ms mean p95;every1:80.73%/32.97ms/40.32ms. Raw per-seed CSV/JSON and the prior detailed Markdown are preserved. [Current table](SEQUENTIAL_BUDGET_RESULTS_COMPARISON_20261025.md).

<!-- sequential-budget-mean-table-presentation-20261025:end -->

<!-- low-high-PPO-preparation-20261025:start -->

## 25 October2026 — old/new PPO low/high preparation;GPU held

Phasestage1_complete_awaiting_third_seed_review;GPU heldFalse;PPO2944/4,224,controller0. Both original256-episode/128-update and full-epoch1,024-episode/1,280-update schedules,three matched seeds each,fixedINT8,two-choice low/high,five-action allocation. Fresh binary actors;unchanged fixed results reused. No automatic start. [Prepared protocol](LOW_HIGH_OLD_NEW_PPO_PREPARATION_20261025.md).

<!-- low-high-PPO-preparation-20261025:end -->


## 25 October2026: user-requested completed baseline package evaluation

All68 checkpoint payloads verified; Smol final20k and validation8k have native14D RGB/state adapters, preserved BF16/FP32 weights/processors,50-action native chunks. Best8k passed full64-context/100-action repeat/order invariance and exact native pipeline parity.128 inspected development episodes/package and3 isolated timing +1 memory worker/package are prepared. Pi0.5 final30k awaits the original pinned camera/data adapter sources; no guessed mapping is admitted. See [live evaluation](BASELINE_COMPLETED_PACKAGE_EVALUATION_20261025.md). Other experiments remain preserved.


## 25 October2026: completed-package native I/O qualification and research priorities

Both SmolVLA checkpoints passed64 contexts×100 actions, repeat/order invariance, exact native processing/action parity, and unchanged-weight fingerprints. Native save-schema v2 preserves the original artifacts and deadline; standalone profiles precede128-episode SR for each. Pi0.5 payload/norm widths and ten native source hashes are verified, while exact camera/data adapters are pending. [I/O audit](BASELINE_INPUT_OUTPUT_AUDIT_20261025.md). The [latest short/long plan](QAWM_SHORT_LONG_PLAN_AFTER_LATEST_RESULTS_20261025.md) records the completed full-epoch PPO pilot failed its conditional replication gate; no precision/joint/history expansion is launched by that recommendation.


## 25 October2026: native Smol package evaluation complete; pi0.5 pending

At 2026-10-25T21:40:13+08:00, validation-selected8k completed75/128 (34/64 and41/64;58.59%); final20k
completed91/128 (41/64 and50/64;71.09%). Both fitting seed1000. All four cohorts
passed paired resets, effective inputs, frozen parameters/processors,100 actions and
stationary socket; zero new training. Three isolated timing plus one separate memory
worker per checkpoint completed. True native50-action predictions averaged209.721ms
(8k) and197.839ms (20k); all-call averages6.705/6.475ms include queue reuse. These
must not be called6ms neural predictions.14D VLA input versus42D WAM is disclosed.
All267 frozen source guards unchanged; coordinator/observer exited and GPU idle.
pi0.5 native index29999/30k remains unmeasured pending original camera/data adapters.
Overall request is2/3 packages complete. [Report](BASELINE_COMPLETED_PACKAGE_EVALUATION_20261025.md)
and Study17 of the [results ledger](QAWM_NEW_MODEL_RESULTS_LEDGER_20261024.md) contain
source evidence; [short/long plan](QAWM_SHORT_LONG_PLAN_AFTER_LATEST_RESULTS_20261025.md)
records the recommended next research sequence.

<!-- low-high-PPO-start-20261025:start -->

## 25 October 2026 — low/high old/new PPO execution authorized

User “do it” released the preparation hold; started21:55:52 Shanghai on an idle GPU with the shared lease free. Same frozen protocol:old256 episodes/128 updates and new1,024 episodes/1,280 updates per seed,three seeds each,fixedINT8,five-action low/high only. Nine changed learned/random packages get128 development episodes each;eight unchanged references reused. Existing studies and paused SmolVLA preserved. First end-to-end check22:03:64 training episodes,32 actual updates,all100 actions/20 refreshes,noisy-input/stationary audits passed,controller hash unchanged;round2 started. [Execution and monitor](LOW_HIGH_OLD_NEW_PPO_EXECUTION_20261025.md).

<!-- low-high-PPO-start-20261025:end -->


## baseline-package-pi0-and-adapters-20261025

Added completed pi0 checkpoint 29999 (30,000 updates) and original pinned pi0.5/Pi0 adapters to the AIMAX completed-baseline package. New files passed transfer and readback hashes; CPU adapter inspection passed. This is artifact delivery, not resumed evaluation. Diffusion Policy remains excluded while retraining. See [checkpoint package index](COMPLETED_BASELINE_CHECKPOINT_PACKAGE_20261025.md).


<!-- adhesion-pick-place-plan-20261025 -->

## 25 October 2026 — adhesion-aware micro pick-and-place proposal

User clarified the research objective: overcome microscale adhesion during both grasping and placement, potentially with a new pick-and-place scene. Prepared a [staged plan](CONTACT_BELIEF_WORLD_MODEL_PLAN_20261025.md) covering source/finger/destination adhesion, physical and sensor feasibility, new finger control, local exploration, recurrent contact beliefs, learned prediction and MPC, and full-cycle evaluation. Table-assisted peeling is one possible discovered strategy, not a scripted requirement. Existing insertion/selector results are preserved; no new collection, training, evaluation or process changes were made for this proposal.


## baseline-package-act-three-seeds-20261025

Added completed ACT seeds 0, 1 and 2 to the existing AIMAX completed-baseline package: six final/validation-best checkpoints, original pinned source/adapters, normalization, backbone construction cache and loading documentation. Every seed completed 2,000 epochs and 1,050,000 updates. All transferred files passed stream and destination readback SHA-256. Package delivery only; this task did not start training or simulator evaluation. Diffusion Policy remains excluded while retraining. See [checkpoint package index](COMPLETED_BASELINE_CHECKPOINT_PACKAGE_20261025.md).


<!-- adhesion-pick-place-training-spec-20261025 -->

## 25 October 2026 — pick-and-place architecture and training specification

Expanded the [adhesion-aware pick-and-place plan](CONTACT_BELIEF_WORLD_MODEL_PLAN_20261025.md) with proposed module dimensions, observation/action contracts, posterior versus imagined belief transitions, visual-evidence targets, loss definitions, reward/value training, optimizer defaults and freeze/unfreeze stages. Specifies training/holdout/development separation and bounded per-optimizer update accounting. All settings remain proposed pending scene qualification; no model was implemented or training launched. The new_data mirror is identical.


## 26 October2026: all packaged baseline evaluation queued after active PPO

Prepared `/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261026-015400`:ACT validation-best/final for3 seeds, both Smol checkpoints with execute1, pi0/pi0.5 finals;10 packages×128 episodes,3 timing+1 memory worker/package. Current low/high PPO whole-job exit, canonical GPU lease and idle preflight precede all GPU work. Original sources/checkpoints and previous execute50 results are preserved. Native input/output parity gates precede SR; no new training or test-based selection. [Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).

<!-- low-high-IO-recovery-20261026:start -->

## 26 October2026 — low/high PPO watchdog I/O recovery;progress preserved

Overnight shared-filesystem EIO in watchdog budget lookup stopped the run around02:02–02:03. All32 completed cohorts/2,048 training episodes and1,984 actual updates revalidated;four completed fits retained. Only the interrupted new seed202610812 round5/action70 cohort is eligible for one same-group infrastructure retry. No outcome-based retry or completed work rerun. Local deadline/ownership/log caching and independent guardian added through versioned wrappers;model/training sources,all old guards,original98-attempt cap and21:56:03 Shanghai deadline unchanged. Ten CPU recovery tests passed,including real process isolation. [Recovery evidence and live monitor](LOW_HIGH_PPO_IO_RECOVERY_20261026.md).

<!-- low-high-IO-recovery-20261026:end -->

<!-- low-high-two-seed-evaluation-first-20261026:start -->

## 26 October2026 — evaluate first two PPO seeds;third held

Phasestage1_complete_awaiting_third_seed_review;PPO2944/2,944,controller0. User requested finish new seed2 then direct SR/latency evaluation before considering seed3. No active cohort discarded;completed old3/new checkpoints preserved. Two matched seeds/family,six changed packages ×128 development episodes;fixed results reused. Diagnostic holdout deferred. Third new-PPO seed requires later user decision;adaptive extension remains exploratory. [Live two-seed comparison](LOW_HIGH_PPO_TWO_SEED_EVAL_FIRST_20261026.md).

<!-- low-high-two-seed-evaluation-first-20261026:end -->

<!-- low-high-evaluation-startup-recovery-20261026:start -->

## 26 October2026 — one pre-policy simulator-startup retry

Native std::system_error/Invalid argument stopped the first second-group random cohort before the policy launched. No partial outcomes exist;one outcome-independent same-group retry,all384 completed evaluation episodes and2,944 updates retained. Strict fatal checks and original deadline unchanged;third new seed held. [Current comparison](LOW_HIGH_PPO_TWO_SEED_EVAL_FIRST_20261026.md).

<!-- low-high-evaluation-startup-recovery-20261026:end -->


<!-- all-baseline-user-pause-and-start-control-20261026 -->

## 26 October2026: packaged baselines paused; manual start command prepared

At 2026-10-26T14:13:44+08:00,user requested pause. The earlier waiter had already stopped before GPU admission on shared-filesystem EIO;0 SR episodes/profiles started. Marked paused,disabled automatic restart,preserved failure evidence,and left the completed PPO study untouched. Revised launcher has local control mirrors,I/O retries,busy/free admission and duplicate-start prevention;CPU tests passed. No replacement queue was started. [Manual start/pause instructions](BASELINE_EVALUATION_START_PAUSE_20261026.md).


<!-- low-high-only-results-comparison-20261026 -->

## 26 October 2026 — low/high-only results export

Created [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) and an identical Mini/new_data mirror at 2026-10-26T14:31:06+08:00. Nine completed rows: six fixed precision–budget low/high combinations, native FP32 high, direct learned prior and old-PPO low/high (two evaluated fitting seeds,128 episodes per seed). Old-PPO mean SR80.859375%,mean standalone latency27.204015ms,mean seed p9541.411907ms. Excluded all three fixed medium rows and the prior cadence5/cadence1 three-budget PPO rows because medium was selectable. Preserved original tables,exports and frozen artifacts. Source hashes and raw records are linked;no additional training,evaluation or process changes. Next presentation uses high/low-only rows;development and two-seed limitations remain disclosed.


<!-- low-high-budget-precision-labels-20261026 -->

## 26 October 2026 — explicit budget and precision labels

At 2026-10-26T14:41:30+08:00,added budget and precision/backend columns to [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) and its identical Mini/new_data mirror. All nine rows label fixed low128/2,high512/6, learned low/high or no MPC search;precision distinguishes TensorRT dynamics from native FP32. Old PPO remains fixed INT8 and the direct prior has no applicable MPC budget. Verified all existing SR,success counts and latency values are unchanged. Next presentation uses these explicit labels;no experiment or process changes.

<!-- old-PPO-FP32-lowhigh-20261026:start -->

## 26 October2026 — old PPO FP32 low/high training and evaluation

Phasefailed;selector updates160/256,controller0;two matched old-recipe seeds,256 training episodes/128 updates each,then128 development episodes/package. Strict TensorRT FP32 low/high,shared frozen engine,causal noisy-input contract;fixed results and completed INT8 mean reused. Six-hour hard deadline and exclusive GPU workers. Third seeds and paused baselines unchanged. [Live protocol and results](OLD_PPO_FP32_LOW_HIGH_20261026.md).

<!-- old-PPO-FP32-lowhigh-20261026:end -->


## baseline-package-DP-paused-best-last-20261026

Added DP validation-best (91,515 updates) and last-before-pause (189,131 updates) checkpoints plus original pinned loading dependencies to the AIMAX baseline package. The configured EMA validation-loss rule paused the run before its 1M update target; this is explicitly recorded and is not a completed-budget claim. Both full checkpoints and all source files passed transfer and destination readback hashes. No training/resume or simulator evaluation was launched. See [package index](COMPLETED_BASELINE_CHECKPOINT_PACKAGE_20261025.md).


<!-- old-PPO-FP32-user-stop-20261026 -->

## 26 October 2026 — FP32 old-PPO stopped by user

At 2026-10-26T15:55:31+08:00,user stopped the FP32 arm and requested completion of the third original INT8 old-PPO low/high seed instead. All FP32 owned processes were already stopped after native simulator startup failures;320 training episodes and160 optimizer updates remain saved. No FP32 evaluation result exists. Completed first two INT8 seed results and the trained third checkpoint are preserved;next work is missing third-seed SR and standalone profiles.


<!-- old-PPO-third-seed-training-only-20261026 -->

## 26 October2026 — original old-PPO third seed:training only

At 2026-10-26T16:23:33+08:00,user clarified training first,no evaluation. Validated all three original INT8 old-PPO final checkpoints:each256 training episodes,round4 and128 actual Adam steps,including optimizer-state counters. Seed202610813 was already saved25 October23:20:25 Shanghai;no retraining is needed. No third-seed evaluation root,pointer,worker or result exists. Removed the unused evaluation-launcher drafts from the superseded request. Third-seed evaluation is held;the comparison remains a two-seed evaluation mean. FP32 remains stopped with saved progress preserved;new-PPO seed3 remains held. Next decision:explicit user authorization for old-PPO seed3 evaluation. [Training status and current table](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md).

<!-- old-PPO-INT8-third-eval-20261026:start -->

## 26 October2026 — evaluate trained third INT8 old-PPO seed

Phasecomplete;new SR128/128,profiles4/4,new updates0. First two seed results reused;fixed INT8 low/high,every5 actions. FP32 stopped,new-PPO seed3 held. Original deadline retained. [Live progress](OLD_PPO_INT8_THIRD_SEED_EVAL_20261026.md).

<!-- old-PPO-INT8-third-eval-20261026:end -->


<!-- old-PPO-INT8-third-eval-completion-20261026 -->

## 26 October2026 — original INT8 old-PPO third-seed evaluation complete

Completed17:01:48 Shanghai;verified2026-10-26T17:03:43+08:00. Added128 missing episodes and3 standalone timing workers plus1 memory worker. First two seed results/resources reused;no training or fixed-control rerun. Three-seed mean:SR80.989583%,mean latency30.209035ms,mean seed p9542.529926ms;SR sample SD0.451055 percentage points,128 episodes per fitting seed. Low/high-only table and mirror updated. All frozen source/model/result hashes and original source-file hashes verified. This adaptive three-seed comparison is on inspected development groups,not fresh confirmation. FP32 stays stopped,new-PPO third seed held. Next:review completed evidence before further runs. [Completion report](OLD_PPO_INT8_THIRD_SEED_EVAL_20261026.md).

<!-- old-PPO-latency-audit-20261026:start -->

## 26 October2026 — verify old-PPO third-seed latency

User reported concurrent processes during the completed third-seed panel. Repeat only three standalone latency workers for the unchanged INT8 old-PPO low/high checkpoint;reuse SR,first-two-seed resources and separate memory profile. Freeze external GPU process/memory/coverage validity rules before rerunning;one ownership-based retry per repetition,never timing-based selection. Original profiles and deadline remain unchanged. FP32 stopped,new-PPO seed3 held. [Audit](OLD_PPO_LATENCY_AUDIT_20261026.md).

<!-- old-PPO-latency-audit-20261026:end -->

<!-- old-PPO-latency-audit-complete-20261026 -->

Completed17:18:32 Shanghai. Corrected observer protocol:three valid first attempts,4,752 steady timing calls,no detected foreign GPU PID,no monitoring gap above2s. Three-seed mean latency30.209035→29.499796ms;mean seed p9542.529926→41.207479ms. SR80.989583% unchanged;reuse both earlier seed resources and separate memory profile. Original timings/reports preserved. Superseded observer-only attempt stopped without accepted timing;NVML driver-context accounting and host/container PID mapping corrected in a new version before accepting results. CPU observer/aggregation checks:8passed. No training or new SR episodes;FP32 stopped,new-PPO seed3 held. [Audit](OLD_PPO_LATENCY_AUDIT_20261026.md).

<!-- old-PPO-precision-high-20261026:start -->

## 26 October2026 — old-PPO precision selector at fixed high budget

User authorized training/evaluation. Two fitting seeds first,each256 on-policy training episodes/128 actual Adam updates and128 development episodes. INT8/FP16/FP32 dynamics selection refreshes every5 actions;all choices fixed high K512/I6/H3. Same frozen repaired-Q1000/no-head controller and causal RGB/noisy42+previous precision+elapsed+planner memory. New training rollouts;matched prior old-PPO training reset groups;training-only statistics with identity normalization for previous-precision slots. Fixed round4/greedy deployment. Completed fixed controls reused,no fixed SR reruns. Three audited timing workers plus separate memory worker per seed. CPU contract/update/boundary/observer checks:9passed. GPU qualification passed for all three fixed precisions and all six switching directions;first training cohort launched. Six-hour launch deadline and owned cleanup;old FP32 budget job remains stopped,new-PPO seed3 held,paused Smol unchanged. [Live training/evaluation](OLD_PPO_PRECISION_HIGH_20261026.md).

<!-- old-PPO-precision-high-20261026:end -->

<!-- old-PPO-precision-results-20261026 -->

Completed old-PPO precision-only high-budget comparison:2seeds,512 training episodes/256 selector updates total,128 development episodes per seed,8 standalone profiles. Mean SR80.078125%,latency38.059386ms,mean seed p9539.948674ms. No controller updates or fixed-control reruns;third seed remains held. Raw results frozen at `runs/mini-old-PPO-precision-high-20261026-173408/comparison-report.json`.

<!-- old-PPO-joint6-launch-20261026 -->

## 26 October2026 — old-PPO joint precision/low-high follow-up

User authorized the joint selector after precision-only. Six choices:INT8/FP16/FP32×low128/2 orhigh512/6,every5 actions. Two seeds first;per seed256 new training episodes/128 actual updates and128 development episodes. Actor579→64→6,37,638 parameters;critic37,313. Previous joint configuration is causal onehot6;other training normalization reused. Controller frozen,no new teacher,coded recovery or medium. Whole precision study must complete before GPU admission;it is already complete and GPU was idle at launch. Fixed/precision/budget results reused. CPU tests12passed. GPU admission passed all six fixed choices and30 directed switches;the first joint training cohort launched. Six-hour launch deadline,owned cleanup,serial standalone profiles with external GPU monitoring;third joint seed held for review. [Live joint training/evaluation](OLD_PPO_JOINT_LOW_HIGH_20261026.md).

<!-- future-two-job-training-preference-20261026 -->

User prefers trying two concurrent training jobs in future campaigns when GPU/CPU/RAM/simulator resources allow. Use a bounded throughput/resource pilot with unchanged per-fit experiment settings and coordinated admission;keep evaluation and primary latency/resource profiling serial and isolated. Current joint-selector execution and frozen source/protocol files are unchanged. [Recorded preference](CONCURRENT_TRAINING_PREFERENCE_20261026.md).

<!-- old-PPO-joint6-results-20261026:start -->

## 26 October2026 — completed old PPO joint comparison

Both fitting seeds trained256 episodes/128 updates and evaluated128 episodes each;mean SR80.47%,latency20.87ms,mean seed p9538.92ms. All unchanged references reused;no controller updates or medium budget. Third seed held for review. [Full results and limitations](OLD_PPO_JOINT_LOW_HIGH_20261026.md).

<!-- old-PPO-joint6-results-20261026:end -->

<!-- old-PPO-lowmedium-launch-20261026 -->

## 26 October2026 — old PPO low/medium at fixed INT8

User authorized training/evaluation of a new low/medium binary selector,every5 actions. LowK128/I2,mediumK256/I4,H3,fixed shared INT8 engine;high unavailable. Same frozen repaired-Q1000/no-head controller,causal noisy-input576-feature contract and matched initial actor/critic tensors as old INT8 low/high. Previous budget slotslow0/medium1/high2zero. Two seeds first,each256 new training episodes/128 Adam updates and128 development episodes. Preserve the common original high-reference cost scale and refresh proxy. Existing INT8 medium106/128 and all other fixed results reused,no fixed SR reruns. Waited for the full joint job to complete before CPU fitting tests or GPU admission;CPU checks12passed. GPU checks passed for both fixed budgets and both switching directions;first training cohort launched. Six-hour launch deadline/owned cleanup,serial audited latency and separate memory workers;third seed held. This medium variant has a separate report. [Low/medium training and evaluation](OLD_PPO_LOW_MED_INT8_20261026.md).

<!-- old-PPO-lowmedium-results-20261026:start -->

## 26 October2026 — completed old PPO INT8 low/medium

Two seeds trained256 episodes/128 updates and evaluated128 episodes each;mean SR84.38%,latency21.65ms,mean seed p9528.61ms. Controller frozen;fixed results reused;third seed held for review. [Results](OLD_PPO_LOW_MED_INT8_20261026.md).

<!-- old-PPO-lowmedium-results-20261026:end -->


<!-- contact-env-video-review-20261027 -->

## 27 October 2026 — contact environment videos; training held by user

User requested continued environment testing with all recordings in `Mini/new_data/contact_physics_v1/videos/`, then inspection before an explicit training instruction. World-model and selector experiment training remain held by a persisted permission flag and launcher/function checks; actual experiment updates are zero. Added actual dual-RGB per-phase recording with timestamps and partial-failure preservation. Started a bounded shared-lease 5000 Hz diagnostic retest, with no training or dataset collection. Prior contact opening failure and incomplete geometry/step-size gates remain disclosed. [Review protocol and current evidence](CONTACT_ENV_VIDEO_REVIEW_20261027.md).


<!-- contact-env-video-delivery-20261027 -->

## 27 October 2026 — recorded environment review delivered

Completed the bounded 5000 Hz diagnostic retest. Saved 15 original dual-RGB clips plus one lossless 14-second overview in `Mini/new_data/contact_physics_v1/videos/`; all 16 files pass decode, frame-count, dimension, timestamp and playback audits (362 frames including overview duplicates). Offline gallery `index.html`, Markdown index and Chinese viewing guide are provided. Physical qualification FAILED: no pickup or airborne transfer; the bead was dragged along the table and remained adhered during release. No training or collection launched; user-directed training hold remains enforced. Simulator exited and GPU released. Original stale running status preserved alongside independent completion-observation.json. [Full delivery and limitations](CONTACT_ENV_VIDEO_REVIEW_20261027.md).


<!-- contact-lift-video-delivery-20261027 -->

## 27 October 2026 — recorded lift comparison; both pickups fail

Completed the prespecified 5000 Hz lift-only comparison: 47 versus 20 micrometer aperture targets, identical resets/materials/actuation limits, longer closure in the tighter condition disclosed. Both endpoint and sustained lift failed; the bead remained table-supported. Actual finger-center heights were 51.884/57.503 micrometers against a 60-micrometer command; maximum penetration was 0.054/0.349 micrometers. No state corrections; finite-actuation checks passed. Neither full-cycle feasibility nor step-size convergence is established. Saved 11 original clips plus two separate lossless overviews; all 13 new MP4s decode and pass frame/timestamp audits, and overviews match source frames exactly. All 29 recordings remain together in Mini/new_data/contact_physics_v1/videos/ with offline index.html and result notes; prior 16 video hashes preserved. Fourteen scene/lifecycle/training-hold tests passed. Terminal artifacts now persist before Isaac shutdown; PID absent and GPU released verified separately. World-model and selector training remain held by explicit user instruction; no new dataset or optimizer job launched. [Measured results and video evidence](CONTACT_LIFT_PROBE_20261027.md).

<!-- old-PPO-selector-comparison-20261027 -->

## 27 October2026 — completed joint and low/medium assessment

Joint and INT8 low/medium both completed2 fits,128 evaluation episodes per seed and8 valid profiles. Joint mean SR80.46875%,latency20.870683ms,mean seed p9538.923043ms. Low/medium mean SR84.375%,latency21.652925ms,mean seed p9528.610843ms;between-seed sample SD6.629126pp. Low/medium is promising but unstable across two fits;fixed FP16-low83.59375%/14.985202ms remains faster. Recommend third low/medium seed before promotion or fresh confirmation;no new run launched. One joint timing observer-gap attempt was preserved/excluded and retried once under its frozen rule. [Consolidated mean comparison](OLD_PPO_SELECTOR_COMPARISON_20261027.md).

<!-- old-PPO-followups-launch-20261027:start -->

## Old PPO third-seed extensions and low/medium joint,27 October2026

User released third seeds for old PPO INT8 low/medium and fixed-high precision selection,then all3 fitting seeds for new low/medium × INT8/FP16/FP32 joint selection,every5 native actions. Reuse first2 completed seeds and fixed-model results. New work:5 fits,1280 training episodes,640 actual selector updates,640 development SR episodes and20 valid profiling workers;controller updates0. Fixed final round4 and greedy deployment,matched training-only resets,unchanged cost scale and frozen controller.11 CPU checks passed. Separate bounded campaign with exclusive GPU lease/idle preflight,serial evaluation/profiling,external timing-ownership observer and locally cached12-hour owned-process deadline. Existing completed roots,paused Smol,stopped FP32 binary fit and new-PPO third seed are unchanged. Live progress and final3-seed family means:[OLD_PPO_FOLLOWUPS_20261027.md](OLD_PPO_FOLLOWUPS_20261027.md).

<!-- old-PPO-followups-launch-20261027:end -->


## 27 October 2026: all packaged baseline evaluation queued after active PPO

Prepared `/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261027-013735`:ACT validation-best/final for3 seeds, both Smol checkpoints with execute1, pi0/pi0.5 finals;10 packages×128 episodes,3 timing+1 memory worker/package. Required predecessor whole-job completion/exit, canonical GPU lease and idle preflight precede all GPU work. Original sources/checkpoints and previous execute50 results are preserved. Native input/output parity gates precede SR; no new training or test-based selection. [Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).


<!-- old-PPO-baseline-handoff-failure-diagnosis-20261027 -->

## 27 October2026: follow-up startup failure blocks baseline handoff

At 2026-10-27T09:13:50+08:00,low/medium andprecision third-seed follow-ups are complete:three-seed mean SR80.47%/80.99%,standalone mean latency22.32/39.41ms. Joint low/medium stopped at320/384 updates duringseed813 round3 simulator startup;native libomniclient crash,round2 checkpoint preserved. Baselines remain alive andwaiting:0 evaluations/profiles despiteidleGPU,because successful parent/joint completion is absent. No recovery/restart/gate bypass was launched by the status request. [Diagnosis andseed-level results](OLD_PPO_BASELINE_HANDOFF_STATUS_20261027.md).


<!-- old-PPO-native-startup-recovery-20261027 -->

### 27 October 2026, 09:22 — joint old-PPO startup recovery launched

User authorized recovery with “do it”. A new versioned launcher resumes joint seed 202610813 from round 2 (64 updates/128 episodes; full Adam/RNG state), runs only rounds 3–4, then finishes the existing three-seed SR and standalone latency/memory evaluation. Completed families and joint seeds 811/812 are reused after integrity checks. One same-group retry is restricted to the recorded pre-policy libomniclient startup crash. Failed artifacts are preserved; guarded original sources are unchanged. Original hard deadline remains 13:26:41+08, with zero controller updates. The existing ten-checkpoint baseline waiter still requires successful follow-up completion and GPU idle. This records a launch, not completed results. See [recovery details](OLD_PPO_STARTUP_RECOVERY_20261027.md).

Recovery validation at 2026-10-27T09:30:25.557700+08:00: simulator serving; paired reset audit passed for 64/64 environments; round3 reached action 60/100. All 27 preserved checkpoint/result hashes verified unchanged. Remaining work continues under the original watchdog/deadline; no baseline admission yet.

Round3 recovered and checkpoint verified at 2026-10-27T09:32:43.695038+08:00: seed813 now96 updates/192 training episodes; Adam state restored and advanced to96. Effective-input and stationary-socket audits passed for all64 rollout episodes. Remaining: round4 (32 updates/64 training episodes), 384 joint SR episodes and12 profiles; baseline queue continues waiting for success.


<!-- all-results-comparison-20261027 -->

## 27 October2026 — all-results comparison with seed labels

Created [ALL_RESULTS_COMPARISON_20261027.md](ALL_RESULTS_COMPARISON_20261027.md), mirrored to Mini/new_data:11 fixed/reference packages and6 completed sequential-selector families from the two requested comparisons, with explicit fitting-seed IDs and counts. Main rows use completed three-seed precision and INT8 low/medium extensions;two earlier two-seed summaries remain separate. Low/medium joint is pending at 384/384 updates and0/384 SR episodes in this snapshot. Included SR variation,latency scope,mean seed p95,source hashes and shared-development-context caveats. Requested source files remain byte-identical;no GPU work,process changes or experiment-source edits.


<!-- packaged-baselines-paused-20261027-0946 -->

### 27 October 2026, 09:46 — all ten packaged baselines paused

User explicitly paused the ten-checkpoint baseline queue before GPU admission. Persistent local/shared stop markers were written; only the baseline-owned coordinator and watchdog were stopped. No baseline workers remain; 0/10 checkpoints, 0/1280 SR episodes and 0/40 profiles had started. Automatic handoff is disabled until a later explicit start instruction. Current QAWM follow-ups continue: all5 fits and640/640 updates complete, joint evaluation in progress. See [pause record](BASELINE_PAUSE_20261027.md).


<!-- individual-three-seed-results-20261027 -->

## 27 October2026 — individual three-seed selector results

User requested individual outcomes after the mean-only comparison. Added15 per-seed SR/latency/p95 rows and5 family means to [ALL_RESULTS_COMPARISON_20261027.md](ALL_RESULTS_COMPARISON_20261027.md),mirrored to Mini/new_data. Covers original three-budget PPO refresh5/1 and old-PPO low/high INT8,precision at fixed high,and low/medium INT8. Recomputed means match archived aggregates;third old low/high timing uses the accepted external-ownership audit. New low/medium joint has3 trained checkpoints but its evaluation remains pending;older low/high joint is2 fits. No raw report,checkpoint,source experiment or running process changed;no GPU work launched.


<!-- old-PPO-naming-clarification-20261027 -->

## 27 October2026 — old PPO naming clarification

Clarified that the earlier “Original PPO” low/medium/high INT8 results use the old PPO update recipe:4×64 training episodes,32 independently sampled minibatches per round,128 actual Adam updates. Renamed those entries to old PPO budget in [ALL_RESULTS_COMPARISON_20261027.md](ALL_RESULTS_COMPARISON_20261027.md) and its Mini/new_data mirror. Earlier A seeds202610611/612/613 and later B seeds202610811/812/813 remain explicit. The separate new PPO recipe is16 rounds/4 complete epochs per round/1280 updates. Numerical results,source reports,checkpoints and running experiments are unchanged.


<!-- joint-evaluation-publication-IO-recovery-20261027 -->

## 27 October2026 — joint evaluation publication restored

User authorized recovery andthen requested old PPO seed813. Joint seed813/group1215030000 had completed64 compliant episodes and100 actions;NFS EIO interrupted result publication. Versioned recovery republished98 closed native files byte-for-byte with hashes/retries,preserved the partial copy andall failures,andreconstructed/validated the accepted case record without rerunning episodes. Two recovery tests passed. Joint resumed at192/384 SR episodes,all3 fits unchanged;remaining192 episodes and12 profiles run under original13:26:41 deadline/owned-process controls. No training/fixed evaluation repeats;paused baselines unchanged. [Recovery record](OLD_PPO_EVALUATION_IO_RECOVERY_20261027.md).

<!-- old-PPO-three-budget813-launch-20261027:start -->

## Old PPO three-budget seed813 queued after recovered joint

User explicitly requested old PPO low/medium/high,fixed INT8,every5 actions,seed202610813 after recovered joint evaluation. Prepared one fresh3-output selector with matched training reset groups1260010200/1/2/3,original training-only576 normalization andhigh-reference computation costs. Target256 new training episodes/128 actual Adam updates,128 development SR episodes,3 standalone timing+1 separate memory worker;controller updates0,fixed SR reused.9 CPU checks passed,including real optimizer steps,training-only rejection,warm-start/RNG switches andstrict whole-job completion/exit gating. Bounded12-hour owned-process queue cannot start untilparent/joint SR andprofiling successfully complete;failed predecessors oridle gaps cannot admit it. Paused baseline/Smol states unchanged. Earlier3-budget fits611/612/613 remain separate. [Live seed813 report](OLD_PPO_THREE_BUDGET_SEED813_20261027.md).

<!-- old-PPO-three-budget813-launch-20261027:end -->


<!-- baseline-plan-with-DP-20261027 -->

### 27 October 2026 — DP added to paused baseline plan (2026-10-27T10:26:09.856566+08:00)

User requested inclusion of packaged DP. Added its offline EMA-validation best91515 and last-before-pause189131 snapshots, same fitting seed42, native FP32/horizon16/history2/execute8/100 DDPM steps. DP completed189131 of1M planned updates; original training stays paused. New frozen prepared run: `/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261027-102320`,12 packages×128 SR episodes=1536,48 profiles; all paused, no GPU admission/worker launch. Prior10-package paused run preserved. Six CPU original-controller/history/RNG tests and native imports passed; full EMA GPU qualification and large checkpoint readback remain admission gates. All1315 new guards passed. Dependencies isolated; current QAWM guards and process progress checked. [Plan](BASELINE_WITH_DP_EVALUATION_PLAN_20261027.md).

<!-- old-PPO-followups-complete-20261027:start -->

## Old PPO followups complete,27 October2026

Completed both missing third seeds and all3 low/medium joint fits;1280 new training episodes,640 actual selector updates,640 development episodes and20 valid profiling workers. First two completed seeds and fixed controls were reused. Family means and uncertainty are in [OLD_PPO_FOLLOWUPS_20261027.md](OLD_PPO_FOLLOWUPS_20261027.md). No fresh-confirmation claim or automatic promotion.

<!-- old-PPO-followups-complete-20261027:end -->


<!-- old-PPO-three-budget813-startup-recovery-20261027 -->

## 27 October2026 — three-budget seed813 startup recovery

Joint completed3 fits/384 SR episodes/12 profiles:mean SR78.645833%,latency22.601640ms,mean seed p9529.529869ms. Following three-budget seed813 run failed before its round3 policy worker started,with recorded native libomniclient crash. New versioned wrapper resumes round2 full Adam/RNG state at64 updates/128 training episodes;only rounds3–4 andthen128 SR episodes/4 profiles remain.8 CPU checks passed. Added bounded pre-policy-only startup retries andshared-storage mkdir/copy/atomic-publication retry;original single-retry/attempt cap,22:20:07 deadline,input/action/physics contracts andpaused baselines unchanged. [Recovery record](OLD_PPO_THREE_BUDGET_STARTUP_RECOVERY_20261027.md).

<!-- old-PPO-three-budget813-auto-recovery-v2-20261027:start -->

## Old PPO seed813: bounded saving/startup auto recovery, 27 October 2026

At 2026-10-27T11:52:24.594432+08:00, the second round-3 simulator attempt was found complete: 100 actions, 64 saved training episodes and PPO transitions, with original input/frozen-weight/stationary-socket audits passed. The prior recovery failed after completion because it captured a prepared protocol lacking `deadline_epoch`. A new frozen wrapper reads the original active/local deadline, recovers the saved rollout without another simulation, resumes valid checkpoints and adds bounded infrastructure-only saving/startup retries. Unknown model/audit errors stop; original one-retry/12-attempt caps and 22:20:07+08 deadline stay fixed. Fifteen CPU tests passed, including injected storage faults and actual worker dispatch. Paused baselines and completed joint results are preserved. [Recovery details](OLD_PPO_THREE_BUDGET_AUTO_RECOVERY_20261027.md); live progress will distinguish saved trajectories from completed Adam updates.

Live validation at 2026-10-27T11:52:59.942223+08:00: saved round 3 recovered and fitted to 96 actual Adam updates/192 accepted training episodes; final round 4 started. All 99 native files and seven prior artifacts retain their hashes; no third round-3 simulator attempt. Watchdog/guardian alive; original deadline unchanged.

<!-- old-PPO-three-budget813-auto-recovery-v2-20261027:end -->

<!-- old-PPO-three-budget813-complete-20261027:start -->

## Old PPO three-budget seed813 complete

One requested fit completed256 training episodes/128 actual updates and128 development SR episodes;SR97/128 (75.78%),mean latency27.94ms,p9539.18ms. No controller updates orfixed baseline repeats. [Results](OLD_PPO_THREE_BUDGET_SEED813_20261027.md).

<!-- old-PPO-three-budget813-complete-20261027:end -->

<!-- old-PPO-three-budget813-final-verification-20261027:start -->

## Requested old PPO low/medium/high INT8 seed813: final verification

At 2026-10-27T12:19:43.739861+08:00, verified successful completion at 2026-10-27T12:17:50.669732+08:00: 256 training episodes, 128 actual Adam updates, zero controller updates, 97/128 SR successes (75.78125%), three valid standalone timing workers plus separate memory worker. Full-policy batch-1 steady latency mean 27.939094 ms, p95 39.179012 ms over 4,752 calls. All 406 guarded files and preserved source/native/checkpoint/result hashes passed. All owned processes exited; original deadline unchanged. The combined results document now includes this **single fitting seed202610813** separately from the A-seed family means. Fixed and earlier selector evaluations were reused. [Combined results](ALL_RESULTS_COMPARISON_20261027.md); [experiment](OLD_PPO_THREE_BUDGET_SEED813_20261027.md).

<!-- old-PPO-three-budget813-final-verification-20261027:end -->

<!-- all-results-every-seed-refresh-20261027:start -->

## All-results refresh: every completed fitting/allocation seed

At 2026-10-27T12:24:45.952936+08:00, refreshed [ALL_RESULTS_COMPARISON_20261027.md](ALL_RESULTS_COMPARISON_20261027.md) and its new_data mirror from frozen JSON reports. Coverage is 11 fixed references plus 31 sequential seed packages (23 learned-selector fits and 8 random-allocation seeds), with per-seed successes/SR and standalone mean/p95 latency, all on 128 development episodes per package. Added the missing two low/high joint seed rows and the completed new-PPO/random controls. Kept the single requested three-budget seed202610813 separate from three-seed A means and the accepted corrected low/high seed813 timing separate from superseded values. Family arithmetic, 4,752 timing samples/package, source hashes, target guards, mirror equality and baseline appendix preservation were verified. Original episode-only selectors remain excluded; held/stopped/paused packages are not given results. No GPU work or new evaluation was launched.

<!-- all-results-every-seed-refresh-20261027:end -->

<!-- old-PPO-joint-lowhigh-third-seed-20261027:start -->

## Old PPO joint low/high: third seed202610813 started

At 2026-10-27T12:53:48.750771+08:00,started only missing seed202610813 forlow/high × INT8/FP16/FP32,every5 actions. Original six-choice settings,costs,normalization andcontroller checked against both completed seeds. 20 CPU tests passed;GPU qualification verified6 fixed configurations andall30 directed switches,exact native actions,warmstart/RNG and3 shared engine contexts. Plan:256 new training episodes/128 actual Adam updates,128 development SR episodes,3 timing+1 memory workers. First-two seed results andfixed controls are reused;paused baselines stay paused. Bounded qualified startup/storage recovery enabled;unknown model/audit failures stop. Combined results marksseed813 pending andwill addits result automatically aftercompletion. [Live third-seed report](OLD_PPO_JOINT_LOW_HIGH_THIRD_SEED_20261027.md).

<!-- old-PPO-joint-lowhigh-third-seed-20261027:end -->

<!-- old-PPO-joint-lowhigh-third-seed-complete-20261027:start -->

## Old PPO joint low/high: all three seeds complete

Seed202610813 completed256 training episodes/128 Adam updates and128 SR episodes;first two seeds reused. Three-seed SR80.468750%,mean latency21.193456ms,mean seed p9539.201992ms. [Report](OLD_PPO_JOINT_LOW_HIGH_THIRD_SEED_20261027.md).

<!-- old-PPO-joint-lowhigh-third-seed-complete-20261027:end -->

<!-- old-PPO-joint-lowhigh-third-seed-final-verification-20261027:start -->

## Old PPO low/high joint: three-seed result verified

Verified 2026-10-27T13:55:35.698777+08:00:seed202610813 completed256 training episodes/128 Adam updates,103/128 SR successes(80.46875%),mean latency21.839002ms,p9539.759889ms;3 timing observers valid and1 separate memory worker. First two seeds reused;three-seed mean SR80.46875%(sample SD0.78125pp),mean latency21.193456ms,mean seed p9539.201992ms. All395 guarded files verified,allowned workers exited,andno case failures. Repaired a document-only orphaned historical mean fragment afterautomatic export;raw results andfrozen launcher unchanged. [All results](ALL_RESULTS_COMPARISON_20261027.md).

<!-- old-PPO-joint-lowhigh-third-seed-final-verification-20261027:end -->

<!-- low-high-only-all-seeds-refresh-20261027:start -->

## Low/high-only comparison updated with every completed seed

At 2026-10-27T14:15:15.192069+08:00, updated [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) and its new_data mirror. Includes8 fixed/prior references and13 sequential seed packages:old-PPO budget/precision/joint3 fits each,new PPO2 fits,andrandom switching2 allocation seeds. Every seed has128 SR episodes andstandalone mean/p95 latency;family means andsample SR SD use exactly the displayed rows. Joint now includes seed202610813 andthe three-seed mean80.46875%,21.193456ms mean,39.201992ms mean seed p95. Excluded all fixed orselectable medium-budget models,including three-budget variants. Accepted corrected binary-budget seed813 timing retained. Source hashes,action spaces,means,table structure andmirror equality verified. Previous presentation saved at `Mini/new_data/planning-snapshots/low-high-per-seed-refresh-20261027-141515`. No GPU work ornew evaluation.

<!-- low-high-only-all-seeds-refresh-20261027:end -->


<!-- baseline-validation-best-only-20261027 -->

### 27 October 2026 — baseline selection reduced to five checkpoints (2026-10-27T14:16:13.385126+08:00)

User requested editing only: validation-best per family, final only when unavailable, one ACT seed. Fixed ACT seed0 by convention without comparing validation losses/SR. Selected Smol8k best,ACT seed0 best epoch160/84k,DP EMA91515 best,andπ0/π0.5 finals30k. Prepared a new paused protocol with5 packages,640 SR episodes and20 resource workers; no model/GPU framework import,inference or evaluation launch. Prior12-package frozen protocol and checkpoint files preserved. Individual SR per family; no between-seed mean or SD. [Edited plan](BASELINE_VALIDATION_BEST_EVALUATION_PLAN_20261027.md).


## 27 October 2026: all packaged baseline evaluation queued after active PPO

Prepared `/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261027-142852`:ACT seed0 validation-best, Smol validation-best with execute1, pi0/pi0.5 finals and DP EMA validation-best;5 packages×128 episodes,3 timing+1 memory worker/package. Required predecessor whole-job completion/exit, canonical GPU lease and idle preflight precede all GPU work. Original sources/checkpoints and previous execute50 results are preserved. Native input/output parity gates precede SR; no new training or test-based selection. [Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).


<!-- selected-five-baselines-started-20261027 -->

### 27 October 2026 — selected five baseline evaluations started (2026-10-27T14:29:50.312681+08:00)

User instructed “start them”. Started the unchanged five-checkpoint selection:Smol validation-best8k, ACT seed0 validation-best epoch160,DP EMA validation-best91515,andπ0/π0.5 final30k. Parent/child QAWM completion gates passed; exclusive idle-GPU admission recorded. Checkpoint payload integrity readback precedes native qualification,standalone profiles andSR. No training or seed/checkpoint selection from evaluation outcomes. Scope640 SR episodes/20profiles; prior paused runs preserved. Newrun:`/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261027-142852`. [Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).

<!-- low-high-old-PPO-seed811-only-20261027:start -->

## Low/high presentation: old PPO seed202610811 only

At 2026-10-27T14:33:44.984301+08:00,user requested [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) toshow onlyold-PPO seed202610811,with noold-PPO across-seed means/other seeds,andtoomit the new-PPO budget method. Budget:104/128,81.25%,30.547551ms mean,40.088838ms p95;precision:102/128,79.6875%,38.084569ms mean,39.854009ms p95;joint:104/128,81.25%,25.235025ms mean,41.017096ms p95. Fixed references andexisting random-allocation controls retained. Per-checkpoint mean latency remains;raw results andfull all-results comparison are preserved. Updated doc/new_data mirrors andverified old-PPO seed coverage,table structure andsource values. Previous presentation saved at `Mini/new_data/planning-snapshots/low-high-seed811-presentation-20261027-143344`. No GPU work.

<!-- low-high-old-PPO-seed811-only-20261027:end -->


## 27 October 2026: all packaged baseline evaluation queued after active PPO

Prepared `/opt/data/private/qawm_assembly/baseline/evaluation/all-packages-smol-exec1-20261027-144006`:ACT seed0 validation-best, Smol validation-best with execute1, pi0/pi0.5 finals and DP EMA validation-best;5 packages×128 episodes,3 timing+1 memory worker/package. Required predecessor whole-job completion/exit, canonical GPU lease and idle preflight precede all GPU work. Original sources/checkpoints and previous execute50 results are preserved. Native input/output parity gates precede SR; no new training or test-based selection. [Live report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).


<!-- baseline-launcher-import-recovery-20261027 -->

### 27 October 2026 — selected-five launcher import fix (2026-10-27T14:43:30.144138+08:00)

Initial launch failed before qualification/SR: frozen runtime/queue.py shadowed stdlib queue,breaking PyTorch imports in allfive packages. Failed run142852/logs preserved; zero SR outcomes. Renamed future frozen launcher baseline_queue.py; actual frozen-path CPU imports passed without CUDA. Started new frozen run144006 with identical five checkpoints,sensing/action settings and reset groups. Supplied exact already-guarded native LeRobot revision metadata. All749 payload SHA checks passed; firstmodel now qualifying onGPU. [Recovery record](BASELINE_LAUNCHER_IMPORT_RECOVERY_20261027.md).

At 2026-10-27T14:44:35.572434+08:00,renamed the displayed “Old PPO” method to “PPO selector” in [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) and its new_data mirror. Table labels are PPO selector (budget),PPO selector (precision),and PPO selector (joint). Seed202610811 values,training recipe andoriginal source paths/fingerprints are preserved.

<!-- low-high-per-model-training-evaluation-methods-20261027:start -->

## Low/high report: training and evaluation methods per model

At 2026-10-27T14:53:27.553717+08:00,added per-model training/preparation andevaluation behavior to [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) andits new_data mirror. Verified common stage-C/Q1000 lineage,Q-only1,000-update training,training-calibrated INT8 PTQ withzero compression updates,actor/critic features/parameter counts,actual seed202610811 round4 checkpoints,training-only reset groups,PPO objective/update recipe,greedy five-action deployment,128-episode development SR andseparate batch1 timing/resource protocol. Fixed native/prior/random references haveexplicit no-additional-fitting descriptions. All existing result tables,seed-only presentation andnames are preserved. New protocol fingerprints andlinks checked;no GPU work.

<!-- low-high-per-model-training-evaluation-methods-20261027:end -->

<!-- backend-action-score-diagnostic-20261027:start -->

## Matched backend diagnosis and fresh low/high confirmation

User requested native/TensorRT matched action-and-score diagnosis followed by fresh locked confirmation. CPU preparation freezes eight native-FP32/TensorRT-FP32/FP16/INT8 low/high packages and two fresh128-clone contexts per package. The GPU queue waits for the entire active baseline campaign and exclusive idle admission. No fitting, medium budgets or automatic promotion. [Protocol, progress and results](BACKEND_ACTION_SCORE_DIAGNOSTIC_20261027.md).

<!-- backend-action-score-diagnostic-20261027:end -->


<!-- baseline-HDF5-IO-repair-20261027 -->

### 27 October 2026 — missing baseline-cohort I/O repair queued (2026-10-27T18:04:05.520336+08:00)

Main campaign active:Smol77/128,ACT101/128,π0108/128 complete;all20 resource profiles complete;DP SR running. π0.5 group1215030001 failed HDF5 publication after100 actions with errno5/unable-to-lock-file; no complete cohort accepted. No OOM evidence in this failure;48GiB container limit mostly reclaimable cache,failcnt43 stable,under_oom0. Versioned recovery waits behind active campaign,keeps original deadline,and retries only missing infrastructure-failed cohorts using local-disk HDF5 staging,file locking disabled,and checksum-verified publication. Completed cohorts/profiles are preserved and not repeated. Original failed artifacts retained;no outcome-based retry selection. [Repair record](BASELINE_HDF5_IO_REPAIR_20261027.md).


<!-- baseline-pi05-final-group-recovery-v2-20261027 -->

### 27 October 2026 — π0.5 last-group I/O recovery v2 (2026-10-27T21:36:35.653613+08:00)

DP completed93/128;four baseline packages andall20 profiles complete. FirstI/O recovery failed before policy construction because/tmp output violated the frozen evaluator baseline-only scope. Preserved failed run;newversion2 keeps original output scope and disables HDF5 locking before import. Actual native output-path smoke and append-only/no-overwrite merge checks passed. Onlyπ0.5 group1215030001 scheduled, same seeds/100actions/scoring;otherresults/profiles reused,originaldeadline retained. [Recovery v2](BASELINE_PI05_FINAL_GROUP_RECOVERY_V2_20261027.md).


<!-- baseline-five-package-completion-20261027 -->

**Completed selected baselines, 2026-10-27T21:49:40.585743+08:00 (Asia/Shanghai)**

All five selected checkpoints completed: **640/640 SR episodes and20/20 resource
profiles**. This supersedes earlier paused/pending status snapshots.

| Selected package | Group1215030000 | Group1215030001 | Total successes | SR |
|---|---:|---:|---:|---:|
| SmolVLA validation-best8k, execute1 | 39/64 | 38/64 | 77/128 | 60.16% |
| ACT seed0 validation-best epoch160 | 50/64 | 51/64 | 101/128 | 78.91% |
| π0 final29999, execute50 | 54/64 | 54/64 | 108/128 | 84.38% |
| π0.5 final29999, execute10 | 57/64 | 57/64 | 114/128 | 89.06% |
| DP EMA validation-best91515, execute8 | 43/64 | 50/64 | 93/128 | 72.66% |

SR uses `old_detector_success`,100 actions at10Hz per episode with120Hz physics.
These are two inspected development groups,64 episodes each,shared across packages;
they are not independent training seeds or a fresh held-out test. One fitting seed
per package was evaluated; no across-seed mean/SD is available. Checkpoint choices
were fixed before SR evaluation. Native execution lengths differ as disclosed.

The missing π0.5 group was recovered after a shared-filesystem HDF5 lock error.
The first recovery's output-path rejection occurred before policy execution.
Version2 preserved the baseline-only output boundary and disabled HDF5 file locking
before imports for the private single-writer output. Original evaluator/input/
scoring guards passed. Completed cohorts,profiles,checkpoints and frozen source
were preserved; no training updates or completed-cohort/profile repeats occurred.
All29 previously accepted case/profile artifact hashes were rechecked unchanged.

Full timing,parameter,memory and protocol records:
[baseline evaluation report](ALL_BASELINE_PACKAGE_EVALUATION_20261026.md).
Repair evidence: [version2 recovery](BASELINE_PI05_FINAL_GROUP_RECOVERY_V2_20261027.md).

Next decision: freeze this development comparison and review timing scopes and
execution-length differences before designing a fresh matched-protocol test.


**2026-10-27T23:00:28.309114+08:00: low/high comparison baseline update.** Updated [LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md](LOW_HIGH_ONLY_RESULTS_COMPARISON_20261026.md) and its new_data mirror with all five completed baselines, group-level SR, checkpoint/fitting-seed choices, native execution lengths, generation versus queue-inclusive latency, parameters, memory and source hashes. Preserved existing QAWM results and seed202610811 presentation. No training/evaluation launched. Limitations: inspected development contexts, one fitting seed per baseline, different native input/training/timing scopes and execution lengths. Next: freeze the development comparison before a predeclared fresh matched-protocol test.

<!-- INT8-high-exec2-20261027:start -->

## Fixed INT8 high: execute two actions per MPC plan

User added evaluation only,after the complete current backend diagnostic/confirmation campaign. Same frozen TensorRT INT8 controller,H3/K512/I6;execute the selected trajectory a0,a1,then replan with latest RGB/noisy42;shift warm start by2. 100 executed actions/50 planning calls per episode,128 matched episodes;reuse execution-one results. Separate planning-call latency,queue reuse andamortized cost;3 latency+1 memory workers. [Protocol and progress](INT8_HIGH_EXECUTION_TWO_EVALUATION_20261027.md).

<!-- INT8-high-exec2-20261027:end -->

<!-- backend-and-execution-two-results-20261028:start -->

## Backend confirmation and execution-two evaluation completed

Completed2026-10-27 23:55 and2026-10-28 00:14(Asia/Shanghai),respectively. Eight frozen low/high backend packages each received128 fresh episodes and3 latency+1 memory workers. Fresh native FP32 high94/128 versus TensorRT FP32 high97/128;earlier111-versus97 gap did not reproduce. Matched FP32-high sparse-anchor action error<=3.13e-6,with no structural/numerical screening failure or repair. Fresh FP16 high105/128 at39.11ms;INT8 low104/128 at15.01ms. The separate INT8-high execution2 followup scored0/128 versus reused execution1 103/128;planning38.26ms,p9540.98ms,amortized19.24ms/action. Both cohorts completed100 actions/50 plans with zero failed inference calls and passed input/socket audits. Keep execution1;diagnose second-action trajectories/model prediction before further chunking. [Backend results](BACKEND_ACTION_SCORE_DIAGNOSTIC_20261027.md);[execution2 results](INT8_HIGH_EXECUTION_TWO_EVALUATION_20261027.md).

<!-- backend-and-execution-two-results-20261028:end -->

<!-- C1-loss-ablation-diagnostics-20261028:start -->

## C1: separate rollout/ranking losses and expand decision diagnostics

User released steps1/2:two missing FP32 fits,seed202610421,1500 updates each;matched original ordinary/combined controls reused. 128 development SR episodes/new model only;512 predeclared cold/warm/RNG bank contexts per four models;all six iterations,elite weights,sampled actions and gradient conflicts. No new INT8/selector training or fresh-final claim. [Live protocol/results](C1_LOSS_ABLATION_AND_DIAGNOSTICS_20261028.md).

<!-- C1-loss-ablation-diagnostics-20261028:end -->


<!-- native-arm-contact-diagnostics-20261028 -->

## Native Mini arm / 50 µm metal sphere contact diagnostics

Original arm, needles and textured table retained. Native convex table at1kHz produced~949µm drift/1.2s; equivalent analytic box reduced this to13.170µm but is not qualified. First-tick opposing friction forces quantitatively explain initial spin. Actual mass, COM and sphere inertia checked. Two completed diagnostic runs each have two13-frame videos fully audited.27 CPU checks passed. Spawn/reset history and fixed closure dwell are being isolated; no world-model/selector training. User authorizes resource-sufficient concurrency with existing training and requests a safe checkpoint around02:09 on2026-10-28. [Evidence and progress](CONTACT_NATIVE_ARM_DIAGNOSTICS_20261028.md).


<!-- native-arm-support-reset-fix-20261028 -->

**2026-10-28 01:42 native-arm support update.** Spawn-at-reset correction removes the initial friction couple for an equivalent analytic table box:0 observed horizontal shift/1.2s,zero spin. Original convex collider still drifts915.756µm after the same reset correction on replacement RTX4090 instance; two13-frame videos fully audited. The instance changed during an earlier run; no result inferred for that interrupted startup. Original arm/table USD hashes remain unchanged. Fixed-script pick/place now running with same visual assets,analytic collision,12-step support gate,and5s close/release dwells under3µN force cap. No world-model or selector training. [Details](CONTACT_NATIVE_ARM_DIAGNOSTICS_20261028.md);[needle geometry](CONTACT_NEEDLE_GEOMETRY_AUDIT_20261028.md).


<!-- native-arm-one-hour-pause-20261028 -->

**2026-10-28 approximately02:09 checkpoint: paused as requested.** Two recorded native-arm fixed-script trials completed (242/257steps,243/258frames per view):300µm lift and400µm airborne transport, but release causes rolling away and both stable placements fail. Slow aperture opening50µm/s did not resolve it. Native finger contacts report~1–1.5µm penetration, so contact fidelity remains unqualified. All four full-cycle videos audited; shared videos/index.html updated. No world-model/selector training or further jobs queued. [Results](CONTACT_NATIVE_ARM_DIAGNOSTICS_20261028.md).

<!-- C1-evaluation-recovery-20261028:start -->

## C1 evaluation-only recovery after instance replacement

User requested evaluation if unfinished. Both step1500 models verified against frozen hashes;3000 original updates reused,zero new training. Original new-model SR had not started. Queue behind current work, rebuild/qualify all four FP32 engines for RTX4090,run original expanded diagnostics and256 new-model development episodes,remeasure all four package resources on current hardware. Original deadlines preserved. [Recovery protocol/status](C1_EVALUATION_RECOVERY_20261028.md).

<!-- C1-evaluation-recovery-20261028:end -->


## 2026-10-28 SDF / triangle / CFM recorded comparisons
User requested SDF or triangle-mesh exploration, environment diagnostics only. Completed triangle support (3072 triangles; 3.405um drift /1.2s), requested SDF2048 capped by PhysX to1250, and finger CFM0 full pick-place. Last two runs each257 steps/258 frames per view; ball position/velocity samples identical to SDF1024 slow-release baseline, final target XYerror1556.819um. All6 new videos audited and central gallery updated. Original assets unchanged; no world-model/selector training. CFM run used authorized monitored concurrency with C1 evaluation; no timing qualification. Queue EIO/replacement records preserved. Full report: CONTACT_COLLISION_COMPARISON_20261028.md. Next proposed separate check: composite finger mass/inertia conditioning and timestep convergence.


<!-- C1-evaluation-recovery-completed-interpretation-20261028 -->

### 28 October 2026: C1 recovery completed; teacher agreement versus task success

Recovery completed09:09 Asia/Shanghai:256 new development episodes,512 diagnostic banks/model across four models,16 current-RTX4090 resource workers,zero additional optimizer updates. SR:predictive103/128(reused),rollout-only106/128(new),ranking-only104/128(new),combined93/128(reused). Ranking-only improved teacher-score RMSE0.1895→0.0315 and elite overlap89.06%→98.49%,while full-MPC action disagreement remained77.93%;teacher agreement did not reliably predict SR. Rollout-only's three-success lead is pilot evidence,not a robust improvement. Combined loss was weakest in observed SR;neither gradient conflict nor aggregate surrogate fidelity uniquely explains its deficit. One fitting seed,two inspected reset groups,and historical control SR versus new-hardware SR limit causal conclusions. Current-GPU mean policy latency36.84–37.66ms;all FP32 numerical gates passed. Preserve controls and checkpoints;recommend a predeclared same-GPU fresh comparison and later independent fitting seeds before promotion. No follow-up experiment launched by this interpretation.

[Completed results and interpretation](C1_ABLATION_INTERPRETATION_20261028.md) · [Recovery details](C1_EVALUATION_RECOVERY_20261028.md).


## 2026-10-28 350um fixed cube support preview
User confirmed350 micrometers support side. Replaced sphere with50um dynamic metal cube on350um static cube, original Mini assets preserved. Target offset150um. R2 native-arm-cube350-support-20261028-r2 completed24steps/2.4s, support gate passed and4contacts recorded;25frames/view audited, shared gallery updated. R1 parent-Xform contact filter corrected to actual geometry/mesh in R2, historical artifacts retained. No training or pick/place qualification. See CONTACT_CUBE_SUPPORT_20261028.md.

<!-- fp32-independent-groups-20261028:start -->

## Native/TensorRT FP32 independent Mini reset groups

Prepared four new nominal reset groups for the two frozen high-budget FP32 packages. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [NATIVE_TRT_FP32_INDEPENDENT_GROUPS_20261028.md](NATIVE_TRT_FP32_INDEPENDENT_GROUPS_20261028.md).

<!-- fp32-independent-groups-20261028:end -->

<!-- C1-executed-candidate-ranking-20261028:start -->

## C1 candidate ranking against executed Mini outcomes

Prepared a new-group four-candidate, two-repeat simulator branch diagnostic using the frozen Q1000 controller and four C1 scorers. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](C1_EXECUTED_CANDIDATE_RANKING_20261028.md).

<!-- C1-executed-candidate-ranking-20261028:end -->

<!-- single-engine-memory-profile-20261028 -->

## 2026-10-28: One-engine Mini memory and decision-cost profile

Frozen Q1000 INT8 low/high deployment shared one resident TensorRT context. In isolated fresh-process profiling, warmed NVML device use was 1,060 MiB versus 1,302 MiB with three resident engines; RSS was 1,599 versus 1,772 MiB. The one-engine high-budget instrumented decision mean was 56.00 ms. Component timing and limitations: [SINGLE_ENGINE_MEMORY_AND_DECISION_PROFILE_20261028.md](SINGLE_ENGINE_MEMORY_AND_DECISION_PROFILE_20261028.md). A matched high-budget three-engine reference is queued.

Correction, 2026-10-28: The initial memory profile used an incorrect shared-lock path and overlapped a failed simulator worker during startup. Its numerical memory and per-decision figures are exploratory only. A corrected isolated matched-budget v4 profile is queued; see the linked audit for qualification status.

## 2026-10-28: Native versus TensorRT FP32 independent groups completed

Four new paired 64-environment Mini reset groups completed under frozen Q1000/H3-K512-I6. Native 203/256, TensorRT FP32 215/256; TensorRT-minus-native +4.69 pp overall, group range -1.56 to +14.06 pp, 34 TensorRT-only versus 22 native-only successes, exact paired p=0.141. The earlier large native advantage did not reproduce; neither backend equivalence nor a stable TensorRT advantage is established. [Protocol, group results and limitations](NATIVE_TRT_FP32_INDEPENDENT_GROUPS_20261028.md).

Final isolated matched-budget resource result (v4): one resident INT8 engine 1,059.9 MiB warmed GPU versus three resident engines 1,325.9 MiB, saving 266.0 MiB; warmed RSS 1,591.9 versus 1,619.8 MiB. Both executed fixed INT8 high H3/K512/I6. Instrumented 20-call means 61.45 versus 60.02 ms, insufficient for speed ranking. Earlier v2/v3 figures are invalid for isolated comparison. See [single-engine audit](SINGLE_ENGINE_MEMORY_AND_DECISION_PROFILE_20261028.md).

## 2026-10-28: C1 candidate ordering tested against executed Mini branches

One new 64-context source group produced four three-action candidates per context; eight physical branch cases (two repeats/candidate) completed. Fifty-five contexts matched across all branches, 26 had success differences, 98 unequal-success candidate pairs. Pairwise accuracy: source Q1000 33.7%, C1 predictive 30.6%, rollout only 30.6%, ranking only 33.7%, both 33.7%; selected-candidate success 68.2%-70.0%. Secondary actual discounted-return accuracy 46.7%-47.0%. Candidate scores were frozen before branch outcomes, own-encoder rescoring and branch action alignment were audited. No teacher-score improvement can be claimed as physical ranking improvement here. This is one simulator group with two repeats, not W8A8 or hardware. [Full protocol, results, and limitations](C1_EXECUTED_CANDIDATE_RANKING_20261028.md).

<!-- FP32-score-ablation-20261028:start -->

## FP32 candidate score ablation against executed Mini outcomes

Prepared a new-group four-candidate, two-repeat simulator branch diagnostic using the frozen Q1000 controller. The Q-only and reward-plus-Q score ablations were declared before this group ran. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_SCORE_ABLATION_20261028.md).

<!-- FP32-score-ablation-20261028:end -->

<!-- fp32-score-repair-SR-20261028:start -->

## Native FP32 candidate scoring comparison

Prepared two new nominal reset groups for the original and terminal-Q-only high-budget FP32 scores. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [FP32_SCORE_REPAIR_SR_20261028.md](FP32_SCORE_REPAIR_SR_20261028.md).

<!-- fp32-score-repair-SR-20261028:end -->

<!-- fp32-score-repair-RQ-SR-20261028:start -->

## Native FP32 reward-plus-Q scoring comparison

Prepared two new nominal reset groups for the original and reward-plus-Q high-budget FP32 scores. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [FP32_SCORE_REPAIR_RQ_SR_20261028.md](FP32_SCORE_REPAIR_RQ_SR_20261028.md).

<!-- fp32-score-repair-RQ-SR-20261028:end -->

<!-- fp32-safe-rerank-SR-20261028:start -->

## Native FP32 safe candidate reranking

Prepared two new nominal reset groups for the original and safe-Q-reranked high-budget FP32 scores. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [FP32_SAFE_RERANK_SR_20261028.md](FP32_SAFE_RERANK_SR_20261028.md).

<!-- fp32-safe-rerank-SR-20261028:end -->

## 2026-10-28: FP32 candidate-score repair conclusion

Two executed four-candidate branch groups favored terminal-Q-only ranking over the frozen baseline on the finite banks (pairwise 65.3% versus 33.7%, then 63.2% versus 38.9%). This did not transfer to closed-loop MPPI. Global Q-only and reward-plus-Q without support each produced 0/128 old-detector successes against 105/128 and 100/128 matched baselines. Keeping the original search and reranking only four final candidates gave 89/128 versus baseline 102/128 across two fresh groups (14 paired gains, 27 losses; exact paired p=0.0596) and added about 95 ms to a synchronized batch-64 decision. Strict retained insertion was 0/128 in both final-rerank arms. No score variant was promoted. Detailed diagnosis and the next outcome-trained scoring protocol: [FP32_CANDIDATE_SCORE_REPAIR_20261028.md](FP32_CANDIDATE_SCORE_REPAIR_20261028.md).

<!-- fp32-cached-rerank-SR-20261028:start -->

## Native FP32 cached-Q candidate reranking

Prepared two new nominal reset groups for the original and cached-Q-reranked high-budget FP32 scores. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [FP32_CACHED_RERANK_SR_20261028.md](FP32_CACHED_RERANK_SR_20261028.md).

<!-- fp32-cached-rerank-SR-20261028:end -->

A further frozen cached-Q final-bank rerank used new groups `1282860000/1` and avoided redundant model rollouts, yet fell from paired baseline 107/128 to 81/128 (14 gains, 40 losses; exact paired p=0.000535). Batch-64 steady decision latency still rose by about 97 ms because final-bank candidate selection itself remained expensive. No promotion. [Cached-rerank report](FP32_CACHED_RERANK_SR_20261028.md).

<!-- FP32-outcome-bank-1282870000:start -->

## FP32 candidate outcome bank 1282870000

Prepared a train-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_OUTCOME_BANK_1282870000_20261028.md).

<!-- FP32-outcome-bank-1282870000:end -->

<!-- FP32-outcome-bank-1282870001:start -->

## FP32 candidate outcome bank 1282870001

Prepared a train-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_OUTCOME_BANK_1282870001_20261028.md).

<!-- FP32-outcome-bank-1282870001:end -->

<!-- FP32-outcome-bank-1282871000:start -->

## FP32 candidate outcome bank 1282871000

Prepared a validation-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_OUTCOME_BANK_1282871000_20261028.md).

<!-- FP32-outcome-bank-1282871000:end -->

<!-- FP32-outcome-bank-1282870500:start -->

## FP32 candidate outcome bank 1282870500

Prepared a validation-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_OUTCOME_BANK_1282870500_20261028.md).

<!-- FP32-outcome-bank-1282870500:end -->

## 2026-10-28: Outcome-supervised FP32 final-bank scorer underway

Started two training-group candidate branch banks (1282870000/1), one prediction holdout (1282870500) and one development bank (1282871000), all serial under the shared GPU lease. The four-feature scorer, fixed training objective, holdout/development release gates, and fresh evaluation groups 1282872000/1 were declared before fitting. No scorer result or final evaluation outcome exists yet. See [execution plan and live status](FP32_OUTCOME_SCORER_PLAN_20261028.md).


## 2026-10-29 metal cube appearance and needle penetration
Updated both cubes with machined-steel optical textures, fixed softboxes and studio environment reflections. Cube50um on fixed support350um. Full scripted grasp r1 completed245steps; final target XY error0.0273um, speed0.0443um/s. Sampled peak needle penetration left1.39746um/right3.49200um: NOT solved, no physical qualification. Final appearance inspection r2 completed24steps. Four videos audited, shared gallery updated. No training. See CONTACT_METAL_CUBE_20261029.md.


## 2026-10-29 cube timestep2000 and metal v3
Completed native-arm-cube-dt2000-20261029-r1: 243 control steps,244 frames/view; both videos audited. Polished small cube/brushed support plus fixed side fill improve metal appearance. Sampled penetration left2.16556um/right3.45098um: NOT solved. Final target XY error0.00508um. Float accumulation and ceil caused lift/retreat each one control frame shorter than1000Hz baseline, so not strict matched convergence. Defaults remain1000Hz. No training. See CONTACT_CUBE_TIMESTEP_20261029.md.

2026-10-29 correction: the prepared prediction holdout group 1282870500 failed frozen-source verification before any GPU admission or outcome collection because the scorer runtime changed after preparation. It is replaced by fresh group 1282870501; the failed package is preserved. See the [outcome-scorer plan](FP32_OUTCOME_SCORER_PLAN_20261028.md).

<!-- FP32-outcome-bank-1282870501:start -->

## FP32 candidate outcome bank 1282870501

Prepared a validation-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_OUTCOME_BANK_1282870501_20261028.md).

<!-- FP32-outcome-bank-1282870501:end -->

## 2026-10-29 Native cube adhesion and penetration repair batch
Current native scene has dry contact only; older proxy adhesion parameters are not qualified for the native cube. Actual needle triangle/cube overlap matches ~3.49um reported penetration. Fixed frozen-control schedule, opt-in dynamic-drive and source-base plus needle-mesh composite inertia reconstruction implemented. 15 CPU tests pass. Three recorded conditions queued under existing GPU lease as penetration-repair-batch-20261029-r1; no model/selector training, no success claim before results. All videos remain in centralized contact_physics_v1/videos. Details CONTACT_ADHESION_PENETRATION_20261029.md.

## 2026-10-29 FP32 outcome scorer dependency queue

Queued `scripts/coordinate_mini_fp32_outcome_pipeline_20261029.py` as PID 17804, run `runs/mini-fp32-outcome-pipeline-20261029-013626`. It waits for replacement prediction holdout 1282870501 to finish, then fits the outcome-supervised candidate scorer using training groups only. Predeclared prediction and development gates determine whether the two reserved fresh paired SR groups launch. No default planner promotion is automated. See [protocol and live run](FP32_OUTCOME_SCORER_PLAN_20261028.md).

### Native contact repair paused immediately 2026-10-29 01:42
User requested immediate safe pause. Owned queued review19663 andbatch19662 exited before simulation. Batchr4 andbaseliner4 statuses paused; no newvideos/GPUresults/training, no subsequentautomaticcases. Existingotherwork untouched. CPU16checks andgeometryaudit preserved. Nativeadhesion absent; penetrationrepair unverified. See CONTACT_ADHESION_PENETRATION_20261029.md.

<!-- FP32-outcome-bank-1282873001:start -->

## FP32 candidate outcome bank 1282873001

Prepared a validation-group four-candidate, two-repeat simulator branch bank using the frozen Q1000 controller. Scores and candidates are locked before physical outcomes. No fitting or result selection. The score bank is locked before branch execution. [Protocol and results](FP32_RETURN_HOLDOUT_BANK_1282873001_20261029.md).

<!-- FP32-outcome-bank-1282873001:end -->

## 2026-10-29 FP32 candidate-score failure and return-advantage follow-up

The four-feature executed-success pairwise scorer passed prediction-holdout ranking but failed its development action-selection gate: 17 changed contexts and -2.59 percentage-point observed branch success at zero gate; no fresh SR test or promotion. Diagnosis found the MPPI weighted-mean incumbent physically stronger than the raw candidate preferred by the source score, and only two stable alternative rescues per group across three groups. A new training-only 71-feature ridge scorer targets executed discounted-return advantage against the incumbent (alpha 10, fixed threshold 0.1). Two cross-group training checks yielded approximately +2.8 percentage-point observed branch success, which is exploratory. New independent holdout 1282873001 and a gated fresh two-group paired SR evaluation are queued. See [protocol, results and limitations](FP32_RETURN_ADVANTAGE_REPAIR_20261029.md).

<!-- fp32-return-advantage-SR-20261029:start -->

## Native FP32 return-advantage candidate scoring

Prepared two fresh nominal reset groups for original FP32 and return-advantage candidate scoring high-budget FP32 scores. Zero training updates; GPU cases run serially under the shared lease. The diagnostic is documented in [FP32_RETURN_ADVANTAGE_CLOSED_LOOP_20261029.md](FP32_RETURN_ADVANTAGE_CLOSED_LOOP_20261029.md).

<!-- fp32-return-advantage-SR-20261029:end -->

## 2026-10-29 FP32 return-advantage fresh closed-loop failure

The new one-shot branch holdout 1282873001 passed its fixed screening gate (+6.48 percentage-point observed success), but two untouched paired closed-loop groups failed: original native FP32 105/128 versus return-advantage reranker 49/128, -43.75 percentage points, with 9 paired gains and 65 losses. The reranker changed about 69–70% of actions over 100 replanning steps, while its labels covered one three-action intervention followed by native continuation. The original FP32 planner stays default; no deployment or paper superiority claim is supported. See [failure analysis and redesign requirements](FP32_RETURN_ADVANTAGE_CLOSED_LOOP_FAILURE_20261029.md).

### 2026-10-29 — Native metal cube QAWM-Contact preparation (no training)

Prepared the separate, untrained native-arm cube model in `Mini/contact_physics_v1/native_model/`; added a strict RGB/robot-state adapter, initialized checkpoint, coarse cube contact transition and guarded FP32 MPPI. Added a non-colliding RGB target marker. No GPU simulation, optimizer steps or evaluation occurred. The native contact penetration and camera/marker validation remain open, so policy execution is blocked. CPU verification: 75 contact tests passed, 1 imageio deprecation warning; checkpoint hash/reload verified. Details: `Mini/doc/QAWM_CONTACT_NATIVE_MODEL_PREPARATION_20261029.md`.


<!-- contact-cube-handover-20261029 -->
## 2026-10-29 QAWM Contact native cube handover

Prepared a handover covering the untrained native-cube model, 50 µm cube on 350 µm support, scripted dry/enhanced adhesion runs, data/weight/video paths, commands and qualification requirements. Read-only CPU verification: 74 passed, 1 failed (stale adhesion-enabled metadata assertion); initialized checkpoint hash and six model-source hashes match, while scene source/config hashes have changed since initialization. No GPU simulation, collection, training, permission change or policy control was launched for this documentation task. See [handover](QAWM_CONTACT_CUBE_HANDOVER_20261029.md) and [audit](QAWM_CONTACT_CUBE_HANDOVER_AUDIT_20261029.json). Package entry: Mini/contact_physics_v1/HANDOVER.md.


## 2026-10-29 native Contact parallel campaign started
User authorized experiments. Camera/adapter static marker reprojection passed (0.14388/0.69512 px); A100 independent CUDA environment passed both-card probes. Source-v2 CPU integration 56 pass/1 NaN-gradient failure; world fitting remains gated, perception fitting uses actual RGB only. Bounded random-exploration collection running; no new policy SR or QAT performance claim. See CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and campaign-20261029-v1 artifacts.


### 2026-10-29 source-v4 and first two appearance fitting pilots
Completed seeds0/9 appearance-only 200 updates each on 3train/1holdout real-RGB episodes. World dynamics updates remain zero; no Task2 SR or deployed INT8 measured. Source-v3:108 native/baseline tests and both A100 H10 autograd passed. Source-v4:17 targeted training/QAT-export tests passed, zero skips; source manifest b0b70fb506cb09e601f4d7e2243814b58997aedf72191394104e9bea21d7995d. Historical initialized checkpoint and failed v2 runs retained. See CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and campaign-20261029-v1/campaign-summary.json for metrics/hashes/boundaries. User confirmed no successful Task2 demos. c1 contact diagnostic showed lift/release, held-state jitter remains unqualified; c3 valid CPU profile is the current bounded job.


### 2026-10-29 late batch: labels8 and three matched perception pilots
Reused immutable8episodes,6train/2prediction-holdout, original reset splits. Six1000-update appearance fits across base,coordinate10,kernel5,seeds0/9; world0,flagsfalse,no Task2SR/QAT efficacy. Kernel5 improves new-holdout wrist target13.60/11.61 to1.77/1.44px but joint geometry remains7/16,8/16. TGS/PGS2000Hz diagnostic confirms solver-state pose jitter;PGS does not grasp. Effective inherited arm/scene position192 vs cube32 must be recorded. Official-default TGS velocity1 and canonical QDQ real-backend repair remain the final current engineering checks. See CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and campaign-round2-summary.json; preserve failures and all source/data/checkpointSHA.


### 2026-10-30 release-v5 closure
Canonical optional5x5 perception support + two1000-update appearance weights released;world0/controlflagsfalse. TGS default velocity8->1 corrected, generic1000Hz unchanged;tested reference2000Hz lifted/released and reduced held x oscillation104x. Effective physics settings fingerprint deployed. Strict ONNX helper published;same-versionTensorRT10.13 built/executed329-param fixture with4/4 trueINT8 GEMMs,maxabs5.96e-8,not full Contact/QAT efficacy.14release files verified C/D/canonical match;old snapshots/artifacts preserved. Allowned GPU jobs released. Desktop C freedabout12GB viaSHA-verified E archives. See campaign-round2-summary.json,release-v5-combined-manifest.json and CONTACT_EXPERIMENT_CAMPAIGN_20261029.md. Remaining full-model gates: objectgeometry/orientation andcontact-rich corrected-reference data;formal Task2SR/QAT/BC/coreablations not produced.


### 30 October2026: collector closeout and endpoint-only QA [collector-closeout-v1]

The unrestricted near-contact run is quarantined after true dynamic mesh interpenetration (35/38 inspected deep-contact endpoints); the sole constrained retry stopped at its unchanged -0.1um native gap guard (-0.103080645um within the first control), retaining only an unsafe2observation/1action prefix. No additional collector/GPU trial was launched. Historical b0 endpoint-only QA provides91/120eligible transitions and61/88burn2/H3windows (41/66train,20/22holdout), with truth confined to a private quality-audit sidecar. Derived-v3 public bytes were matched to all8raw episodes, and only a Boolean/reason/hash mask reaches training. This remains old TGS32 data with missing physics-rate coverage, not global qualification. The root-reviewed collector-review-v1 patch was hash-guarded/backed up and published to C/D/4090 dynamic source and passes30CPU tests for actual native schemas, public effective-action memory, safe-stop/atomic failed-shard exclusion and actual physics provenance. Default benchmark resets/control are unchanged; optional envelope remains diagnostic only. Detailed source/data hashes and failure boundaries are recorded in CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and campaign/collector-review-v1. No Task2 learnedSR, QAT benefit or qualification flag is produced here.


## [round3-first-motion-v1] Real motion updates and physical-COM branch,30 October2026 (Asia/Shanghai)

Two independent bounded diagnostic motion fits have completed10actual optimizer updates each on A10080GB (seeds0and9, same initial888167parameter checkpoint, B1/H1/LR1e-4, zero reward/belief/residual auxiliary weights). Actual attempts were52and49, elapsed420.16sand472.02s. Each used10distinct but overlapping windows from episodes291/292/297; these are not10independent tasks. Source/split/targets/observer and per-window hashes are frozen. Final counters are world10/perception1000/total1010; full optimizer/sampler state and initial/first/final checkpoints are saved. Independent CPU reload reinstalls the same CAD physics and verifies visual/orientation weights unchanged. The first steps changed224and206nonvisual scalar elements; tensors containing any change have much larger numel totals and must not be reported as scalar update counts. First-step graph gradients were finite/nonzero, but graph weights had no FP32-visible first-step delta. No control, orientation or QAT-teacher qualification was promoted. Main archive: D:/qawm-contact-experiments-20261029/round3/stage1-world-v2/summary.json.

The frozen CAD candidate-v2 uses24adjacent tapered-tip slabs (maximum pure-CAD surface approximation0.088076um), declared robot FK/telemetry, command tracking and bounded contact forces. It corrects the support-active-set failure, general two-point feasible sticking, post-contact finger stall, and the exact-touch projection derivative: the old aligned-floor pz Jacobian6561 becomes1, while penetrated/free branches are0/1. Contact-near prediction uses the tested500us steps;10ms remains only the conservative far branch. Single contact fixture lift2um produced2.132um and opening released; zero-compression/no-adhesion did not invent a grasp. A100 H1 forward24.785s/backward20.934s, peak436.6MiB, is a numerical/debug profile excluding observer backward, not real-time planner latency. All helper origins/hashes were verified. The current point-contact approximation and increment-only floor-normal iterations remain explicit diagnostic limitations.

The frozen RGB/CAD fitter accepts30/96train and23/32prediction-holdout frames. The visible gold-region centroid is not used as a physical COM motion target. Holdout298 post-freeze isolated evaluation measured meanCOM0.4774um,p950.5855um; those inspected frames are not fresh test data. The observer currently reads a deterministic current-RGB-derived fit cache, not a validated fast CNN pose estimate. QA of the old2000Hz/TGS32data conservatively accepts99/120endpoints and91/120transitions using declared CAD/public-FK reconstruction; actual body rotations and physics-rate contacts were not recorded, so this is endpoint-only evidence. Public raw-to-relabel observation/action/reward bytes match exactly. Joint admissible windows (geometry, consecutive velocity, targets, QA) are trainH1=15/72,H5=8/48,H10=0/18; holdoutH1=15/24,H5=9/16,H10=2/6. Rejected/unknown windows remain in all denominators.

Both new native contact-rich attempts remain quarantined. The unrestricted run had confirmed18--27um deep overlap; the restricted2episode diagnostic stopped at its first control on native interval minimum separation-0.103081um versus the preregistered-0.1um gate. Its endpoint meshes were clear, so this3nm exceedance is not another severe endpoint penetration. No threshold was relaxed and no failed prefix enters world fitting. The corrected collector and30CPU regressions were separately published under[collector-closeout-v1]; default wide reset and default envelopeNone remain unchanged.

A separate physical-COM head branch completed250actual perception updates for each seed0/9 from the same original appearance checkpoint. Only1601object-channel parameters are trainable. All128RGB CNN features and goal logits remain bitwise unchanged; counters are perception1250/world0, and the motion fits above keep their original fixed appearance. Against RGB-fitted COM references (not simulator truth), holdout fixed/wrist pixelL2 means change baseline4.724/2.466 to seed0=4.412/2.368 and seed9=4.495/2.095. The unchanged3px object-triangulation gate still accepts16/32total frames,9/23with valid COM references, for both seeds: pixel error improves slightly, geometric coverage does not. No winning seed was selected or deployed.

RTX4090 pure CAD SAT torch.compile checks passed forward/backward equivalence atB1andB8 (gap differences at most3.64e-12m, normal differences5.96e-8; finite gradients). This contains no neural policy, QAT training, Isaac scene or task evaluation. A separate bounded full-physical-control equivalence probe is in progress. Prediction before/after evaluation remains a separate frozen-cohort job; a training loss on different windows is not evidence of improvement. Formal Task2 SR, QAT student results and ACT/DP/pi0.5 fits remain unavailable.


## [round3-world-h1-closeout-20261030] H1 prediction closeout,30 October2026 (Asia/Shanghai)

The fixed-input B1/B8 check passed before batched prediction validation. Two input-qualified holdout windows were repeated only to instantiate batch8; they were not reported as8independent samples. Maximum differences were2.91e-11m position,5.82e-8m/s velocity,1.96e-8quaternion component and1.56e-7reward, all within the frozen tolerances. Model weights/counters were unchanged. These are numerical/throughput checks, not per-robot inference latency.

Full H1 validation retained all24contiguous holdout windows and predicted the15jointly admissible windows (geometry, causal velocity, visible motion target and endpoint-only physics QA). Initial and both10-update models used identical public input/action/target hashes, measured COM/quaternion/velocity and effective CAD-physics config. Mean COM/corner projection errors in pixels were initial hybrid0.258728/1.236335, geometry-matched physics-only0.258651/1.236252, seed0-after10 0.258626/1.236268 and seed9-after10 0.258089/1.235880. Both seeds have a small downward aggregate change, but the magnitude does not demonstrate a substantial advantage over the physical prior. The physical baseline is reused only for motion metrics after its source/config/input invariance check; learned reward/event outputs are excluded.

The20actual motion updates close the diagnostic training chain, not formal Task2 control validation. At10updates,585504and719574nonvisual scalar elements differ from the common initial weights; tensor-coverage totals and nonzero gradient counts are recorded separately. Frozen visual/orientation weights are bitwise unchanged. Every rejected/unknown window remains in the coverage denominator. Old TGS32 endpoint-QA evidence is not new TGS1 physics-rate certification; the quarantined collection attempts were not used. No100-step continuation or long-horizon prediction run was launched after the H1 decision. H5/H10 prediction errors remain pending; available holdout coverage is9/16and2/6 respectively. QAT-teacher, scene, orientation and control qualification remain false; canonical world/QAT still requires the causal COM observer, COM/corner losses and identical teacher/student geometry/R/physics adapter.

Reproducible artifacts: D:/qawm-contact-experiments-20261029/round3/stage1-world-v2/INDEX.json contains the two source-complete training archives and counters; round3/batched-evaluation/h1-comparison.json contains the complete H1 comparison; parity/ retains the numerical check. All owned A100 workers and shared leases are verified released in round3/round3-closeout-release.json. No formal SR, QAT training, selector experiment or baseline policy fit is implied.


## [round3-backend-closeout-v1] Inference component checks,30 October2026 (Asia/Shanghai)

RTX4090 CAD SAT compiled/eager forward and gradient checks passed atB1andB8. The full500us physical control also matched positions/velocities/quaternions/used residual impulses exactly in the tested supported-cube fixture; first compiled-control20--25s timing includes first-use effects and is not a steady planner benchmark. A separate inference-only exact fixed-point candidate preserves all original AD-training loops, exits only on identical solver tuples or an already feasible two-point/floor state, and passed supported/lift/opening checks with zero output differences. One-call physical-component times were eager20.116/72.221/12.774s versus16.141/20.769/5.253s, respectively. These are3engineering cases, not deployment speed or Task2 accuracy evidence. The candidate remains separate from the trained source and has not been promoted to full-model control/training qualification. All6owned4090supervisor/worker PIDs exited, shared lease is available and compute-apps is empty. Evidence: D:/qawm-contact-experiments-20261029/round3/root/gpu-compilation/.

The completed H1 same-cohort comparison is archived at round3/batched-evaluation/h1-comparison.json. All24holdout windows are retained with15accepted; initial/seed0after/seed9after/physics-only COM pixelL2 means are0.258728/0.258626/0.258089/0.258651. Changes are too small to establish a learned prediction advantage. No100step expansion, H5/H10 prediction run, QAT student, selector, formalTask2SR or externalBC fit was started. Both A100 cards and all owned evaluation workers have been released. The next priority is valid contact-motion and visual coverage plus physical-rollout efficiency, followed by floating predictive benefits before formal QAT.


### 30 October2026: matched4k contact diagnostic [round4-dt4k-audit-v1]

A single4kHz matched reset305/first-action probe failed the unchanged -0.1um native-gap gate (-0.108012930um vs old2k -0.103080645um), with400ticks recorded and all19initial non-RGB public fields identical. No new training data or qualification promotion followed. A separate0control serialization-guard rejection remains preserved. CPU actual-CAD SAT/original-triangle intrusion, sparse-SDF voxel scale, native/postsolver phase mismatch, current-CAD composite inertia provenance and adhesion cutoff analysis are archived in campaign/round4/native-physics. A single resolution1024to2048 follow-up is preregistered, awaiting the other owned development renderer window; no result is claimed here. Global/control/orientation flags remain false.

### 2026-10-30 [round4-actual-prediction-QAT-pilot-v1]

Actual low-precision fitting now runs on the native contact-model core. This is a bounded, old-condition prediction pilot, not a formal Task2 success-rate result or a qualified controller. The FP32 teacher is the frozen seed0 diagnostic checkpoint with 1,000 appearance updates and 10 actual motion updates (SHA f8bd5c63e8f04c91382a6ef6580b71ab0034aae1e1eb709c467b70c02f3968a6). Both QAT students retain world_updates=10 and false scene/orientation/control qualifications.

The shared cache contains public-RGB-conditioned graph/imagination/contact/residual inputs and FP32 teacher outputs. It uses the causal RGB-fitted physical COM/quaternion observer, public robot FK/CAD rotations and the frozen CAD contact solver. No exact simulator object state, future visual feature, contact truth, gold-region centroid motion target, untrained event/reward distillation or ranking loss enters this pilot. Train eligibility is15/72 contiguous windows; inspected prediction holdout is15/24, not a fresh test. PTQ uses the common train-only calibration and0 optimizer updates; ordinary QAT and finger-contact-weighted QAT each execute300 real Adam updates (2,250 sampled contexts), seed2026103001, max batch8, LR1e-5. Total optimizer counters become1,310 for both QAT students; these are not300 additional full-physics world-training steps. Numerical changes affect224,100 and224,099 scalar parameters respectively. Reload and frozen-observer checks pass.

The logical/resident model has888,167 parameters. The selected core contains224,716 parameters and17 unique W8A8 Linear/GEMM weights (graph12, pre-physics proposal4, post-physics contact1); the frozen reference stores222,656 signed-int8 weight elements. This count is not a count of measured GPU INT8 tactics. The Q/DQ accuracy reference still executes floating arithmetic; no INT8 deployment speedup or peak-memory result is reported here.

Full H1 physical validation uses the identical24-window cohort, with15 accepted windows,30 visible COM projections and175 corners. COM/corner mean L2 errors in pixels are FP32 teacher0.25862646/1.23626771, PTQ0.25870729/1.23625492, ordinary QAT0.25872123/1.23633341, and contact-weighted QAT0.25865972/1.23631170. These differences do not establish a QAT advantage. Neither split contains a finger-gap-within2um context; training weights span1–1.15643 (mean1.01556), and all holdout weights equal1. This batch cannot validate preservation of adhesive-contact decisions.

Three actual trained-core ONNX interfaces are exported separately, preserving the physical transition boundary. The graph export only regroups independent Linear rows; all30 public contexts match the unchanged FrozenQDQ graph within the original algebraic tolerance. Weight normalization preserves all initializers/codes/scales/axes and changes raw-versus-normalized ONNX outputs by0. Proposal/contact pass the strict PyTorch-versus-ONNX2e-6 check. The graph retains a strict failure(max1.25572e-4): one of510 audited Linear contexts differs by one activation code immediately at a half bin, following FP32 accumulation/roundoff. A separately frozen local quantum-and-dot-product-rounding bound passes every context; no range or holdout calibration is changed. Full H1 COM error for ONNX19-reference core plus the identical GPU physical solver is0.25866216px versus0.25872123px for PyTorch QAT. Four fixed H2 full-physics candidate costs and their ordering are identical. These are numerical checks, not task improvements or deployment latency.

The bounded development closed-loop runner now uses live dual RGB, a separate H2/K4/I1 MPPI objective for lift/transport/release, and no scripted phases or untrained reward/event head. It preserves a declared static-reset velocity prior as unmeasured, and formal endpoint-v2 requires a20um lift. Source/target are regions of one350um support. Startup attempt1 stopped before actions because an imported library cleared CUDA visibility; attempt2 was explicitly stopped before actions after identifying that cause. The repaired source removes import-side environment changes and explicitly sets CVD=0 before SDK import. Attempt3 reaches the live RGB observer with valid CUDA context but its initial COM/quaternion fit is refused, so it executes0 actions and reports no formal SR. Both views, source/config hashes and the incomplete endpoint are retained. The next runner version saves the complete PublicObservation atomically before fitting and fit reason/metrics immediately afterward; visual rejection diagnosis continues without exact reset-quaternion substitution or threshold relaxation.

Artifacts: D:/qawm-contact-experiments-20261029/round4/PREDICTION_QAT_PILOT_COMPARISON.json; selected-core-full-world-reference-v1/comparison.json; closed-loop-attempts/; prediction-qat-archive-sha256.json. No historical checkpoint, result or frozen source was overwritten. Actual TensorRT core build/enqueue is prepared separately and waits behind the renderer owner; no backend tactic claim is made before that job runs.

### 2026-10-30 [round4-actual-trained-core-TRT10-v1]

The actual trained224,716-parameter core now has real TensorRT10.13.3.9 execution evidence on RTX4090. A single bounded owner(PID58506) builds the three frozen graph/proposal/contact interfaces and enqueues each on30 public contexts,90 calls total. Engine inspectors identify12/4/1 INT8 GEMM tactics respectively, matching the17 unique exported weight matrices. This supersedes the earlier329-parameter synthetic operator fixture for selected-core backend coverage, while preserving that fixture's history.

Maximum output errors versus the frozen ONNX19 CPU references are7.45058e-8(graph),8.19564e-8(proposal),5.96046e-8(contact); all pass the retained strict2e-6 check. The PyTorch-versus-ONNX graph half-bin exception and its separate derived quantum/roundoff proof remain recorded. Same-version builder/runtime, strongly typed explicit Q/DQ, original codes/scales/axes and FP32 gates are retained; no manual precision-enabling flag or calibration search is added. The worker finishes in20.44s total build-and-validation wall time, then exits; GPU and shared lease are verified released before the stage-proxy diagnostic owner proceeds.

This is selected-core engineering verification only. No encoder/geometry/physical solver/full-policy engine is built, no end-to-end latency or peak-memory benchmark is measured, and no Task2 success rate or QAT task benefit is claimed. The live controller still needs accepted visual geometry and the development-scene repair. All engines, inspectors,30-case outputs, source bindings and logs are archived at D:/qawm-contact-experiments-20261029/round4/actual-core-trt10-v1/; the primary index is round4/ROUND4_INDEX.json.


### 2026-10-30 Round4 root: current-RGB visibility/rotation repair and numerical backend

- Published endpoint evaluator `cube-lift-place-v2`: default success requires an actual >=20um lift above initial source COM as well as existing stable target placement/tool-withdrawal conditions. Eight semantic CPU tests passed; explicit legacy placement-only replay remains versioned. No historical Task2 success number was changed. Publication audit: round4/root/endpoint-v2-publish.json.
- Implemented pure-tensor tiny contact QP/eigen/solve operations and hoisted constant microstep geometry outside iterative solve. Original active masks/rank thresholds retained. CPU values/gradients and prepared variants passed. Tangential handling requires full-control validation because degenerate floor normal impulses can have nonunique optimal distributions. Training AD backend was not replaced by inference capture.
- Current-RGB diagnosis on old305 initial public observation found a segmentation bug: robot-occluded gold fragments were discarded by largest-component selection. Retaining only observed fragments connected through the declared occlusion mask reduced silhouette RMS2.09px to0.640px with16 starts. Unknown robot pixels remain unknown.
- Grouped silhouettes alone left ~61-degree non-cube-symmetry rotational ambiguity. New frozen observer-v3 additionally checks visible INTERNAL cube edge contrast from current RGB: both views >=12 two-sided known-pixel samples, median contrast>=3 uint8 units and support fraction>=0.5. Original RMS1.25px/P952.25px/IoU.86/8-degree orientation-ambiguity gates unchanged. No reset/simulator object orientation, future frames or diagnostic truth was read. Old305 now passes at16 starts: RMS0.640321px/P951.189014px, ambiguity0.941513deg, IoU.922559/.961494, six supported corners/view. This is an inspected development sample, not fresh evaluation.
- Observer-v3 five CPU tests passed14.02s: actual public occlusion case, flat-gold ambiguity rejection, all24 cube-symmetry crease-score invariance and two import-environment preservation cases. Frozen files: round4/online_rgb_observer/release-v3. Existing v2, old weak labels and source packets preserved.
- CPU-only regeneration of all old8 current-frame weak labels launched under owner375109,900s bound, four workers, CUDA hidden only in child process, immutable original6/2 episode splits. RGB acceptance does not replace original independent physics QA; outputs are a new version.


### 30 October2026: native convex proxy and failed341 [round4-proxy-prefix341-v1]

Requested SDF2048 was backend-capped1250 and produced the identical failed4k trace. A separate stage-only48convex Tip proxy preserved original assets/rendering/material/filtering/offsets and exact runtime mass/COM/inertia/drives after handle rebuild. It passed the single305 geometry gate, but preregistered341failed atcontrol2 with real two-sided~0.5umCAD penetration. Retained3public observations/2actions are unsafe,0complete clean episodes;342-344unstarted. No world data or global qualifications were admitted. SDK STOP/close interactive-pause lifecycle faults were diagnosed and guarded. A single matched16k341two-effective-action diagnostic with per-call before/after pose/CAD/native snapshots is pending; no physics/adhesion/PD/mass/geometry sweep is running. Details and hashes are in CONTACT_EXPERIMENT_CAMPAIGN_20261029.md and campaign/round4/native-proxy-v2.


### 2026-10-30 Round4 root: expanded RGB coverage and candidate-energy diagnosis

- Frozen observer-v3 relabeling completed all128 old public frames with original6/2 split: train51/96 accepted (previous30), prediction-holdout29/32 (previous23). Exact-causal posterior with unchanged independent endpoint QA increases combined H1 train15→35 of72, hold15→19 of24; H5 train19/48,hold14/16; H10 train4/18(previous0),hold4/6. These are development reannotations on the oldTGS32 condition, not new physically qualified contact data/fresh evaluation. Full weak-label/caches/reports and hashes archived round4/root/rgb-v3-old8-labeling; copied cached observer preserves original physical math.
- Actual probe-v4 completed four RGB→MPC→execution→RGB feedback rounds using frozen v3/fast-v4 and matched old305 development reset, but all selected actions were effectively zero. This is an integration trace, not successful manipulation or Task2 SR. Training agent preserves all action, timing, fit and QA records.
- Root reconstructed the frozen CUDA sampling recipe and reproduced ALL4 logged returned sequences byte-for-byte; first public00 RGB posterior COM reconstructed with zero difference. Numerical replay on GPU1 (owner376178/376179,240s bound, completed30.286s) used no simulator state, no optimizer and no environment action.
- Broad original candidates1/2/3 reach predicted max object speed1.174756/.467716/.170476m/s; candidate1 terminalY reaches−82.71mm. Microstep work/energy traces localize huge velocity changes to explicit servo preload (~1.5e−9Ns at500us) from micrometre spring compression. Even a friction-cone-aware boundary-work scale leaves positive single-step KE increments up to78.36/82.25/7.78 times current declared spring-potential plus maximum boundary-work scale. This is a per-step numerical diagnostic, not a cumulative physics theorem. Static candidate0 has no positive excess. Raw and corrected-work summaries both preserved, no original trace modified.
- An independent implicit coupled compliant-drive candidate is under investigation; existing v4 reference/weights/trainingAD remain frozen. Do not fix stalled planning by hiding explosive predictions, tuning costs against outcomes or claiming the four zero-actions as task success. Root replay GPU1 released after completion.


<!-- qawm-contact-implicit-drive-v5-20261030 -->
### 2026-10-30: independent implicit normal-drive candidate v5 and exact-proposal replay

The independent inference candidate removes the demonstrated explicit-drive energy spike while preserving the published v4 and canonical AD training implementation. No model weights, native-scene settings, contact gates, force caps,500us near-contact step or16+24 solver iterations were changed by this candidate.

- Derivation uses normalized impulse j=J/m and the original coupled two-finger Delassus matrix W. With beta=m/(k*dt^2), the unilateral capped spring is the box QP .5*j^T(W+beta*I)j+(vn+positive_gap/dt-e/dt)^T*j,0<=j<=Fmax*dt/m on the original touching rows. Relative boundary velocity enters once. Explicit F*dt preload is removed; subsequent hard-normal reaction uses post-drive velocity and only the remaining force budget. The regularizer is added in the existing local float64 QP calculation; physical state/output retain their original precision. No heuristic velocity clipping is used.
- For the declared m=9.75e-10kg,k=7.5N/m,Fmax=3uN,dt=500us, one static contact with .2um strain changes velocity by .000399792m/s and position by .199896um, versus .769231m/s under explicit drive. The singular opposed two-contact geometry retains balanced1.5uN loads per finger without accelerating the object. A zero-strain100um/s closing boundary produces exactly100um/s total response after drive+hard reaction, not twice the response.
- Six bounded CPU checks passed in .819s: analytic single-contact/no-strain/separation/no-contact cases,32 coupled normal-spring energy/work cases with saturation, balanced gripping/friction/opening, a shared force-cap case, timestep convergence and finite FP32/FP64 AD with a finite-difference check. The isolated implicit normal subproblem satisfies Delta(T+Phi_cap)-boundary_work <= -.5*m*j^T*W*j-m*j^T*bias. This proof does not cover the complete alternating friction/adhesion/position solver. The500us step strongly dissipates the isolated spring's17.9us quarter-period; timestep refinement improves accuracy. Stability is not evidence of fine-scale accuracy. These checks do not train the existing AD model.
- GPU1 numerical replay used the same frozen public-observation00 packet (SHA dfda62a8e5daf5889c2a5b42543754c8dc95e919ca10aa4b47f49f4f6ddc6848), exact reconstructed CUDA proposals and original world10/seed0 neural checkpoint. The full reconstructed sampling metadata is identical to v4 and the reconstructed initial COM difference is zero. Fresh-worker helper origins/SHA match v5. All400 substeps completed in31.133s total job wall time, with0 optimizer updates and0 actual policy actions. This untimed numerical replay is not an inference-latency benchmark, closed-loop success or Task2 SR.
- For candidates1/2/3, maximum predicted object speed changes from1.174756/.467716/.170476m/s to .001078/.002943/.001078m/s. Their terminal COM displacements become[-2.157,-5.008,+3.712],[-2.521,+13.491,+1.998],[-4.367,+10.582,+1.507]um, replacing the centimetre-scale extrapolation failure. Candidate0 ends at[-.190,-.440,+.819]um. The corrected per-step positive-KE/current-spring-plus-friction-cone-boundary-work ratios change from[0,78.3614,82.2466,7.77535] to[0,0,0,0]. This is a diagnostic using the same available-energy bound, not a cumulative physical-conservation claim. First nonzero implicit spring impulses can also absorb approaching-contact kinetic energy at zero initial strain; they are not automatically static preload.
- The independent package is A100 /opt/qawm-contact/round4/contact-implicit-drive-v5 (source-manifest SHA a71d6d7de7372eec0c36b73a7851a8d723384b2fca906804ebf1eecf4856fdbf), mirrored under D:/qawm-contact-experiments-20261029/round4/physics_acceleration/implicit-v5. DERIVATION.md,cpu-checks.json,validation-artifacts.json and actual-proposals-v1/{comparison,status,prediction,microstep-trace,sampling-reconstruction,gpu1-release}.json preserve source and numerical evidence. Owned supervisor376433/worker376434 exited and GPU1 lease was released. Runtime installation must explicitly use prepare_fast_model(model,backend='cudagraph',compile_geometry=True) in a fresh process with v5 helper origins verified; checkpoint restore does not silently promote the candidate.
- Release scope remains an independent inference experiment. Published v4, canonical training AD, production observer-v3, global physical/orientation qualification flags and neural checkpoint counters remain unchanged. The next experiment is a separate H4/K64 offline planner check using the same public belief and independently frozen search recipe. No deployment promotion or real-world result is inferred from this replay.
- New-contact data remain unavailable for world training: the16k native attempt still exceeded the independent penetration threshold (about .54um). There are0 complete clean episodes/0 newly generated clean weak-label datasets. The current-RGB clean-prefix CPU pipeline is frozen with7 contract checks, ready for independently eligible data; failed partial341 remains perception diagnostics only. The physical team is auditing a separate numerical-length-unit change with SI geometry/mass/drive equivalence before any new native probe.


### 2026-10-30 [round4-native16k341-v1]

Matched 16 kHz replay of failed reset341's exact two effective actions completed 3,200 physics calls. Native separation still reached -0.551871494 um and actual CAD -0.538507634 um; exact original Tip triangle surface intrusion reached 0.524080148 um at a selected worst state. Original -0.1 um gate failed; 0 clean episodes, no Task2 SR or qualifications. Before/after full-rate records show persistent geometric interference rather than solely stale cache. Both owned PIDs exited, GPU/lease released. Evidence: campaign round4/native16k-matched341-v1/run. Next isolated 4 kHz SI-equivalent unit comparison is pending, with mandatory runtime SI-equivalence and actual material/compliance audits before actions.


<!-- qawm-contact-implicit-substep-negative-20261030 -->
### 2026-10-30: preregistered substep-coarsening diagnostic rejects every coarser step

Independent sourceca933773eb968ce544c4bb1efb3384ed858f3405a1c283686f32521fe229b167 and protocol0572be475f3ae5a350786d3414ff780ad0da552986ca7c3c641b6df436954f96 fixed dt={.5,1,2,5,10,100}ms before execution on the same public00/exact original four H2 proposals. The500us outputs reproduce the frozen implicit-v5 position,velocity and quaternion arrays bitwise. Every run preserves the initial-belief hash and records its actual dt in the capture cache key. No optimizer,environment action,existing v5/v4 or canonical AD change occurs.

Strict thresholds were maximum L2 position<=.02um,modulo24-cube-symmetry orientation<=.1degree and L2 velocity<=2um/s over all4candidates/both H endpoints. Engineering thresholds were .1um/1degree/20um/s. Finite results and projected-CAD gap>=-.1um were also required. Only the500us reference passes either tier. For1/2/5/10/100ms,maximum position errors are3.057/3.877/6.019/54.520/606.379um,orientation errors2.478/4.492/8.387/10.001/43.609degrees and velocity errors152.05/659.43/848.99/356.01/3964.10um/s. All are finite;2/5ms additionally violate projected-CAD nonpenetration at-.302/-.473um. Endpoint contact modes remain unchanged at1/2ms despite their significant state error, so mode agreement is insufficient for accepting a coarse integrator.

All six cases,including the100ms stress case,are retained. The61.58s total numerical job and per-segment durations are not formal latency or dynamic-truth validation. Nonpenetration here concerns projected model geometry at microstep-start/H endpoints,not continuous native contact. GPU1 supervisor376706/worker376707 exited and the lease was released. No coarser timestep is selected or promoted; retain500us and pursue a separate mathematically equivalent kernel optimization. Evidence is D:/qawm-contact-experiments-20261029/round4/physics_acceleration/substep-v6/{protocol,source-manifest,validation-artifacts}.json and results-v1/, mirrored at /opt/qawm-contact/round4/implicit-substep-diagnostic-v6 and /opt/qawm-contact/round4/implicit-substeps-v1. Clean-contact weak-label generation remains held pending independent physical eligibility.


### 2026-10-30 — [round4-implicit-v5-nonzero-development-failure-v1]

The bounded Task2 development probe reached two genuine nonzero MPC feedback controls with current dual-RGB COM/q estimation, the frozen FP32 world10 model, implicit coupled compliant drive v5 and symmetric multiscale H4/K64/I1 search. The first effective command translated2.199um and closed0.366um; freshRGB then supported a second command translating13.704um and closing14.595um. Native full-rate QA passed the first control and failed the second at the unchanged-0.1um separation gate. The whole attempt is failed; it demonstrates integration and meaningful feedback actions, not task completion, formalSR or a clean training episode. Qualification flags remainfalse. The previous probe-v4 completed four effectivelyzero commands because explicit spring-drive extrapolations injected energy; the exact public-belief numerical evidence and repaired implicit-v5 comparison are retained separately.

The two synchronized planner calls took84.444s and89.600s including physical rollouts/audit extraction, excluding renderer/observer/bridge. RGB observation+fitting took5.799s and5.062s. Both missed100ms. The raw timing JSON inherited candidate_batch=4; the actual frozen manifest, source and proposal traces use64. The raw file is preserved with an explicit correction in the summary. These are development diagnostics, not realtime deployment benchmarks.

All23 remote files(6.60MB) were copied byte-for-byte to D:/qawm-contact-experiments-20261029/round4/closed-loop-attempts/probe-v5 with per-file SHA256, fullPublicObservation snapshots, RGB fit records, estimated-state/proposal traces, timing, isolatedQA and endpoint-v2 evidence. Worker12005 exited and the shared GPU lease was released before the next native-physics owner started.

The separate same-old8-data v3 posterior adaptation completed10 additional real motion updates(world10->20,total1020,perception1000), with frozen vision/orientation,23 accepted training contexts and727670 scalar parameter changes. On the same19/24 accepted H1 holdout windows, COM pixel error changed0.3153100->0.3151794 and corner error0.4409753->0.4409671. This tiny within-cohort change is not a fresh test or newcontact-data benefit. The development controller retained the original world10 checkpoint. Full results and source hashes are indexed in round4/ROUND4_INDEX.json.

No complete clean new contact-rich episode is currently available. Failed native4k/16k/unit experiments are quarantined. The earlier ordinary/contact-weighted QAT pilots each ran300 core-distillation updates and real17-core INT8 backend validation, but their zero finger-near contexts and disabled event/ranking losses do not establish contact-aware task gains. Before new contact training, implicit-v5 tensor full-H1 NN-to-motion AD/finite-difference validation is a separate0-optimizer numerical task. For a future9-observation episode, H10 is insufficient rather than padded.


### 2026-10-30 [round4-native-units-closeout-v1]

Corrected scale10/unit1e-4 static SI audits passed, but zero-action first physics tick destabilized the articulation: pinch4.159mm/cube y3.421mm motion, native gap-0.626620um. The condition is unusable;0target341controls/0collected371-374episodes, no Task2SR. Two prior audit-only mistakes (live-USD limit baseline and scale-aware rotation extraction) were independently reproduced/fixed and preserved. GPU/lease released. Actual materials have zero compliantK/C; nominal finger-cube friction combines to~0.8. Next independent candidate uses originalunit1e-3/4k and only forcecap3uN->30nN, with full-condition hashing and conditional four nine-frame random episodes after full probe QA. Source physical modules remain the original4k version; no qualifications promoted.


### 2026-10-30 — [round4-implicit-v5-fullH1-AD-FD-incomplete-v1]

The independent implicit-v5 tensor-path fullH1 derivative fixture completed on actual public00 RGB/K/robot telemetry and a frozen reconstructed generic candidate1 action. The200 physics microsteps all included at least one estimated finger gap below2um. Tensor forward took68.12s and backward49.12s, peak allocated654180352bytes; total147.66s is numerical debug timing. Tensor versus CUDAgraph inference physical position/velocity/quaternion/angular-velocity outputs were bitwise equal. Motion gradients were finite and nonzero for fusion, posteriorGRU, graph, imaginationGRU, contact head and residual head; reward/event heads had no gradient. All parameter/buffer digests were unchanged,0 optimizer updates were added, originalworld10 counters and false qualification flags were retained.

The central finite-difference check did not agree: residual_head.2.bias[5],epsilon0.001, AD=-4.58446e-6 versus FD=-0.104904. This establishes neither a validated contact-training derivative nor an optimization benefit. FP32 resolution/contact active-set sensitivity must be separated from an implementation derivative error before newcontact fitting. Raw status records job completion, while ROUND4_INDEX explicitly records full_H1_AD_qualified=false and finite_difference_passed=false. GPU0 worker378473 and supervisor378472 exited, the shared lease was free and no compute app remained at release. Evidence: round4/implicit-v5-h1-AD-public-v1.

A separate development-timing-budget-v1 source version fixes the inherited four-candidate timing label at its source. The runner derives horizon/candidates/iterations and resident learned precision from the actual planner and validates metadata at initialization and writing. Two CPU regressions passed, including rejection of an inherited candidate_batch=4 label forK64. It starts no GPU/SDK job and changes no model/planner math. Historical attempt sources/raw timing files remain unchanged.


### 2026-10-30 [round4-force30n-clean4-v1]

Originalunit1e-3/4k with only declared gripforcecap3uN->30nN passed the same341two-action native/independentCAD/original-surface probe. Same SDK then completed all4fixed random9obs episodes371-374:3train1hold,36obs32transitions,12800physics calls, all originalgeometry gates passed. Native pool min-0.018693um/CAD-0.041721um; dense near-contact/reaction coverage. Final public-only manifestc1928f19.../mask476ae020..., full-conditiona029561d..., campaign round4/native-force30n-contact-bootstrap-v1/run/collection/public-dataset-v1. All4attempts preserved, no successful demonstrations/Task2SR/optimizer updates/globalqualifications. Publicprefixes/final aggregate sent visual+trainer for frozenRGB labels then separate diagnostic fit.30nN actuator prior must match every future baseline; transient reaction may exceed drivecap. Owner16603/16604 exited/GPU+lease released; raw/privateQA/source verified onD, C kept free of new rawdata.


<!-- qawm-contact-30n-current-rgb-label-freeze-20261030 -->
## 2026-10-30: contact bootstrap RGB label delivery and rejected compiler candidate

The independent 30 nN native condition produced four complete 9-observation/8-action public episodes, 202610371–373 assigned to training and 202610374 to prediction holdout. The collector's Boolean curation retained all 32 transitions. These are short random bootstrap trajectories, not successful demonstrations, a task success evaluation or global scene-physics qualification.

- Full native condition SHA256: `a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8`.
- The original collector public manifest is unchanged: SHA256 `c1928f19ef9402862d2981b5af6feec4e91c317815a563e7e3a8ea15bec0b202`; Boolean quality mask SHA256 `476ae0205f3df983db201822125d8c4801090110486839a571d51856afd51131`.
- Frozen production observer-v3 current-frame RGB/CAD fitting was run independently on every frame, without future warm starts, simulator object truth or reset-pose inputs. No acceptance threshold changed. Per-episode accepted fits are 5/9, 3/9, 8/9 and 9/9. All 36 raw frames and all rejected labels remain in the public denominators.
- Final five-field image-space sidecars and current-frame measurement caches: A100 `/opt/qawm-contact/round4/contact30n-labels-final-v1/labels/manifest.json`, SHA256 `b162d2cee5320f3c79bbca1244e189b729417714663063ff1217dc770c8e8b02`. Existing prefix label/cache/report bytes were copied unchanged and rebound to the exact final collector manifest after every raw-shard, split, frame count and source hash was checked. Prefix provenance remains in `labels/provenance.json`.
- Static causal RGB/CAD coverage, without dynamics rollout: training 16/27 fresh fitted poses and holdout 9/9. Estimated absolute finger gap is within the existing 2 micrometre gate for 15 training and 9 holdout frames; this is not contact truth.
- With the existing four-frame history convention, H1 terminal-supervised eligible windows are training 4/15 and holdout 5/5. H5 windows containing any supervised future step are training 2/3 and holdout 1/1, while windows with an actual H5 terminal target are only training 1/3 and holdout 1/1. H10 has zero windows. `terminal-target-coverage.json` preserves per-offset target masks; internal H1 supervision must not be called an H5 prediction result.
- Raw mirrored public dataset: A100 `/opt/qawm-contact/round4/contact-bootstrap30n-public-dataset-v1`; corresponding D archives use the same directory names under `D:/qawm-contact-experiments-20261029/round4`. Local archive-manifest SHA256 is `cb93bb6ac2f891113ac74cf2489c2c352e07524e40f585195c168ef0ad58d780`.
- The delivery performs zero optimizer updates and zero physical rollout. Subsequent core-only QAT must calculate its own current-posterior/next-recorded-action eligibility rather than requiring future pose labels. A matched 30 nN actuator profile must remain installed across observer calls; the legacy 3 micronewton hard-reaction guard is a separate quantity. Finite gradients do not establish correct physical AD, so this delivery does not authorize a claim of validated contact-world training.

The independent fixed-B4 implicit-v5 Inductor candidate was also fully archived and **rejected for deployment**. It compiled one graph in 327.699 seconds without graph breaks or recompilation across 405 calls, and single-microstep/lifetime checks passed. However, the exact public00/logged-four-proposal H2 replay differed from the retained CUDA-graph reference by 2.084 micrometres in position, 606.014 micrometres/s in velocity and 2.722 degrees modulo cube symmetry. These fail the frozen strict numerical agreement limits. Kernel/debug timings therefore do not establish an interchangeable full-control backend. The original implicit-v5 source, 500 microsecond integration, CUDA-graph release and training AD remain unchanged. Logs and failed comparison are at A100 `/opt/qawm-contact/round4/implicit-inductor-B4-v2` and D `round4/physics_acceleration/inductor-b4-v5-loader-v2/results-v2`. Its two worker PIDs exited, GPU1 shared lease was released, and no further GPU work is queued by the visual-belief agent; release-check SHA256 is `eb1d57dd0c3249e396284f488b95521c389990b01e2315c7eb833a8e5daa1d1a`.


### 2026-10-30 — [round4-clean-contact-core600-and-matched-dev-v1]

Four complete near-contact random-exploration episodes are now actually available under the fixed30nN motor condition:371–373train/374prediction-holdout, each9realRGB observations and8executed actions,36observations/32transitions total. The immutable public aggregate manifest is c1928f19ef9402862d2981b5af6feec4e91c317815a563e7e3a8ea15bec0b202; independent boolean quality-mask SHA476ae0205f3df983db201822125d8c4801090110486839a571d51856afd51131. Fullnativecondition a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8 records originalunit1e-3/4kHz/stage-only48convex proxy and30nN motor force. Frozen current-RGB fitterv3 accepted25/36frames(5,3,8,9); all rejected frames remain masked. Label manifest b162d2cee5320f3c79bbca1244e189b729417714663063ff1217dc770c8e8b02 binds the original aggregate and3/1split. These are clean restricted-domain data, not global physics/control qualification or successful demonstrations.

An independent split-force predictor profile separates actuator/preload30nN from a finite3uN hard-contact numerical guard, whose hit invalidates the diagnostic. Both fields enter the kernel cache key. The immutable profile manifest is0f72d1c9b4c1fdf46fb0c771fe32e2565a3c7681c491bf883cc9d50f5c57643e; restoring weights requires explicitly reinstalling this full-condition-bound profile. Five CPU tests passed, including a collision reaction above30nN but below3uN, finite inactive contacts, cache invalidation and mutation refusal. A realpublic371 first-frame H1 forward withworld20/currentRGB estimated COM/q was finite across200microsteps; maxmotor preload29.999999nN, hardreaction2.234nN, no guard hit,0optimizer updates.

The contact-covered neural-core distillation pilot actually ran PTQ0updates, ordinaryQAT300updates and contact-weightedQAT300updates from the sameworld20 FP32teacher. All three train-only calibrations had exactly identical initial tensor/buffer digests; ordinary/weighted used the sameorder/seed2026103001/LR1e-5/maxbatch8,2100repeated contexts each, observer freeze atupdate50 andW8A8 full signedrange. Current causal accepted contexts were14/27train and6/9hold(all14/6estimated finger-near,3/1static-reset bootstraps and11/5consecutive-visual velocities). Train contact weights ranged1.447–2.922(mean1.966,std0.468). No future state/feature, privileged target, event/reward or ranking loss was used. The worldmotion counter remained20, totalcounter1020forPTQ/1320forQAT; scalar parameter changes were224332ordinary/224331weighted; nonselected parameters unchanged, checkpoint reload and FrozenQDQ comparisons recorded. All qualification flags remainfalse. This is600core-distillation updates, not600fullphysics world-training updates.

Core heldout normalizedMSE sum was2.1140e-4PTQ,2.3515e-4ordinary and2.2899e-4weighted; trainingMSE decreased but heldoutcore error did not improve. FullH1 prediction used the same5overlapping374windows(all5accepted, identical input/action and initial measured-state hashes), matched30nN physics and originalRGB COM/corner targets: FP32 COM/corner1.14046/1.31688px, PTQ1.15470/1.31244, ordinary1.13211/1.27296, weighted1.12593/1.27508. These small single-episode conditional differences establish no taskSR/generalization/contact-protection gain. Newweight-specific INT8engine speed was not measured; the prior17core INT8engine result belongs to the older pilot. H5 metrics were not run;9frames are insufficient forburn3+H10, with no padding. Evidence: round4/CONTACT_CORE_QAT_COMPARISON.json, contact-core-* and contact-H1-*-v2. The original evaluatorv1 failures were global-versus-per-episode collection-policy metadata mismatches; an independent reader preserves the originalmanifest, originalsplit and original shard validation. Two actual-data CPU regressions passed, including H10 refusal.

The matched30nN/world20 live development run probe-v6 executed4nonzero feedback controls with v3 currentRGB, implicit predictor and multiscaleH4/K64/I1. The first3controls passed original full-rate QA; control4 failed at native minseparation -0.133623922um(left),-0.007371800um(right), against unchanged-0.1um guard. The whole attempt is failed and excluded from training/taskSR. It is not a successful pick-and-place. Actualplanner calls83.792/82.156/83.241/95.899s(mean86.272,p9594.083s), RGBobserve+fit6.482/4.662/4.483/4.273s, all4missed100ms. Timing now derives actualcandidate_batch64,horizon4,iterations1 andFP32precision fromplanner instead of inheritedhardcode. Full35files/12.73MB, complete publicinputs/proposals/physicalpredictions/isolatedQA/endpoint and hashes are archived in round4/closed-loop-attempts/probe-v6. Native QA reports remain isolated from action selection. Workers21906/21907 exited withoutkill and the4090lease was free; bothA100leases were also free with allownedworkers gone.

Fullworldmotion fitting remains paused. The FP64physical AD/FD replay isolated an important nonsmooth residual-cone apex: the captured right-contact residual was zero, the selected inside branch gives identity AD, while a pure tangent directional derivative has factor mu^2/(1+mu^2)=0.26470588. Independent CPUcomponent checks matched velocity-solver AD andFD to about1e-13, and the second position projection was identity. FullH1 perturbations also changed discrete support/residual/SAT modes. These facts separate a nonsmooth parameterization boundary from a claim that all physics AD is wrong or validated. Neither the new QATpilot nor the failed liveattempt promotes an AD/control qualification. Further optimizer/seed/MPC searches were not launched.


### 2026-10-30 [round4-contact-local-map-cpu-v1]

CPU-only oldimplicit-v5/3uN audit isolated captured first-microstep mismatch to zero-residual cone-apex branch; local velocity AD matches FD after correct FP64 input-direction isolation. Exact original position function has an independent20nm discontinuity counterexample; flat-square pressure numbering changes full-core response. These are archived counterexamples/candidate boundaries, not deployed fixes or qualifications. Index D:/qawm-contact-experiments-20261029/round4/contact_ad_v1/index.json, mirrored4090campaign/A100round4. Next motionfit requires new residual-set semantics and continuous/unique contact mapping; no newGPU/optimizer job run.


### 2026-10-30 independent bounded continuous position candidate [round5-position-v1]

An independent predictor-only candidate replaces active-contact-count averaging and the pinch branch with a fixed declared-mass metric projection over object translation and a shared increment along the actual CAD prismatic axes. Finger mass is the immutable USD MassAPI29.86336326599121 times1e-6kg/unit for each finger; joint hardware bounds0..499.9999702um and the same per-microstep50um/s limit are enforced across both projections. The separate floor correction uses the deepest rotated cube corner. A finite active-set QP solves the fixed-metric halfspaces; unresolved nonlinear CAD overlap or joint/kinematic inconsistency marks the candidate invalid. A live Bool[B] feasible audit ANDs every projection of a whole control; the planner must additionally AND controls over the horizon and check the re-rolled MPPI mean. No native condition, original0.1um guard, frozen model/source, GPU checkpoint or qualification flag is changed.

CPU and bounded leasedA100GPU0 numerical tests passed. The complete feasible20nm multi-contact map has AD.5 and centered FD.49999999998..500000019 as epsilon decreases1nm to1pm, eliminating the original finite jump. The old100nm overlap cannot be repaired within the real500us25nm/finger budget and is explicitly infeasible; its larger-budget analytic counterexample is continuous. Rotated-floor exactness, free-state identity/unchanged kinetic and potential energy, persistent failure AND and a200-call position-map chain were checked. This chain is not a full learned-world H1 derivative test. Actual24-slab CAD at a20nm numerical perturbation of publicprobe-v6before-action03 has AD1.6314667028e-5 versus FD1.6314667716e-5(1nm) and1.6314650775e-5(.1nm). The unmodified publicRGB belief initially penetrates the declared floor1.21494um; this invalid-start repair is recorded explicitly and is not evidence of passive physical contact. Whole-world H1 AD/FD remains pending the independently repaired pressure/residual integration. No optimizer or SDK job was started. A100GPU0 test worker exited and released its lease; no child-owned GPU process remains.

Evidence/API/source manifest: D:/qawm-contact-experiments-20261029/round5/position and A100 /opt/qawm-contact/round5/position. Candidate SHA54efd8d8ac1a5686a1961d3073fc6afb49b25f049c4320261dc849867270b79b; continuous_position.py SHA0b5d058f38e2adc2bde9d26fffb601254fa03b2fc4af71f3819cf77c5224e846; small_position_qp.py SHAe53186a3bdaa30fff4a78fcce8ff63563b8940c788f7398e77b51d64812a2c5b. SourceAPI preserves old constructors; explicit public fingerq binding is preferred. Existing native30nN fullconditiona029 remains unchanged.


### 2026-10-30 long native contact cohort and frozen RGB labels [round5-long-contact17-v1]

The bounded native-force30n-long-contact-v2 job completed all4prespecified groups501–504:501–503train/504prediction-holdout,17RGB observations and16seeded correlated-random effective5D actions per episode,68observations/64actions/25600collection physics calls. The samea02930nN/4kTGS1/stage48convex condition and original-0.1um full-rate native/support/independentCAD QA were preserved. All4whole episodes passed; there were no failed/unstarted prefixes in this data batch. The earlierSDKv1 failed after approximately132s with missingcad_private before anytarget/collection control and is preserved. A separatev2prelaunchCPU package-path error is recorded as aroot-message attestation because no standalone raw receipt exists. Owner61490/worker61491 exited, nvidia compute-apps were empty and the standardqueue.lock was acquired nonblocking then released. No newSDKjob or optimizer was launched by this archival/label pipeline.

An independent17-frame contract and publisher replaced no old9-frame artifact. ActualPublicObservation fields, effective actions versus nextprevious_action, scalar rewards, source hashes, whole16-control Boolean QA and unchanged splits were checked before public export. Complete episode prefixes were frozen as each finished, then their unchanged public shards and label artifacts were bound to the final complete aggregate with0refits. The original frozen onlinev3current-frame fitter1e0ce868cc34660d20aa6409b6b01760706f433feb6bc3bb66395125c693c109 accepted7/15/14/12frames in501/502/503/504 respectively(48/68total). Every rejection remains present and masked. Root's separate support-constrained visual candidate was not used in these labels; no simulator object/contacttruth or future frame initialized fitting. The independent public pipeline's13CPU contract tests passed. The oneCPU public-publisherMini namespace failure and its empty failed output were retained; explicitprojectrootPYTHONPATH fixed the import without changing nativecollection.

Burn3matches the existing trainer:observe0,1,2,3,thenaction3predictsobs4. RawH1/H5/H10window denominators are39/27/12train and13/9/4hold. Strictallfuture-validwindows are23/13/3train and6/2/0hold; maskedmotioneligible are23/15/3train and6/7/4hold; terminalHvalid counts are23/13/3train and6/4/1hold. Everyoffset targetmask, COMview count, corner visibility count and allQA/currentgeometry/consecutivevisualvelocity stage counts are stored. A partially observedH10window is not complete10-step validation; the singlehold terminal target has no multi-seed/generalization support. These data remain restricted-domain randomexploration, not successfulpick-and-place demonstrations orTask2SR; globalphysics/orientation flags remainfalse.

Privateposthoc QAcounts show38/64controls with nativecontact-buffer samples on at leastonefinger. Mostcontact is single-sided; the sum of the per-control maximum possibleleft/righttick intersections is at most51/25600ticks(0.20%). This is acontactcoverage limit, not a measuredgrasp rate. That census stays inPRIVATE_CONTACT_COVERAGE.jsonoutside the public training data. Newpregrasp/heldreset curricula, ifneeded, require a separate explicit protocol rather than relabeling this cohort.

FinalpublicmanifestSHA5a98c638ecd80714086534aa3efcfcb2504ddeb6f8e0bcbf58c7910a9cb5865f; publicwholemaskdd39bdcf8edfc3762cae76a5e91455f10c2de0193f3b718f44869a2547a87acf; RGBlabelmanifestc87741763d059263b78f04b1b549775b87f15e903ce5d7f814edb2e565095990. Fullreport/API/source/attempt records: D:/qawm-contact-experiments-20261029/round5/long-contact-cohort-v1/COHORT_REPORT.json; matchingA100 /opt/qawm-contact/round5/long-contact-cohort-v1. Nativev1/v2complete source/status/failedattempt/rawQA archives are onD; A100publicdata/labels andBoolean/hash curation stay separate fromprivatepose/force QA. Oldrawdatasets, frozenmodels and qualification flags were not overwritten. IntegrateddynamicsAD/feasibility qualification is a separate prerequisite for newworldmotion fitting.


### 2026-10-30 force metadata erratum and same-sourcev4 weak labels [round5-long17-metadata-v2-and-v4]

The17-frame publisher contained ametadata error:the length8to16regular-expression migration also changed the scientific exponent of3e-8to3e-16 inpublic_actuator_constraint.grip_force_limit_n. This error was identified before the newQATcache launch. Actualnativea029config/30nNforce, observations, effectiveactions and allRGBlabelinputtensors were unchanged. Frozenpublicv1/labels/source were preserved. The correctedmetadata-onlypublic-dataset17-v2 derives the force fromthe independently bounda029fullcondition; unchangedshards were hardlinked and allhashes verified. FORCE_METADATA_ERRATUM.jsonrecords old/newvalues,causeandbindings. The correctedpublisher lives inpipeline17-metadata-v2; the oldpipelinehas adeprecationnoticeand exactfaultysource remains archived. Nophysicalparameter, maskeligibility, tensorvalue, imageortrainedweightwas changed for this correction.

Newpublicmanifestec1745e67c8af73b7a0c1156ecb65c6d7866c27f96505623b0e4d4c44633b3b1; Booleanmask68356ca5128f29809ecdc6f7f44856b5a10e1b21107d8b2492763c83aab1366f; unchangedv3labels reboundto thenewmetadata have manifest7f81dd496f8376dbdd030076247bdfe0c5afa1ab381ff0b09143232d2cdf00d4. The original datasetandlabelversions remain readable. Runningtrainingwith explicit correcta029/30nNwasnot interrupted; newQATprotocolcould bindv2directly. COHORT_REPORT-v2.jsonandwindow-inventory-v3-cohort-v2.jsonsupersede onlymetadata provenance, withunchangedcoveragecounts.

The independentknown-support current-RGBv4source840bacad43fabd1f5cd76c6f5dbd3df0ecffc802e946fdca0b5ff55a456d81f9 generated same-source future2Dlabels/causalsensorcaches for allfour episodes. Root'salready-run501artifactwas reusedafter source/file/all17currentinputhashchecks(6/17accepted,0refit);502–504were newlyCPUfit(15/15/12accepted). All68frames andeveryrejectionwere retained; the total48/68accepted equalsv3totaland isnot acoverageimprovementclaim. Aclosing auditverified all68sourceRGB/proprioception/supportinputhashes, label/report/cachefilehashes andacceptedmasks against the frozen source. It reads onlypublicobservationsand declaredsupportprior, withnofutureframeinitializationorsimulatorobject/contacttruth.

labels-v4-support-cohort-v2/manifest.jsonSHA890b26ab983416a234b3a9cd39e75d1e4ffe62a837b2ed11457d00b0a6df3af9 binds thecorrectpublicv2manifest. TrainstrictH1/H5/H10coverage23/13/3, maskedmotioncoverage23/16/4, terminalcoverage23/14/4; holdstrict6/2/0, masked6/7/4, terminal6/4/1. Root/infrareceived thecompletephysical-source-alignedv4traininglist whilev3training/labels werepreserved. Nooptimizer,GPUorSDKjobwaslaunchedbythislabelbranch; CPUownerscompleted.

Aminimal centered-near-contact developmentreset was separatelyfrozen without anotherGPUtrial: env.reset(seed=202610591,hand_offset_m=(0,0,0),aperture_m=53.2e-6,object_offset_xy_m=(0,0)). The idealdeclaredCADcase hasbothouterSATgaps+0.245564um and needlefloorclearance5.099948um; thispositiveSATlowerbounddoesnot certifyactualadhesionrangeorgrasp. Existinginitial-geometry/RGB/full-rateQAand original52.508729umpubliccommanddomain remainrequired. NoobjectDOF, weld, postresetposecorrectionor scriptedgraspwasintroduced. The independentbilateral-reset-curriculum-v1/preregistration.jsonSHA06672f967713e6b5386c183e46c6a2c1c1d6d585f4f6c3597be923d1604c924f andreset_candidate.py areonD/A100/4090forroot'snextdevelopmentrun; noreserved601–604groupwascollected.


## [round5-main-experiments-launch-20261030-v1]

User priority: stop expanding numerical edge-case investigations and proceed with paper experiments.

The independent continuous-position and load-aware residual components passed their CPU/GPU checks. One full B1 H1 case completed all200 microsteps with valid physical constraints and finite nonzero motion/residual gradients (F78.719s/B88.018s numerical debug,0 optimizer updates). Integrated-v3 release5c92647442dc6e851189b7b92635192953c8e920c66ae67b3d8ad6019aae7b84 retains invalid-candidate masking; remaining degenerate candidate failures are recorded rather than endlessly investigated.

Long-contact cohort:4 complete whole-QA-clean17-frame episodes,68 observations/64 random actions. Authoritative physics remains a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8 (30nN motor/3uN reaction guard). The public-v1 exporter force exponent typo is corrected metadata-only in public-dataset17-v2 (ec1745e67c8af73b7a0c1156ecb65c6d7866c27f96505623b0e4d4c44633b3b1); all original tensors,failed records and labels remain. v3/v4 labels are separate information conditions. Strict v3 train H1/H5/H10 windows23/13/3; hold6/2/0.

Actual GPU0 worldfit owner388348/worker388349, A100 /opt/qawm-contact/round5/worldfit17-v3-sourcev3-seed0: first true motion optimizer update produced world0021 (initial20), SHA f8fe25a11993298eadc8293fb6a5f93495a7fd0ac2975ff716dca9bc049fc7aa. Target10 new updates, flags unchanged. v3 current RGB and future labels match.

Actual GPU1 long-core QAT completed PTQ0/ordinary300/contact-weighted300 updates, teacherworld20 and same corrected17-frame cohort/calibration/order. Hold mean NMSE1.867e-4/2.842e-4/2.785e-4, respectively; no overall QAT improvement claimed. This is core-distillation/fake-quant training, not whole-physics INT8 deployment or task success. Numerical same-physics prediction comparison continues.

4090 native pilot owner3097 launched with5520s owner bound and5400s worker bound, fixed32 decisions, world20/integrated-v3/known-support-v4 observer. Reset591 is the separately declared centered positive-clearance initialization(ap53.2um,hand/objectXY offsets0); cube remains on support, no initialized grasp/lift/postreset correction. H12/K64/I1 four-control-knot warmstarted candidate-shooting MPC returns the first action of an already-scored best feasible sequence, avoiding a duplicate mean rollout. This is explicitly a shooting-MPC profile, not silently relabeled native MPPI; comparison models must share it. Full-rate native and independent CAD/support QA remain. Formal300-step endpoint is unchanged; fixed32 pilot is developmental, not SR. Output campaign-20261029-v1/round5/closed-loop/pilot-v8-world20-centered. No successful Task2 pick-place is claimed at launch.

Camera handoff:4090 /opt/data/private/qawm_assembly/Mini/contact_physics_v1/arm_environment.py, ArmBallEnv; arm_config.py, ArmSceneConfig. Live files were hash-checked identical to round5/native-force30n-long-contact-v2/source/contact_physics_v1. Actual config is that run/scene-config.json; dual RGB order fixed_detail,wrist,512px.

Progress index D:/qawm-contact-experiments-20261029/round5/ROUND5_INDEX.json. No paper source/qualification flag was changed.


### 2026-10-30 centered native development pilot v8 [round5-native-centered-v8-failure]

The actual4090 pilot-v8-world20-centered used frozen sourcebundle7e70859e3e32c8f8836126b54dc70a81d6b16c4f071ae3be7d9c151578a8c664, world20checkpointfb83bc4a5d2e8d5c5ce3fcba794bec866eb3566b50fb80a4114a8df7bde26edb, a02930nN native physics, centeredreset591/aperture53.2um and currentknown-supportv4RGB. It passedSDK initialization and the initialRGB gate, then attempted genericcontrol-knotH12/K64/I1planning with the lowestcostfeasibleshooting returnrule. The fixedbudgetwas maximum32decisions, not formal300stepTask2SR. The firstplanningcall raised No finite physically feasible sampled trajectory, soactualexecutedactions=0. Totalworkerelapsed473.037s; phaseplanningwas firstrecorded at137.912s, making about335sbetweenplanningstartandfailure(finalizedstatus timing, not a completed per-action inference benchmark). No claim ofsuccessfulcontrol ornativeexecutionphysicsfailureis possible because noactionwasexecuted.

Owner3097/worker3099exited, nvidia compute-appswereempty and the standardqueue.lockwas acquirednonblockingthenreleased. Originalstatus cleanup=app_close_pendingwaspreserved; OUTCOME_AND_RELEASE.jsonrecords actualexternalexit/leaseevidence. There wasnoautomaticrestart,nochangedthreshold/physics/sensor/target,andnoadditionalnumericaldiagnosticlaunched after the allcandidatefailure. Frozen264sourcefiles21.59MB andall16resultfiles2.85MB, publicobservations/currentRGBbelief/images andisolatedevaluationwere mirroredtoD:/qawm-contact-experiments-20261029/round5/closed-loop-native-v8. A100 /opt/qawm-contact/round5/closed-loop-native-v8receivedpublicinputs/results/metadataonly; isolatedQAremainsseparateonD.

A matchedresidual_off runnerdelta andlaunchtemplatewereprepared butnotrun: D:/qawm-contact-experiments-20261029/round5/closed-loop-residual-off-preparation-v1;4090campaignround5/closed-loop/residual-off-preparation-v1. It explicitlyrequests imagine(mode=residual_off), retainsthelearnedcontactgraph/historyandbasephysicalsolver, andisnot calledphysics_only. Position/base/livecombinedfeasibilityandnativeQAstaymandatory; onlyanabsentresidualmap'sauditrequirementbecomesnotapplicable rather than inventingavalidflag. AllH12/K64/I1/4knots/bestscored/591/32/costs/sensingremainmatched. Syntaxcompilepassed; candidate sourcemanifestd91783919ce5b54ea539d5ffd15a57950ed11837e2de3c9f13763e51568c3173. SDK/GPUworkwasnotstartedfortheablation.


## Round5 training_infra: bounded warmup8 and direct forward completion (2026-10-30)

The frozen initialization warmup is NOT the formal full model and is NOT a matched ablation. GPU0 added 8 actual pure-motion optimizer updates (target10), world20->28 / total1028 / perception1000. The39 completed attempt records contain8 updates,19 input/target rejections and12 physics rejections; attempt40 was interrupted without an update after the1800s soft budget, by owned SIGINT at1842.62s before the1850s external hard timeout. No SIGKILL or qualification promotion. Original failed/KeyboardInterrupt status is preserved; finalization.json binds the last real saved checkpoint rather than inventing completion. checkpoint.pt is byte-identical to checkpoint-world0028.pt, SHA7a7b1885953c283a3b3e15af71b1fd6ecd5c51da91888b14624207389817a978. Frozen vision/orientation and actual counters were verified by CPU reload; optimizer/sampler/RNG states are available for exact continuation.

The original same-v3 full13-window held504 comparison yielded0 accepted before AND after:7 input/velocity/target rejects+6 physics rejects. Paired COM/corner errors remain null, not fabricated. D evidence: round5/WORLDFIT_WARMUP_H1_COMPARISON.json and worldfit17-v3-sourcev3-seed0/finalization.json. These8 updates do not establish heldout improvement.

The direct forward cause was separately captured from existing hold504/window1/micro1: a failed base normal solve returned incoming gravitational fallback velocity while live load metadata described another velocity. Its normal violation4.67228e-4m/s could not be fixed by the bounded5.19615e-7m/s learned increment. The new independent integrated-release-v4 replaces failed corrective normal loads with ONE coupled total-normal QP after removing/reconstructing the old normal contribution, preserving gravity/adhesion/motor/tangent exactly once. Same-resultant floor pressure keeps existing tangent lower bounds. Original normal/cone/nonnegative/guard/complementarity/finite and normal-energy checks decide validity, with no physical tolerance or iteration-count increase. The full unchanged13-window forward-only evaluation at world20 then recovered4 accepted windows[0,2,3,4],7 input rejects and2 physics rejects: COM0.988996px on8 points, cube-symmetry corner1.479291px on42 points. This is implementation-repair coverage, NOT a learned-method gain or task success. Release SHA7f8668bfe430ae1d3036253c267594234a86a1d945c5af15f151e472976d0a74.

Integrated-release-v5 separately aligns the baseline cone and disk arithmetic comparison with an eps32*(norm(T)+radius) floating-operation envelope (zero operands->zero bound); physical radius and original final eps64/force/work guards are unchanged. Existing12 residual/normal regression tests passed in6.78s. The previously blocked full H1 reached198/200micro with valid base/residual but position failed at public-FK error20.11677nm>20nm. This failure is retained, not called an AD pass. Exact public-derived pre-micro state/action/context is saved in completed-runtime-v5-position-packet/failed-public-derived-state.pt; contact_physics is making an independent CAD/q tip reconstruction fix rather than changing the threshold.

The formal r_theta(b,a,Jphys) callback hook is implemented independently. physics.step accepts a Tensor or callable(live_solution,dt)->control-period impulse Ns[B,3,3] in the physical FP32 device/dtype. Runtime alone multiplies by dt/control_period once. An actual public-state microstep verified all19 state tensors, used impulses and raw-control gradients bitwise equal to the Tensor path; gradients finite/nonzero, one callback, scaling.0005/.1=.005,0optimizer. Source integrated-release-v5-hook SHAe41c2913c8ac18ecfc204b0c19d09a417df900fde90c2a42c7395f955d7db3d2; report formal-residual-hook-v1-results/report.json. This is interface evidence, not trained-task evidence. Formal full-joint training/ablations will bind the final common runtime, learn RGB geometry/features/history/graph/prior and supervised heads with the complete objective, use multi-H1/5/10, and retain physical/MPC guards; this warmup is not substituted for that work.

All listed evidence is mirrored under D:/qawm-contact-experiments-20261029/round5 with TRAINING_AND_FORWARD_EVIDENCE_SHA256.json. Paper files and old frozen releases/checkpoints were not overwritten.


## Round5 training_infra: complete shared runtime-v6 ready for formal model training (2026-10-30)

Runtime /opt/qawm-contact/round5/integrated-release-v6 raw manifest SHA71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38. Includes explicit30nN motor/separate3uN reaction guard, failed-base total-normal completion, loaded residual, drift-free declared-CAD/public-q FK, and current-physical-load residual callback. All old releases immutable; no physics/action/guard simplification.

Same previously failed actual hold504/window1:200/200 microsteps all component guards valid; normal completion3times; forward 81.52500173449516s/backward 52.58750416338444s, peak1110918656bytes. Vision/fusion/posterior/graph/imagination/contact/residual motion gradients all finite/nonzero. Zero optimizer updates, world20 network/counters unchanged, qualification flagsfalse. This uses the existing causal v3 RGB-fit physical estimate to validate runtime AD, not the new fully learned geometry main model. Evidence: round5/completed-runtime-v6-H1/status.json and FORMAL_RUNTIME_ABI.json. Owned390196/390197 exited, both A100 compute lists empty and GPU0 lease released.

Formal full learned main and all named ablations must bind this same runtime/physical prior/input/action/guard contract. Full new model heads, multi-H1/5/10 training, full-rollout QAT/ranking and allocator remain separate actual stages. Old8-step warmup is initialization, not main or ablation. CUDAgraph is inference-only; tensor is actual-AD training. No earlier best-sample shooting substituted for formal standard MPPI.


## Round5 visual_belief: full learned visual model and resumable formal entry (2026-10-30)

Independent source /opt/qawm-contact/round5/full-joint-neural-release-v1, manifest SHA f21bb3ce8cc81f0f920c0847e7b1a62fcb224eedbd0736f403082743e2cd98cc (D: round5 same directory). Architecture qawm-contact-full-neural-visual-graph-v2 has1,093,064 logical/resident parameters. Shared CNN heatmaps estimate physical COM and target marker; a learned6D head estimates cube orientation. Actual node/edge RGB ROI features and history condition both graph message rounds; all3 edges are updated. Nine independent event slots are LO/RO/OS x contact/slip/visible-separation. Image-free node/edge priors, scalar reward, proper image-space Gaussian uncertainty and current-model-physical-load-conditioned residual are implemented. Offline current-RGB/CAD fits provide only image-space COM/corner targets, never observation pose or quaternion regression targets. No simulator pose/contact targets enter this source.

Eight CPU contract results passed, including actual public RGB finite backward, nonzero CNN/COM/6D/visibility/uncertainty/fusion/posterior gradients, visual/history graph gradients, B2 reward/event/validity shapes, no RGB encoder in imagination and unknown-event masking. One actual development-only fresh seed0 true-B16 grounding optimizer update completed in3.207s on A100-host CPU, world updates0. CNN, graph, fusion, posterior, orientation, visibility, uncertainty and ROI parameters changed; imagination/contact/event/reward/residual/priors had0 changed tensors in this grounding step and are not presented as trained. Evidence/checkpoint in D: round5/full-joint-neural-cpu-evidence. The first neural geometry was invalid, retained as such, without fitted-pose fallback or invented velocity. Flags remainfalse. This is entry validation, not formal model fitting or task performance.

Formal entry binds the same complete runtime-v6 SHA71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38. From-scratch native seeds0/1/2; old world20/28 or Task1 weights are not formal initialization. Root protocol requires601-604 train,1000 current-frame visual-grounding updates/effectiveB16, then100 each ofH1/H5/H10 motion-containing updates/effectiveB4. Default is one true batchedB16/B4 call; explicit memory fallback preserves effective batch. Optimizer/sampler/RNG/phase counts and pending accumulated gradients resume; incomplete blocks are not called complete. Every accepted joint batch row needs neural geometry/consecutive velocity and a valid supervised motion prefix; per-offset failures remain recorded. Event manifest/source masks are required for joint fitting; unknown or unsupported event slots are not converted to negatives. Formal data/event readiness was still pending at release, formal updates0. Main QAT/ranking, calibrated uncertainty penalties, utility allocator and standard MPPI evaluation are subsequent stages, not claims of this CPU proof.

Earlier frozen long17 development core-only compression experiment completed PTQ0 plus ordinary/contact-weighted W8A8 QAT300+300 updates with matched initialization/data order/calibration, fixed development world20 teacher. Aggregate held-out five-head mean normalized MSE was PTQ0.0001867174491, ordinary0.0002842139402, contact0.0002785268845; residual MSE worsened about3x after both fits. This is a negative aggregate result, not full-model QAT/task improvement. Fixed same-physics follow-up retained all17 held-out raw frames/11 eligible contexts: all four packages shared only1/11 physically valid context (frame0 static bootstrap); all10 consecutive-velocity contexts were invalid. Tiny conditional deviations on that one context are not performance evidence. Full files are in round5/long-core-qat-job-v1 and long-qat-physics-comparison-v1; none of these old development weights initialize the formal model.

The final independent compiler check preserved the complete integrated-v2 H1B4 mask[T,T,T,F] and numerical agreement; warm scoped debug was12.978s reference vs10.426s compiled after339.918s compilation. It does not establish real-time MPC or valid action performance; one invalid candidate remains invalid. Subsequent numerical optimization was stopped in favor of formal model fitting. All old sources, failed runs and masks remain intact.


## Formal main and matched retraining contract v2 (2026-10-30, root)

User explicitly requires the complete paper architecture and rejects undocumented simplification. Immutable campaign contract is D:/qawm-contact-experiments-20261029/formal-main-campaign-v2 (A100 /opt/qawm-contact/round6/formal-main-campaign-v2). Formal seeds0/1/2 begin from the same complete random initialization, no legacy Task1/world20/world28 weights. Each M0/A1/A2/A3 independently receives1000 grounding updates/effectiveB16 and100 motion-bearing updates at eachH1/H5/H10/effectiveB4. The whole declaredH physical chain and QA must pass; visual occlusion can mask individual reference offsets. Invalid early prefixes are recorded, never counted as completedH5/H10. Current RGB raw neural pose uses declared CAD nonpenetration loss with2um normalization andweight1; this is an explicit shared objective, no threshold or fitted-pose input change.

Implemented one-factor constructors: A1 removes observed recurrent visual carry and imagined recurrent hidden carry while preserving the common permitted geometric/velocity tracker; not called single-frame. A2 replaces graph message passing with a pooled relation MLP using the same inputs/output dimensions. A3 removes both residual NN modules but retains learned contact belief and complete physical solver. All unchanged parameter tensors initialize bitwise equally under the same seed. Active and resident parameter counts remain separate. A4/A5/true single-view variants are pending genuine implementations; flags cannot substitute these mechanisms. This is a retraining protocol, not a retrospective label for the8-update development warmup.

Standard MPPI H10/K128/I2 uses learned predicted reward, Gaussian importance-corrected weighted updates and separate re-evaluation of the returned mean sequence; no best-sample substitution. Per-control feasibility is required over the full horizon. Utility allocation code hard-filters configurations by measured exclusive-GPU costs, rejects fake-quant INT8 timings and requires actual fixed-window environment returns from train/validation groups. Full-task QAT is being implemented separately with full-world-model teacher and task/event/ranking losses; earlier core-only pilot results remain development evidence.

Root source helper manifest is formal-main-campaign-v1/formal-components-source-manifest.json;17 focused CPU contracts passed in1.30s,0formal optimizer updates and0task rollouts. New601-604 native collection is in progress; startup engineering failures are preserved. No formal task success, full task QAT benefit, complete ablation results or deployment latency is claimed at this contract freeze.


## Round6 visual_belief: autonomous formal training queue started, no formal updates yet (2026-10-30)


Formal optimizer updates remain0 at launch. No development checkpoint or
Task1/world20/world28 weight initializes a formal model.

Frozen source: `/opt/qawm-contact/round6/full-joint-neural-release-v2`, manifest
`3164688d03049f05ceae5b585f18abc56b008dd7d493617f20b956e890b2b267`.
It adds whole-H physical/QA validity to update accounting, causal neural
readiness screening before real batchedB4, explicitly weighted raw-neural-pose
CAD nonpenetration, named root variant construction, and trusted scalar-only
training reward bindings. The old f21 release remains unchanged. Campaign-v3
and all six immutable contract hashes are pinned; mutable execution status is
excluded from resume lineage. Runtime-v6 and the root ablation helper are pinned.

One development-only trueB16 CPU optimizer with the new Lgeom and actual visible
event-sidecar loader completed in3.327s, world0. Eight CPU contract results include
rejection of a failed first physical control as incomplete H10. This does not
establish formal motion fitting, real-time performance or completed event-head
supervision. The development event sidecars have substantial unknown slots and
no resolved contact/slip positive labels; these are not invented from proximity.

Owned supervisor PID390807 was actually started and inspected alive. Output:
`/opt/qawm-contact/round6/formal-training-campaign-v3/`.
The launch receipt and supervisor-status.json record the exact argv/PID/config.
Config SHA `6403a4f02ed001e64e5700254914bc4f21a3d5ec02ce1b4f43a75730207dfcb9`.
Initial state is `waiting_for_formal_data_no_GPU`, actual updates0, and no A100
compute process is occupied by this waiting worker. Its CPU wait is bounded to6h.

Atomic dependency:
`/opt/qawm-contact/round6/formal-data601-v1/ready-bindings.json`, published only
after four complete clean33-observation training episodes601-604 and all public,
v4-image, transition-quality, nine-event and scalar-reward bindings exist. No old
501-504 substitution is permitted. A failed dependency or expired wait writes
needs_data and does not launch a model optimizer.

Once verified, the actual queue is M0 seeds0/1/2 first, then A1/A2/A3 each with
seeds0/1/2. Two A100 workers each obtain the existing GPU lease and idle check.
Each owned block has6900s internal/7200s hard bound and signals only its own
process group. Partial checkpoints resume the same phase with optimizer/sampler/
RNG/counters, including uncommitted accumulation. Actual1000 grounding updates
at B16 must finish before actual H1/H5/H10 each100 updates at B4. No truncated
physical prefix is counted as a complete longer-horizon update. No-progress
stops for data/readiness instead of reducing batch, horizon or update budgets.

Architecture comparisons later use common FP32/fixed standard MPPI H10K128I2;
full-method taskQAT and utility allocation are separate matched stages owned by
the parent/infra pipeline. No deployment latency measurement runs in this queue.


### 2026-10-30 contact/native formal601 pipeline (contact_physics agent)

- Formal TRAIN only: IDs202610601–604,33 actual RGB observations/32 effective5D random controls per episode, centered ungrasped reset(aperture53.2um), same native fullconditiona029/30nN/4kHz/48Tip slabs, original−.1um native+CAD QA. No actuator/model/QA/sensor simplification. Failed episode excluded in full; previous complete clean episodes retained. Private formal truth remains4090; public pose/events come only from allowed RGB/CAD/calibration.
- Preserved failures: v1 CRLF launcher failed before SDK; laterLFv1 actual SDK/matched2 controls then boundary applied to prior moving probe state,0collection actions. v2 explicitreset fixed boundary, but actual SDK stopped after matched2 at KeyError(collection),0collection actions. v3 fixed Python variable shadowing;8 CPU software contracts including explicit nonexperiment4x33 collector/export mock passed.
- External colleague RGBDcapture held sharedlease; never terminated it. Own finiteCPU waiter18238 stopped while SDKnotstarted, replaced by6h/30s singlelaunch dispatcher19969. Externalcapture exited normally; dispatcher started native supervisor20107/SDK20108, v3 now actually collecting (at recorded check601 globalcontrol23,9200physicscalls,0complete/0failed). Snapshot stays frozen; no restart to add bookkeeping.
- Separatev4 adds privateprecontrolp/v/omega reward bookkeeping only;8 software checks pass; v4 UNLAUNCHED. Currentv3 reward uses parent-approved reset-assigned initial-state potential, explicitly NOT dynamicreadback: frozen reset sourceSHA, float32 assigned position/u,zero v/omega, independent initialphysics_ticks0, no integration/settle before firstaction. Subsequent reward uses actual endpoint state and final actualCAD toolgap. Missing toolgap rejects; never None=>clear.
- Metadata-only erratum: v3 prose said3um XYZprojection; frozen actual operating_envelope only clamps Zfloor/aperturefloor, with original200um/s at10Hz. Actual actions never received an extra3um cap; source/data unchanged. Erratum is independent.
- Actual background CPU chainD PID45860: per-complete-ep public export/checksum -> fixedsupport-v4 independentRGB labels -> final4episode BooleanQA public aggregate -> immutable prefix fit rebinding ->9 LO/RO/OS x contact/slip/visible_separation RGB-only maskedtargets -> trustedscalar-only reward -> strict fullsource/schema/windowcoverage -> atomic A100 /round6/formal-data601-v1/ready-bindings.json. Visualagent trainingCPU390807 waits same binding. Noemptylabels/noeligibleH1/H5/H10 windows=>needs_data, not fake ready.
- Five CPU postprocess IO checks pass(3 A100final-binding +2 4090trustedreward, synthetic fixtures only). NoGPU research optimizer update from this branch. Fullactual4ep still pending; noSR/qualification claimed.
- Reserved prediction collectors prepared,NOTlaunched: validation701–704; predictiontest801–804 and805–808 separate4ep/33frame/3600s blocks. Fresh128closedloop seeds202611001–128 remain for frozen-policy actualevaluation; random data does not replace it.
- PositionFK-v2 fixed actual micro19820.116nm tip drift without relaxing20nm gate: reconstruct from public q/absolute anchored yaw/CAD instead of repeatedtip deltas. Infra same oldfailedH1 now200micro allvalid F/B,7 NN gradientgroups finite/nonzero (F81.525/B52.588s,0optimizer); integratedreleasev6SHA71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38. No extra numerical sweep.

Artifacts: D:/qawm-contact-experiments-20261029/round6/{formal-cohort601-v1,v2,v3,v4,formal-dispatch-v1,formal-postprocess-v1,position-fk-v2}; native /campaign.../round6 equivalents; A100 formaldata601-v1 publiconly.


## Round6 training_infra: full-task QAT release-v2 and live completed-M0 dependency watcher (2026-10-30)

Formal complete-task QAT source frozen at /opt/qawm-contact/round6/full-task-qat-release-v2, manifest d5bbd75fbc6eca0ce5f9af9becba1ea7818d2e4ab6ff09750b686687c7e7d07f (D round6 mirror).11 isolated CPU operator/contract tests passed1.25s. This is source/contract validation only: actual formal task-QAT optimizer updates remain0 and no formal QAT task SR exists. V1 is preserved but superseded before any real training.

The implementation requires the completed formal full M0 teacher, seed/source/runtime/data/RGB-label/nine-event/scalar-reward bindings. It rejects development/core/QAT teachers, incomplete1000+100/100/100 budgets, and architectural ablations. Observation staysFP32; every imagined graph/prior/GRU/load-conditioned residual/event/reward/uncertainty operator participates in FP16/W8A8 task rollouts with shared FP32 master weights. Non-neural runtime v6 is unchanged (states/scoresFP32, original internalFP64 tiny-QPs retained). Shared loss scaling protects FP16 backward; overflow jointly replays the identical pending batch without an optimizer or sample/RNG advance.

Ordinary/contact recipes share train-only full-rollout calibration, initial state/scales, sampled windows and candidate actions. Each committed task optimizer update includes both profiles. Contact adds full-trajectory geometry/graph/known-event teacher consistency and four actual teacher/student imagined candidate trajectories. Scores call the exact frozen root formal MPPI function (SHA0f00c0b028f300269385655a24db5ce0516df28f1ffe99ad03fe027a28afc683). Ranking alone disables batch-global abort; whole-H per-candidate common validity and fixed near-tie masks remain. Per-recipe target300 cycles H1/H5/H10; pending component gradients/scale/optimizer/sampler/RNG resume across bounded blocks. Native float-world counters are not relabeled as QAT steps.

Readiness separates actualtask updates, physical valid windows/controls, finger-near coverage, nine-event positive/negative/unknown support, non-tie pairs and actual added ranking gradients. Zero masked rank losses or unknown events do not count as mechanism validation; unsupported finished budgets return needs_data without relaxing masks. W8A8 remains a fake-quant training/accuracy reference until actual exported integer kernels and single-package exclusive timing checks are done.

CPU dependency watcher actually launched PID394872 with config /round6/formal-task-qat-await-seed0-v2.json and --launch-block; state /round6/formal-task-qat-supervisor-v2/status.json currently waiting_for_complete_formal_teacher_no_GPU, reason formal_M0_seed0_1_2_budgets_not_complete, GPU_acquired=false,optimizer_updates0. It waits at most21600s for full teachers, then respects the shared GPU lease and float-M0 priority and dispatches bounded6900s/7200s calibration/fit blocks (maximum64). No old teacher is substituted. Existing float supervisor390807 is unchanged. Full source/status index: D/A100 round6/FULL_TASK_QAT_INDEX.json.


## Round6 visual_belief: supervisor-only FIFO dispatch and bounded AOT development result (2026-10-30)

Owned coordinator394988 replaced the idle original390807 only after checking no children and0actual formal updates. New external source /opt/qawm-contact/round6/supervisor-fifo-v2/coordinator.py SHA7f1f47577a05a0af537a6bfe4507f7b78654c335bc666b74e9317b09db81747f. The neural training release remains3164688d...b2b267; train_full_joint.py/model/physics/campaign-v3/child argv are unchanged. Four software scheduling checks passed: original12-taskFIFO retained, queuedM0 beforeA1, runningM0 does not reserve an idle second GPU, and child argv AST identical. OldPID/state/launch receipt retained; new coordinator-launch-v2.json records the switch. Original6h wait origin1793329919.8233507 and6900/7200s block limits remain. The queue prioritizes launching M0 seeds0/1/2; once those are launched, idle GPUs may begin A1/A2/A3 without waiting for the last runningM0 to finish. At switch all formal grounding/H1/H5/H10 counters were0 and data-ready was absent.

Read-only CPU software preflight on the actual601 prefix passed33 observations/32 actions, action-memory alignment, five image-space fit fields (28accepted/33), a real developmentM0 checkpoint restore, and explicit rejection of a nonM0 checkpoint through the default full-model restore. It added0physics/0optimizer and initialized noGPU. Formal training still requires the complete601-604 cohort and bound event/reward sidecars; no partial prefix is silently substituted. Native data acquisition's SIGSEGV after601 is retained as an engineering failure and being recovered by the data owner under the same physical parameters.

One bounded independent AOT/Inductor training-math candidate used the existing development504/window1 input and unchanged complete runtime-v6,200x500us and16+24iterations. The first wrapper attempt failed before kernel compilation because the PyTorch2.7 compile_fx adapter does not accept options; this failure/log was retained. Corrected one-graph compilation completed fullH1 forward/backward, with200/200microsteps feasible, finite NN gradients and unchanged weights/counters. Loss was identical; maximum position difference3.63798e-6um, velocity7.27596e-6um/s; global gradient relativeL2=6.44919e-5. Imagination gradient relativeL2=1.377e-3 at absolute difference1.428e-15 is retained, rather than claiming bitwise derivatives.

Reference F119.0268s/B52.5425s. First compiled F260.6327s/B126.1700s includes compilation. A new process repeating the same unchanged script/case with the populated same cache measured F49.9597s/B16.1219s, completeF+B ratio2.5963, peak allocated1,114,684,928 to814,473,728bytes. This is a single developmentB1/H1 training-debug measurement, not policy latency or formalB4/H5/H10 qualification. No timestep/solver/precision/constraint was reduced. Disposable AD leaves on otherwise constant physical inputs only stabilize AOT input signatures; they are not model parameters or trained priors. All owned GPU periods totaled about671s (<900), all workers exited and leases released. No formal backend was switched. Raw sources/failures/outputs/gradients are archived in D: round6/training-speed-candidate-v1/v2 and TRAINING_SPEED_CANDIDATE_SUMMARY.json; compiled cache remains only on A100. Work then returned to the original formal tensor training queue.


## Round6 training_infra: 30-day QAT dependency lease and same-tick native packet candidate (2026-10-30)

The full-task QAT source remains release-v2 SHA d5bbd75fbc6eca0ce5f9af9becba1ea7818d2e4ab6ff09750b686687c7e7d07f. The original CPU watcher394872 was verified waiting with no GPU/optimizer activity, stopped by owned SIGTERM and replaced by395082. The new configuration preserves the original dependency start1793331820.55 and a finite30-day deadline1795923820.55; complete M0 full-budget/readiness checks, all training budgets and shared GPU locks are unchanged. Source watcher maximum64 training blocks remains a bounded resume guard, not a completion claim. Actual formal QAT updates remain0; latest status is waiting_for_complete_formal_teacher_no_GPU. Config, migration receipt and refreshed FULL_TASK_QAT_INDEX.json are under round6.

An independent native-audit-packed-candidate-v2 implements one same-tick byte-packed host transfer for pose plus complete raw finger/support native contact fields, preserving original tensor dtype and GPU SI arithmetic. Overflow is checked immediately after that tick's transfer, before CPU geometry and before the next physics call. Original400 ticks/control, CPU CAD/SAT geometry, thresholds, output snapshot fields and failed-prefix evidence are retained. No active collector, physical parameter, observation or learned model was modified. Eight isolated CPU contracts passed1.79s. On the original4090 host only, recorded601 first-control400 consecutive rows passed exact FP32 pose/reduced-native-aggregate transport replay; private values never left their server. The JSONL lacks raw native contact arrays, so that real replay does not validate them or GPU transport. No SDK/GPU run or speed measurement was performed;~18.5s/control is only the old aggregate wall time. Source manifest SHA5b30940d2090e3a437f501bec0d515f1a5130ee6e3465fa3f1d772ca492d80c5. Parent/contact own future isolated reserved-collector integration after current main data completes.


## Round6 training_infra: explicit campaign-v4 QAT dependency rebind and prefix index review (2026-10-30)

CPU QAT watcher395082 was verified waiting, GPU=false and0updates, then stopped by owned SIGTERM. Successor396441 is alive on the same frozen QAT release-v2 SHA d5bbd75fbc6eca0ce5f9af9becba1ea7818d2e4ab6ff09750b686687c7e7d07f, explicitly bound to formal-main-campaign-v4 and formal-training-campaign-v4/supervisor-status.json. The original30-day start/deadline, complete-M0 three-seed gate, H/B/300 budgets, profiles and runtime remain unchanged; actual formalQAT0/noGPU. Original395082 output and migration receipt remain. FULL_TASK_QAT_INDEX.json now points to the live v4 watcher; QAT_WATCHER_CAMPAIGN_V4_REBIND.json records exact config differences and old exit.

Read-only safe-prefix review found no off-by-one or action-memory defect:602 raw21observations/20actions with first invalid zero-based transition19 retains observations[:20], actions/rewards[:19] and raw image labels[:20]. The unsafe action19 and its endpoint observation20 are both excluded. Prefix clones prevent hidden unsafe backing storage; original raw failure remains audited. Existing public validation enforces actions==previous_action[1:] after aligned slicing.601 unchanged33-frame tensors/labels are reused only with matching original SHA. No new GPU/SDK/physics tests or model changes were made.

## 2026-10-30 Asia/Shanghai: formal data ready, actual grounding, explicit parallel ablation priority

Formal safe-prefix data for the same preregistered IDs601–604 became ready with
101 real frames/97 actions (lengths33/20/33/15); no padding or unsafe transition
was introduced. Ready binding SHA918d183a6f99b73918a6169b5318d7dd20c90a24c0dbffaa6c6b65ee88d2e933;
dataset SHAde0f2fc3805fee0038ff1ee40f322342103a2a407ba2a413fb8db022daff6e1e.
Campaign-v4 safe-prefix admission, original source3164688d...2b267, all modules,
H1/H5/H10, effective batches16/4, and1000+100+100+100 actual update targets remain unchanged.

Coordinator397709 actually launched M0seed0/1 on both A100s. Their logs contain
optimizer_committed=true, gradients and changed learned tensors. Both completed
1000 actual grounding updates. Their subsequent H1 attempts each screened all85
raw windows and accepted0: QA was true, but learned target-marker geometry did
not pass the unchanged3px stereo reprojection criterion. This is a neural
observation-readiness failure, not evidence of motion training or physics gains.
Existing logs/CPU-only image output inspection showed goal confidence~.917–.976,
yet sampled goal pixel error~20–66px and stereo reprojection~5–35px. No fitted
pose substitution or relaxed geometry threshold was used. All rejected windows,
checkpoints, optimizer/sampler/RNG state and0world counters are preserved.

At the root's explicit scheduling instruction, external supervisor-priority-v3
permits the exact same twelve unique variant/seed tasks in operational priority
[M0s0,A2s0,M0s1,M0s2,A1s0,A1s1,A1s2,A2s1,A2s2,A3s0,A3s1,A3s2]. Three CPU software
checks passed, including unchanged child training argv. No formal scientific
source/protocol was edited. Owned handoff stopped only coordinator397709 and its
then-current children at atomic checkpoints (M0s2:94 and A1s0:102 grounding),
preserving all earlier M0s0/s1 updates. New coordinator398102 uses source
9ff577e0d21f8c060f707ee2c87b6041f8fae9f707eafa59f8ed962902a017cd and config
383c5092c4eecdaac41518fcee3bd7c8c94aff8565fd28cfd56dc48ab5b8a05c,
output /opt/qawm-contact/round6/formal-training-campaign-v4-priority-v3.
Original six-hour readiness origin1793329919.8233507 and6900/7200s block bounds
are retained. Checkpoint migrations and actual task counts are archived.
M0s0/s1/s2 and A2s0 each subsequently reached1000 grounding with0world updates;
known no-progress tasks are not blindly repeated. The remaining matched tasks
continue their real allocated grounding; full motion readiness remains unresolved.

An independent later-collector IO helper was delivered at round6/atomic-public-commit-v1.
Each whole400tick/QA-passed public control writes one minimal-storage next RGB/
proprio frame, executed5D action and scalar feedback, then atomically publishes
a source/payload/parent-SHA receipt. Recovery accepts only contiguous committed
transactions, ignores payloads without receipts, refuses corrupted published
payloads, and never invents episode completion or appends a fresh reset.
Eight CPU IO tests passed in.153s; no SDK/GPU/physics/optimizer was run for it.
Manifest SHAdceabcf8c592d3fdd89629dd03fe5bcb3c104245b41de3b9a029d53e5677bcbd;
helper SHAa66cc485ac8f59b992b05eecfa5c059cbea3b726975b3830c0a5337066fe5a3e.
This helper is not installed in the completed601–604 collector, neural model,
or formal training supervisor; integration is reserved for a later explicit collector release.

## 2026-10-30 Asia/Shanghai: checkpoint pause and matched300-update recipe diagnosis

Root corrected the initial manual PNG estimate: actual current-RGB cyan marker
centres are fixed(289.409,225.109),wrist(165.246,250.003); raw labels
(289.988,225.578)/(165.822,250.398) agree within1px and triangulate with~.037px
reprojection error. Label/camera order was not changed. The prior93px receptive
field covers both marker boxes, so no extra network was introduced.

At root instruction, only owned coordinator398102 and its active workers were
stopped after atomic optimizer checkpoints. Both A100 leases were verified free
and compute apps empty. All model/Adam/sampler/RNG states are retained. Actual
grounding counters: M0seeds0/1/2=1000each;A1seeds0/1/2=1000each;
A2seeds0/1=1000each,A2seed2=647;A3seed0=419,A3seeds1/2=0.
Every H1/H5/H10 counter remains0. No stalled neural window was relabelled as a
motion update and no no-progress task was blindly repeated.

An independent TRAIN-only diagnostic then performed exactly300 additional
development updates, with no formal/ablation/world updates. All three branches
start from the identical saved M0seed0 1000-grounding checkpoint, identical Adam
state and the same100 batches of16 original frame indices. Full NN316,
runtime-v6, all image/corner/visibility/NLL targets and3px geometry gates remain
unchanged. BranchA adds100 original-recipe updates. BranchB adds100 updates with
vision LR1e-4 instead of1e-5. BranchC uses the same LR with Lgeom weight0 for50
updates then linearly returns to1 over50. Other LR1e-4,weight-decay1e-4 and
global clip10 are common. This changes only a development training recipe;
original formal sources/checkpoints were checked unchanged.

Actual same-batch gradient scales supported an optimization bottleneck. Fresh
native Lgeom=841.145,gradientL2=737.995 versus heatmap gradient.259;
shared-CNN geometry gradient250.992 versus heatmap.155. The combined clip
coefficient was.01355. At saved1000,Lgeom gradient423.339 versus heatmap3.427,
clip coefficient.02364; geometry has0 direct gradient to the goal heatmap output
while dominating shared-CNN/global gradient scale. These are observed gradient
statistics, not a claim that removing a physical component improves task success.

Full101-frame TRAIN goal mean errors fixed/wrist were53.11/36.27px before;
A53.53/33.01px,B49.34/16.58px,C43.36/11.13px after100 updates each.
Goal3px geometry coverage was1/101 before,A0/B1/C6 afterward. Both-entity
geometry remained0/101 and usable H1 input/reference windows remained0/85 for
every branch. All63 image-derived COM references and every rejected frame/window
are retained. This gives a learning-rate/geometry-curriculum direction but does
not solve learned observation readiness or justify deployment/promotion.

Owner398660/worker398661 completed in59.87s and exited; GPU0 lease and all
compute apps were verified released. No fourth branch or new physics check was
run. Complete code, protocol, sample sequence, per-loss gradient profiles,
per-frame/window reports, logs and three independent development checkpoints are
SHA-verified in D/A100 round6/grounding-recipe-debug-v1.
RESULTS_MANIFEST SHA38981c56129764f676ba4cb9c035ee1ea2b4061d422c6225b2d601ae39b47cfa.
New wrist camera proposals remain a separate sensing condition and were not
mixed into these old-view training measurements.

## 2026-10-30 Asia/Shanghai: one fresh1000-update curriculum clears learned observation readiness

Following the matched300-update developer diagnosis, root authorized exactly one
new fresh-native seed0 grounding recipe, retaining the complete NN316 and all
current-RGB heatmap/coordinate/visibility/corner/NLL/geometry objectives. It used
TRAIN-only old-view data, B16, fresh AdamW, vision LR3e-4,other LR1e-4,
weight-decay1e-4,clip10. Lgeom weight was0 for500 updates and then linearly rose
to1 by update1000. No network,3px stereo gate,camera,sensor input,physics or
formal-source change was introduced. No old weights/optimizer initialized it.

The single run completed all1000 actual perception optimizer updates in157.77s,
with0world updates and0formal/ablation updates. At500: goal weak-reference mean
fixed/wrist2.884/4.546px, COM1.973/2.190px; object/goal/both geometry passed
91/95/86 of101 frames and47/85 H1 input/reference windows were eligible.
At the preregistered final1000 with full geometry weight1: goal means
1.686/3.560px, COM weak-reference means1.769/1.886px; object88/101,goal101/101,
both88/101, and46/85 H1 windows were eligible. All101 frames,85 windows and63
RGB-fitted COM references remain in the reports. The3px count concerns stereo
reprojection consistency, not a claim that every weak-reference pixel error is
below3px. These are TRAIN-only readiness/weak-reference metrics, not true pose
accuracy, generalization, physical rollout accuracy or task success.

This directly demonstrates that the unchanged visual architecture can learn
the old-view marker and COM sufficiently to clear input gating with a corrected
grounding recipe. It does not qualify a deployed policy, train dynamics, promote
the development checkpoint, or automatically amend the formal training protocol.
No extra branch, decoder change or subsequent physical fixture was run.

Owner398856/worker398857 both exited; GPU0 lease and all compute apps were
verified released. Native manifest04d27c...bb78, NN316 source and original
formal seed0 checkpoint383eef...947ac were rechecked unchanged. The old formal
coordinator398102 remains paused. All original real counters and Adam/RNG states
remain archived separately.

Complete source, fixed1000-step sample schedule, protocol, raw training curves,
before/midpoint/final101-frame and85-window reports, optimizer checkpoints and
release evidence are SHA-verified in D/A100 round6/fresh-curriculum-debug-v1.
RESULTS_MANIFEST SHAfcf9baa2ae702dd3c334bcdc32f0bab04c65595a3e8c16ec03e76a49ba73eb49;
final development checkpoint SHAcc6170e75f5ece6fb131e9721682fca5a73c2e292d7d6cc3e0e0e101a259cafc.
Any new wrist-camera profile remains a separate sensing condition; it was not
mixed into this run or silently applied to old recordings.

## 2026-10-30 13:32 +08:00 — B2 sensor and full-model training recipe frozen

The owner visually reviewed the actual re-rendered TRAIN601 wrist and fixed RGB,
not only a proposed preview. B2 sees the complete cube, both finger contact tips,
and target region; the unchanged fixed camera sees the global assembly support.
The wrist optical transform is rigid in the observed hand frame. The exact
sensor contract SHA is 7142e70e8bf69529ef11b7c708c4fe40c1115b7474b3f55a34b15708816502db.

Independent campaign-v5 was created and all 18 JSON files uploaded byte-verified
to /opt/qawm-contact/formal-main-campaign-v5. Manifest SHA:
93ac144b18743d39daf995e50f32b34e490da754c766b6ca5d7ae4bffe050f8f.
Protocol SHA:247a8fbdcafe4c1125f77616db2bc44ee92cbaeebef8387e05d21c1beb82f9fe.
The exact training-recipe SHA is
ec20d8ab799e4695021cfd95ac0337db91c065811b1f25637767ef750f981652.

Full neural source-v3 manifest3f823ed7...a85d04 changes only explicit training
recipe/application. Model, data, losses and objective modules are byte-identical
to source-v2/316. Grounding1000 B16 uses visionLR3e-4, otherLR1e-4, geometry0
for500 updates then a500-update ramp to1. Joint training resets LR after loading
Adam state to vision1e-5/other1e-4, and retains H1/H5/H10 each100 real effectiveB4
updates, all active learned modules and complete physical chains. No architecture,
physical threshold, solver substeps, data split or final MPPI budget was reduced.
Every M0/A1/A2/A3 seed0/1/2 starts fresh; development weights are not promoted.
Original failed visual-pretraining checkpoints/optimizer/RNG and zero world
counts remain archived in the earlier campaign.

Native render-only supervisor54417/worker54418 completed all101 admitted frames
in153.4s including SDK startup and released the GPU/lease. There were no new
actions or integrated physics steps; original97 actions, scalar feedback and
non-camera public tensors remain bitwise identical. Renderer-only recorded
private object poses never become observations or supervised pose targets.
New dataset SHA9bc1df685c62f95506f2cb798983d1ed6de58c7638c657ef1c982f0a3bf0d4c4.
New RGB weak fits and visible event masks are being recomputed. New ready bindings
require all five manifests; the queue pins exact ready SHA plus camera SHA.

As of this freeze, v5 actual grounding/world/QAT updates are all0, with no formal
Task2 closed-loop SR. The next actions are fresh M0s0+A2s0 on two A100s, then all
remaining declared seeds; isolated B2 validation/prediction data collection and
the independent evaluation runner proceed separately. QAT waits for actually
completed full float teachers. Architecture comparisons use FP32 H10/K128/I2;
precision and utility allocation remain separate subsequent experiment factors.


### 2026-10-30 — preregister independent reset variation, before outcomes

The actual reset(seed) implementation does not randomize geometry. Frozen
formal-evaluation-reset-v2 stores literal PCG64 values for validation701–704,
prediction801–808 and final128 seeds202611001–202611128. All methods and fitting
seeds share objectXY uniform±15um, relativehandXY±10um, handZ20–80um and
aperture80–140um. These are nearby initially ungrasped starts, explicitly not
the previous default300um approach. Cube yaw is fixed identity and target is
fixed because current reset API does not support those variations. No outcomes
were inspected to generate/select entries; invalid/invisible attempts remain
in the assigned denominator. No coded task actions or rejection resampling.
Catalogue SHAbea88434b4eee1b6681e9b3bd114327a275c7def499fe1505e7b51ffa2e80d4d;
contract SHAd643f5f8c0877cd3b16ffa84069b73513ce976696bacff12af7fd9ba48f7fae9.
The final128 are not executed before trained checkpoint/configuration freezing.

New B2 label failure0/101 was traced to old CAD-mask projection rejecting a
frame if any robot vertex has nonpositive camera depth. The visible cube and
marker are present in real RGB. A separate fitter version applies standard
near-plane/viewport triangle clipping, preserving pose thresholds and all old
failed reports; no change to camera, model architecture or physical QA is used
to bypass admission. New full data readiness is still blocked until valid
recomputed labels/events pass the original full-H10 coverage requirement.


## Round7 training_infra: B2 full-task QAT rebind and live independent evaluation queue (2026-10-30)

The completed-teacher CPU QAT watcher was explicitly rebound from396441 to400901 using B2 ready SHA67e55662c0cbf3d55bf6ec0f19df426ae613acd1e3c5b42343c724bbe9739e9f, camera7142, complete neural source3f823 and campaign-v5. The original30-day start1793331820.55/deadline1795923820.55 and QAT source d5bb/profiles/full-task/300 budgets remain unchanged. Old output/rebind receipts remain. Actual formal QAT optimizer updates0; no GPU acquired. New4 neural files were byte-identical to316, so no task/quantization module reduction was needed. Root later announced upcoming campaign-v6/source-v4 visual-context repair; this will need explicit future rebind. The stopped v5 world0 models cannot pass either queue's complete-budget gate.

Actual persistent CPU evaluation dispatcher401468 is running under round7/independent-evaluation-dispatcher-v1. Source independent-evaluation-v1 manifest SHA6514d82af97e57277f782ffdf1bdfe07817082785bbbfd38455b44c1fe852320. It watches all12 full/ablation fitting packages and imports no Torch/SDK. It will mirror exact public source/runtime/weights to4090 only after a real completed fixed budget, then queue actual qualification88baab, one fixed public tensor/capture H1 gate, validation, separate801–808 prediction, and final128. B2 camera7142 and literal reset cataloguebea8 are fixed, with no seed-based duplicate initial-state fiction, no screening/resampling and no scripted rescue. Native bridge implements real ArmBallEnv/proxy/public adapter/original400tick QA; no SDK has yet been run by this source. Six local CPU semantic contracts passed0.14s; one actual read-only SSH authentication check passed, with no GPU/SDK. Global model qualification flags remain unchanged; unknown or failed qualification evidence cannot be promoted. Native jobs use the shared queue, one complete300-control episode/job, retaining failures/interrupted attempts across all128. Whole-policy synchronization scopes, first/steady/cold capture, parameter inventory, separate resource sampling and all denominators are explicit. Actual evaluation episodes0, formalSR unavailable.

## 2026-10-30 14:02 +08:00 — repair keypoint spatial context; gated v6 launched

Frozen B2 dataset and all five new sidecars were actually admitted. Ready SHA:
67e55662c0cbf3d55bf6ec0f19df426ae613acd1e3c5b42343c724bbe9739e9f.
101 frames/97 actions retain exact original action and public non-camera bytes.
CAD near/frustum clipping labels accept58/101 frames (29/5/17/7), with motion
reference windows31/28/16 atH1/H5/H10. H10 has14 visible terminal references;
partial future masks are not asserted to validate all10 predicted states.

V5 actually ran M0s0/A2s0 each1000 grounding updates, then each rejected all85
H1 windows before physics. Coordinator400709 was stopped by its owner. M0s1
657 and M0s2 501 grounding updates, Adam/sampler/RNG and all old weights remain
saved; total3158 grounding,0world. These are not completed full-model results.

One read-only101-frame diagnosis established the new close-view hollow marker
requires more spatial context. M0 object COM errors are2.04/2.20px (fixed/wrist),
fixed goal2.84px but visible wrist goal70.55px; A2 wrist goal71.38px. Of66 frames
with a visible wrist marker,52 have no cyan inside the target cell's93px image
receptive field. The35 truly invisible wrist markers remain masked. Raw label
geometry is not universally invalid;64/101 label pairs triangulate. Confidence
alone is not a cure:64/66 visible wrist goals already have visibility>=.5.

Source-v4 retains the original shared three-convolution backbone and ALL
history/graph/physics/load-aware-residual/prior/event/reward/uncertainty modules.
It adds one shared64ch5x5 depthwise context convolution(dilation2,padding4) and
1x1 pointwise residual projection, pointwise zero-initialized to identity.
Feature stride16 gives receptive field93→221px. Context supplies heatmaps and
global pooled features; original fine spatial features still supply node/edge
ROIs. Exactly5824 parameters added, total1098888. Data/loss/objective files are
byte-identical; no weaker gates, removed modules, shorterH, lowerB or physical
threshold/substep changes were used. Architecture identifier is
qawm-contact-full-neural-visual-graph-context-v3.

Actual source manifest3b597598c68e46ce8593b2be2cf6e3e17fb883ccd1f4a85e0c405eedb05d7f5b.
Campaign-v6 manifest66201c407195f90c6bbd29b4e8eee2866389fee11fe4c33016381a2eb7a00ed5;
protocol3058d66d8a6415db52c3e1af4a9582805bb8c8585436a4630bd1358fa57cc75b.
Same sensor7142..., ready67e556..., recipeec20..., runtime71e25... and splits.
Training remains fresh1000groundingB16 plus100eachH1/H5/H10 effectiveB4.

New coordinator402278 actually launched M0s0 GPU0 child402281, current405 real
grounding updates/world0. Canonical A100 path:
/opt/qawm-contact/round7/formal-training-campaign-v6-context/supervisor-status.json.
Second GPU remains held until a real committed fullB4 H1 update is corroborated
by live counters AND persistent checkpoint metadata. Then A2s0 and the remaining
preregistered tasks release without interrupting M0 or waiting forH1=100.

QAT and independent evaluation are persistent CPU queues awaiting actually
completed teachers and real qualification receipts. No QAT/evaluation result
exists. Explicit source/architecture/campaign-v6 rebind is required; old v5
checkpoints cannot qualify. Validation criteria are unchanged; v6-only parent
binding rules SHA48dfe3487dd92ed53b672877f8ef081327adb30c699f69ecbf80ef911ce69f85.

Independent B2 native reset701 produced28 actions,27safe, with the unsafe28th
retained and no resampling; safe public28frames/27actions are isolated fromtrain.
The12-ID validation/prediction queue is bounded and continues; final128 not run.
Original400tick QA costs about17s/control and is not disguised as policy latency.
Packed-audit execution preparation must preserve all fields, thresholds and
failure indices before a later matched backend can be used; it is not installed
silently into the current frozen collection.

C had reached0bytes during log append. Existing installer archives were copied
to D and SHA-verified before removing only their original installer files;
old session NTFS compression preserves its path and contents. About2.5GB is
available again. Experiment data, models, user documents and history contents
were retained. The complete D journals restore the partial C mirror.


## Round7 training_infra: actual context-v6 QAT/evaluation queue rebind (2026-10-30)

Root-frozen source3b597598c68e46ce8593b2be2cf6e3e17fb883ccd1f4a85e0c405eedb05d7f5b, architecture qawm-contact-full-neural-visual-graph-context-v3 and campaign66201 are now explicitly bound to actual gated main coordinator402278. CPU QAT400901 and evaluation401468 were verified idle/actual0, then stopped by owned SIGTERM with old outputs retained. Successor QAT402520 and evaluation402521 are actually alive, waiting for complete fixed-budget models; both acquire no GPU and start no SDK. QAT code d5bb remains unchanged: observationFP32, all imagined quantized GEMMs, full task/ranking and paired300 updates; original deadline1795923820.55 is preserved. Source4 adds observation context only; old architecture/checkpoints cannot satisfy the explicit source/ID guard.

Independent evaluation v2-context source manifest f78a7e0153414c9ba8b0a7cc8ac265a529a698275ba11a9de6cf9c52a79d921e is frozen and deployed. Parent-bound qualification48dfe retains every original88baab threshold, with strict newsource/architecture/campaign binding. The four new context parameter tensors additionally need actual per-tensor fresh-seed/variant parameter differences plus finite nonzero saved Adam second moments, alongside original active-module gradient/change logs and scalar-reward evidence. No teacher exists yet to measure these receipts. Six unchanged CPU semantic contracts passed0.16s, no GPU/SDK evaluation. B2camera7142/ready67e556, resetbea8, recipeec20 and runtime71e25 stay fixed. No privileged target or scripted action was introduced. Both index histories and full migration diffs/old process exits are retained under round7. Contact owns the next separate packed-audit adapter; the current bridge still uses the original400tick QA and has0 actual evaluation attempts.


### 2026-10-30 — First committed full-neural formal H1 motion update (context-v3)

Campaign-v6/source3b597 kept the complete learned dual-RGB COM/orientation observer, history, visual contact graph, prior, contact-conditioned physical residual, reward, nine masked events and uncertainty. The context branch preserves the three-convolution backbone/raw ROI and adds shared DW5 dilation2+zero-initialized PW residual context (heatmap RF221px). The current camera7142/data-ready67e5/recipeec20 and runtime71e25 are separately pinned.

M0 seed0 completed1000 true grounding updates, then its H1 attempt3 committed the first true full-effective-B4 optimizer update: ep202610603 starts[27,24,28,18], all4 whole-H physical/QA and visible-motion row flags true. Counters: perception1000, world1, total1001. The first commit inclusive block wall was336.54s including setup and earlier rejected attempts; this is not deployed latency. Vision, orientation, graph, fusion/posterior/imagination, contact/event/reward/uncertainty and ROI/prior heads had nonzero joint-loss gradients and changed weights. Residual head/load-adapter each changed2/4 tensors under zero initialization. These are joint-loss path evidence, not isolated motion-only causal attribution or task performance.

The owned gate released only after an atomic checkpoint and pending-effective-batch0. A2 seed0 then independently completed its matched1000 grounding and entered H1 on GPU1 while M0 continued its original100-update H1 block on GPU0. H5/H10 and all remaining seeds/variants retain their original budgets; first-motion is not complete training. Evidence: D:/qawm-contact-experiments-20261029/round7/formal-first-motion-context-v3/first-motion-evidence.json.

A separate optional B4/500us StableAOT adapter was prepared only (source-manifest82ed30bf..., helper7fb531d6...). It preserves tensor runtime/all200microsteps/16+24 iterations/FP32 interfaces/internal FP64 and does not change the formal source/backend. Only syntax checks were run; the historical B1 2.596x is not B4 qualification. Any later adoption requires one exact committed B4 whole-H output/flags/gradient comparison and an explicit common-backend decision. No extra GPU/optimizer/physics probe was launched for this preparation.

## 2026-10-30 — full context-model motion training actually committed

M0s0 source-v4/campaign-v6 completed its1000 fresh grounding updates, then
committed its first full-H1 effectiveB4 optimizer update on attempt3. The four
distinct windows are TRAIN603 starts27/24/28/18 (sample72/69/73/63). All four
neural object/goal geometries, velocities, whole-H physics/QA and motion-row
reference masks passed. There are8 COM reference views and41 visible corner
reference points. The first two physically rejected batches remain in the log
and count as0 optimizer updates. Inclusive first-commit phase wall336.54s
includes setup/rejections; it is not a policy latency measurement.

The commit has optimizer_committed=true, phase_updates_after=1,
total_optimizer_steps1001, world_optimizer_steps1, perception_optimizer_steps1000.
The row's phase_updates=0 is the pre-update counter. Vision14/14, graph36/36,
fusion4/4, posterior4/4, imagination4/4, contact2/2, events4/4, reward4/4,
uncertainty2/2, orientation4/4 and the graph ROI/prior modules all have actual
nonzero gradients AND parameter changes. Residual head/load adapter each change
2/4 tensors on this first zero-initialized update. Attribution is the joint-loss
path, not a claim of isolated motion-only gradients. The original fine ROI,
new shared spatial context and all method modules remain present.

Exact first committed checkpoint was copied immutably to D and A100:
round7/first-context-motion-v1/checkpoint-82ce1956de8fbff5b2b1a73e91c182ef59893d37cea132db195d8e3e2f0b32be.pt.
SHA82ce1956de8fbff5b2b1a73e91c182ef59893d37cea132db195d8e3e2f0b32be,
13,329,379bytes. Raw update/release receipts and a certificate are alongside it.
This checkpoint has pending_batch0/fullB4/H1 and is the exact gate-release
artifact, not a later overwritten checkpoint or initialized manifest.

Coordinator402278 released the second GPU after this persisted commit while
M0 PID402574 continued its original H1 target100. A2s0 separately completed
fresh1000 grounding, then H1 PID403438 also committed at least1 true joint
update. Latest owner snapshot14:18 has M0 H1=2 and A2 H1=1, both active; H5/H10
remain0. All original seeds and100-per-H budgets continue. These are training
progress, not completed model/ablation/prediction/closed-loop success results.

QAT402520 and evaluation dispatcher402521 remain CPU-only with actual0 QAT/eval,
bound to v6/context source, the unchanged sensor7142/data67e5, literal resetbea8,
and actual validation qualification rules48dfe. They require completed budgets
and real receipts. No final128test was run, no global qualification was flipped.

Actual local CPU offload processed independent validation701:28 public frames,
19 accepted RGB fits,88.27s local fitting. Public NPZ44MB took.86s A100 export
and4.09s transfer. Original algorithm/candidates/threshold bytes and per-frame
input hashes were retained; different NumPy/SciPy versions are explicitly
recorded, not claimed bitwise-equivalent. Finite hidden local relay12364 now
owns only remaining validation/prediction fits, never TRAIN or private fields.
Native owner56975 and publishers continue independent12-ID collection/ready.

B4 AOT adapter manifest82ed30bf5f9da98f729078a379e25c0d39997606a42c0dfc68869c322d4c78e0
is prepared only. It has not been run, qualified, adopted, or counted as a new
formal speedup. Packed native audit is also a prepared execution candidate,
not installed into the current fixed collection and not measured as faster.
The current formal runtime still uses200microsteps/16+24iterations and original
FP32 interfaces/internal FP64 arithmetic. No speed claim substitutes for actual
timing, no rejected/pending work substitutes for completed optimizer steps.


## 2026-11-03T02:25:05+08:00 — fixed10 main/ablation/QAT goal continuation (V58)

Full M0, A1 and A2 each completed the registered additional H1/H5/H10=100/100/100 updates. A3 reached H10=75/100; its H1/H5 are complete. These training counters are not success-rate results. All models retain the declared full architecture except their named ablation, and use the same frozen 10 training trajectories.

QAT entered the real GPU calibration queue after A1 completed. The first attempt failed before any accepted calibration window or optimizer update because the restored teacher lacked the runtime training-chain-abort flag. The failed zero-update attempt is preserved. The V56 entry repair initializes the same strict flag used by float joint training for teacher and students; CPU checks verify unchanged state tensors and context restoration. At this snapshot, accepted calibration windows are H1/H5/H10=4/4/3; actual QAT updates remain zero. Full ordinary/contact FP16/W8A8 fitting follows completed 4/4/4 calibration automatically. W8A8 currently denotes arithmetic emulation, not a real integer deployment engine.

The previous development episode failed at control169 with 12.613mm arm tracking error, despite only a 4.340um translation command and bounded reference angular velocity. CPU replay of the unchanged IK tracks the command; the defect belongs to native dynamic articulation execution, not visual calibration or an IK reference jump. The original failure and strict sensor gate remain. Saved-action native baseline/reference-boundary replays are queued under the shared lease without interrupting the current assigned trial. This candidate cannot qualify by hiding intra-step arm instability, and it never writes finger or object states.

An inference-only synchronization candidate is under CPU/GPU numerical comparison. It defers repeated residual finite-check host synchronization to the control boundary while retaining every check, neural module, integration step and physical equation. It is not deployed and no speedup or success improvement is claimed. The current full learned-model Task2 development rollout continues under V42. Independent matched32 tests, >80% main-model SR, completed QAT training and deployment timing remain outstanding. Evidence: round11_goal_progress_20261103_v58.json.


## 2026-11-03T02:49:56+08:00 — measured paired QAT updates and consumer continuation (V62)

Full train-only calibration completed with H1/H5/H10=4/4/4 accepted complete windows. The actual batch4/microbatch4 ordinary and contact recipes are running against the completed M0 checkpoint5333b263; latest committed counters are {'ordinary': 2, 'contact': 2}. The first saved paired-resume checkpoint was independently read on CPU: both models have qat_optimizer_steps=1, world_optimizer_steps=620, perception_optimizer_steps=5048 and totaloptimizer_steps=5669. Both FP16 and W8A8 profiles contributed to that same shared-master commit. Contact ranking saw46 training pairs and nonzero ranking gradients; ordinary has no ranking term by definition. These are optimizer-progress evidence, not completed QAT or SR results.

The measured PTQ initialization was exported and relayed into two immutable native FP16/W8A8 plans. All consumers follow the active V56 quantization source binding; completed300-commit QAT checkpoints are required before QAT export. A3 and the current Task2 development episode continue. The inference synchronization candidate has not been admitted: failed engineering harness attempts are preserved, and V62 now checks the actual dynamically installed solver source/closure/bytecode before comparing full predictions. Current target remains at least26/32 independent M0 successes, matched completed ablations, and completed QAT comparison/deployment evidence. Details: round11_goal_progress_20261103_v62.json.


### 2026-11-03 Matched float fitting complete; common CAD collision constraint V68/V69
All four variants M0/A1/A2/A3 have actual additional H1/H5/H10 updates100/100/100 on the same frozen10 trajectories. These are completed training runs, not independent success rates. Exact declared CAD/public robot FK shows the old planned command169 sends the needle tip1.0757um into the support; the previous command is only1.8138um clear. Original IK is accurate. Add an external common known-static feasibility mask with4.5um clearance (both2um collision offsets plus0.5um tracking guard), swept yaw/prismatic bounds, and no universal command-height floor. Ten primitive checks and actual complete1098888-parameter CPU integration pass with unchanged weights/rewards/physics. Native package-static-clearance-v68 SHA0262e45a9c005aa093f340cb7cc2b412a4cb89cc4dd62817714e7f556c79afd2 is queued prospectively. Preserve the current assigned old-package episode; then run the two fixed development seeds before any final32. One package is shared across float, ablation, PTQ and QAT; only unassigned PTQ plans were rebound, with their old plans archived. Publisher/followup/relay/monitor were updated and verified. No simulator object truth, scripted actions, changed success threshold, or new collection. Latest actual paired QAT commits: {"ordinary": 11, "contact": 11}; both FP16/W8A8 profiles contribute once per recipe commit. A100 complete-output CPU/GPU equivalence of finite-check deferral passed, but steady inference showed no stable speed gain; reject it and retain the original executor. A bounded full-physics operator profile runs on the free A100GPU0 while QAT continues on GPU1; shared CPU quota excludes publication timing. Formal main/ablation/QAT SR remains unavailable. Goal remains active for >80percent M0, matched complete ablations, and measured QAT results.


### 2026-11-03 Export recovery and evaluation ordering V72/V73
Recovered the local checkpoint relay after a Windows status-file replacement PermissionError had killed it. All four completed H10 checkpoint exports, including A1 SHA610d31dcfdf91a3a8823a2ee9e971ca1b1894e978e82ecf1c0fe4e388999215a and A3 SHAa2f63bae803d68b33970329fc22b0799434efc8be7158aa0fbd8599996ace567, are now transferred to native and bound to receipts. New status writers retry transient reader-handle conflicts. Common-package PTQ plans were explicitly gated while still unassigned: the generic owner prioritizes final jobs, so the gate prevents precision tests from bypassing new-package development and the four float cohorts. The versioned followup releases only its own gate after all four float cohorts and all six precision exports exist. No trial was interrupted or outcome erased. The complete physical B16H1 profile finished on A100GPU0 with unchanged weights:1804stream synchronizations and75867direct kernel launches, plus captured graphs. This is engineering hotspot evidence, not publication latency. No compiler/toolchain has been installed and no runtime library changed. Goal remains active; no independent formal SR yet. See the JSON progress record for current processes, counters and next actions.


### 2026-11-03 Full-model speed proof and task-precision handoff V89/V90
All four float models remain complete100/100/100 on frozen10TRAIN trajectories. The active old-package M0 development prefix has actual37.005um peak lift, transfer and release, with the last10 observed states supported, still and tool-clear. Its XY error is8.7748um, above the unchanged5um criterion; this is a prefix diagnostic, not a300step success or formal SR. Diagnostic truth was never supplied to a policy. The old3D goal distance can prefer a lateral offset while lifted because lift reward cancels near-goal lateral preference. Add an explicitXY log penalty at the existing5um scale while retaining the old3D goal, all four weights, reach/lift/release terms and success endpoint. Mathematical checks and actual1098888-parameter CPU restore/physics/MPPI integration passed. No data, NN weights, learned modules or physical equations were changed. An isolated mirrored Ubuntu20 compiler enables Torch/Triton fusion without installing system packages or changing running training libraries. All10 A100complete-model comparisons across5causal histories and B1H1/B16H5 are bitwise equal, including every predicted state/validity. B16H5 stable reference times15.3653/15.2498/15.3570s become9.9289/9.9158/9.9957s, mean1.5406x. These share2CPU quota with QAT and are engineering measurements, not publication deployment latency. Exact fixed-point early exits also preserve all10predictions but slow steady inference to29.94-30.04s; reject that execution candidate. The native4090 proof and atomic precision-family finalizer are queued as native-v94 behind the live trial. A completed native proof selects fusion only with reliable exactness/gain; otherwise the original complete executor remains. The finalizer CPU-validates one immutable common package, queues the two fixed development trials, then publishes the same32fresh seeds for each float model only after acceptance. Only unassigned old pilot/publisher and owned GPU-waiting proof processes were superseded. Active trial and all failures remain. Dynamic family pointers now keep export, quantized followup and actual-process monitoring synchronized across this handoff. Latest paired QAT counts: {"ordinary": 20, "contact": 20}. Registered QAT objectives continue unchanged; the new deployed terminal score will be evaluated separately for ranking preservation. Formal main/ablation/QAT success rates remain unavailable and the goal remains active.


### 2026-11-03 Complete gradient proof, clean QAT handoff and memory repair V116
All four float variants remain completed100/100/100on the frozen10TRAIN trajectories and copied to Native. The complete old V42 development episode finished300controls and failed only the5umXY criterion: final error8.7747769um; final10states were supported, still, tool-clear, with zero finger contacts/adhesion. This is a retained development failure, not formal SR. Native4090 all10complete prediction/score comparisons are bitwise equal with the qualified original tiny-QP fusion; steady12.8369/13.8788/13.3118s become9.4489/9.2810/9.1870s,1.4338xengineering gain. The precision-score family activated after complete CPU integration. Its first fixed development seed failed at55controls with CUDA OOM. The second assigned seed continues (192controls at this snapshot); it is not interrupted or declared successful. A memory repair evaluates the identical original tensor reference eagerly for first-signature checks, eliminating duplicate reference CUDA graph pools. Common package-memory-safe-executor-v114 SHA8d49bff948b4df032c73479802b43265be6cafa6b3e3aeef212714656d875561 passed actual1098888-parameter CPU physics/scoring integration. It is queued for the same two development seeds after the currently assigned episode. Old pilot failures and outcomes remain. All float/ablations/PTQ/QAT use the same package, score, inputs, budgets and endpoint; only unassigned quant plans were rebound.
The actual recurrent micro-VJP screen included distinct input values and an independent eager oracle. It passed with bitwise physical outputs and gradients. Complete paired-QAT task/ranking tests then passed18cases across H1/H5/H10, both recipes/profiles, with identical full losses/validity and bitwise physical VJPs/non-convolution neural gradients. CNN reduction gradients have small roundoff within the original canonical comparison and unscaled1e-6bound. No optimizer updates were created by qualification. Both real QAT recipes have40commits, and each FP16/W8A8 profile contributed40times. Contact has1540trained rank pairs and40nonzero-rank-gradient commits. New owned supervisor610240 adopted the current GPU worker607793 without stopping it. It waits for its natural bounded resume boundary before automatically using qualified-QAT-owner-v112's equivalent fused executor; all scientific source/objectives/master tensors/optimizer/sampler/pending gradients are retained. First fused-training commit remains pending. QAT target is300real paired commits per recipe. W8A8 remains fake-quantized floating arithmetic, not an integer-engine speed claim.
Native cgroup quota is20CPU cores; the literal2in frozen v94 proof metadata was copied from A100 and is inaccurate. NATIVE_HARDWARE_AUDIT_V115.json records actual cgroup files without rewriting proof/timing. A100 quota remains2cores. Original32independent seeds remain unconsumed. Main SR>80percent, matched independent ablations, completed QAT comparisons and standalone deployment timings remain outstanding. Goal stays active. Details and immediate actions: round11_goal_progress_20261103_v116.json and CONTINUATION_NEXT_ACTIONS_V116.json.


### 2026-11-03 Live server verification V117
The memory-safe V114 common package remains queued, not yet executing on GPU. The existing V90 second assigned development episode is at297/300controls; its current XY error5.0511335um exceeds the unchanged5um endpoint. It has released the object and withdrawn with zero current finger contact/adhesion, but no full-task success is claimed before the final300control/last10 evaluation. No independent M0/A1/A2/A3 tests have been assigned or completed. The fixed32test catalogue remains gated by development validation. Both QAT recipes have44real paired optimizer commits; bothFP16/W8A8 contributed44times, and contact ranking has1674trained pairs and44nonzero-gradient commits. Original GPU worker607793 remains live under the adopted owner610240, and the qualified fused QAT block is still pending its natural bounded completion. Native owner11147, publisher8533and quant followup58332are live. The application goal tool currently reports blocked, while these real server jobs continue; do not misstate that application status as active. Detail: round11_goal_progress_20261103_v117.json.


### 2026-11-03 Actual memory-safe native worker starts V120
The assigned V90 development seed2102 finished all300controls and was correctly recorded as a task failure. Final lateral error is approximately5.0511um against unchanged5umcriterion; release/withdrawal alone does not count as full success. Native generic owner automatically assigned V114 seed2101 and started real worker11769 with the frozen complete M0 checkpoint. Its verified phase is initializing_native_scene, SDK startup requested,0controls; first learned planning and actual memory effect are still pending. This is now a real started task, not merely a queue plan. No independent float/ablation tests have started. Ordinary/contact QAT remain at44paired commits each, bothFP16/W8A8 contributed44times, and the actual GPU fit is running. Application Goal still reports blocked; the server controllers continue independently. Evidence: round11_goal_progress_20261103_v120.json.


### 2026-11-03 Actual memory-safe controls and qualified QAT commits V121
Memory-safe V114 worker11769 is executing the full learned model,64controls at the latest private diagnostic. First reference/accelerated MPPI agreement was accepted with identical actions and feasible flags. The rollout has passed the previous55control CUDA OOM location without a new OOM at this snapshot; current native GPU memory is16560MiB, not a measured peak or final memory qualification. It has actually lifted47.2814um above the first observed height, transferred, released and withdrawn. Last10states are supported/still/tool-clear with zero finger contacts/adhesion, but current XY error7.411236um exceeds unchanged5um. This remains an incomplete development episode, not full300success or formal SR. No independent M0/A1/A2/A3 trials have been assigned. Both QAT recipes now have50real paired optimizer commits, with50contributions per FP16/W8A8 profile. Contact ranking support is1913pairs with50nonzero-rank-gradient commits. Qualified worker614625 is actually running launch_qualified_qat_v108.py after the original bounded block finished naturally; the numeric acceleration has entered real resumed QAT, scientific source/protocol unchanged. No failure or data/optimizer state was discarded. Goal requirements remain incomplete. Evidence: round11_goal_progress_20261103_v121.json.


### 2026-11-03 Verified placement and QAT progress V123
Full-model V114 worker11769 remains live, with94actual native controls at the private diagnostic. No recurrence of the old55stepOOM is observed; current native GPU memory16560MiB is a point measurement, not peak/final qualification. Released object XY remains7.4112355um at control94, above unchanged5um; it is supported and tool-clear, with zero finger contacts/adhesion. No full300success or independent formal result exists; all four formal cohorts have zero assignments. Both real QAT recipes reached53paired commits, each FP16/W8A8 profile53contributions; contact has2045trained ranking pairs and53nonzero-ranking-gradient commits. Qualified worker614625 remains live with no error. Public planner snapshot94 predicts terminalXY6.0342um but smooth completion membership0.9581and release reward0.2308. This is an actionable development scoring observation, not a causal conclusion or policy truth input: its broad target-membership plateau may reward abandoning a slightly misaligned released part. Any scoring change must be prospective, common to all models/profiles, retain original endpoint and test seeds, and preserve the current assigned episode and prior failures. No scoring change was made during this status check. Details: round11_goal_progress_20261103_v123.json.


### 2026-11-03 User-authorized10um Task2 endpoint V124
Explicit user instruction: 把门槛降为10微米吧. Primary Task2 horizontal placement tolerance changes5um to10um; the same executions also receive secondary5um scores. Only the positional endpoint and reporting/version metadata change. All300controls, final10stability, >=20umlift, support gap[-.1,.5]um, >=20umtoolclearance, zero finger contacts/adhesion, speed/angular/drift criteria remain. Data, complete M0/ablation architectures, checkpoint weights, objectives, planner targets/search, simulation and actions remain unchanged; no retraining/restart is required. This amendment is explicitly selected after development inspection and frozen before any of the original32independent reset seeds are consumed. Old5umprotocols and original failed outcomes are not overwritten. Nine CPU checks of the actual endpoint implementation pass:8umchangesfromfail5topass10,11umfailsboth, exact10umpasses, and incomplete/no-lift/adhesion/motion/withdrawal/drift failures remain failures.
The same original frozen diagnostic rows were rescored offline with the actual NativeBridge endpoint context from declared_source+target_offset and initial object center; the original5umoutcome is independently reproduced before committing a sidecar. Old V42seed2101 full300error8.77480um and V90seed2102 full300error5.05114um both pass10um while failing5um. V90seed2101 terminated55control attempt still fails both. These remain separate retrospective development records, not independent model SR or an80percentclaim. New family xy10um-v124 retains exact package8d49bff9, runs CPU publisher16678, preserves the current V114assigned episode and its two prespecified development seeds, and will publish matched M0/A1/A2/A3 original32tests under10um only after complete development validation. Unassigned PTQplans were explicitly rebound to10um; future ordinary/contact QATplans inherit the same BASE_PLAN and metric contract. Dual-threshold per-episode sidecars and campaign summary preserve all failed attempts.
Paper Task2 main paragraph and supplement now specify primary10um plus secondary5um, with actual600Hzphysics/10Hzcontrol/60substeps. Main and supplementary PDFs were rebuilt in place with XeLaTeX and existing Times New Roman fonts. Main10pages and supplementary5pages compile without errors, undefined citations/references or overfull hboxes; edited pages8and3were visually inspected. Old auxiliary files were preserved before rebuilding stale cross-references. Formal independent SR remains pending. Evidence: round11_goal_progress_20261103_v124.json, xy10um-v124/EVALUATION_ENDPOINT_CONTRACT.json and DUAL_THRESHOLD_RESULTS.json.


### 2026-11-03 Public completion, fixed1s observation and actual-model RGB videos V129
The user explicitly replaces required300actions with a300-control timeout that includes the post-task observation. The shared public-only monitor fits current dualRGB cube geometry and the visible target marker, uses declared CAD/public robot telemetry for conservative tool clearance, and requires two consecutive public confirmations plus observed lift. It then performs exactly10zero normalized command increments with the existing servo and600Hz physics; private scoring cannot extend/restart the window or change actions. Isolated endpoint scoring retains10umprimary/5umsecondary and all original lift/support/toolclearance/contact/adhesion/velocity/angular/drift thresholds. All float/ablation/precision comparisons use the same rule. Ten CPU state-machine/private-boundary/timeout tests and actual full1098888parameter CPU integration passed; the old recorded public history first triggers at37controls, which is a replay check rather than a new native success.
The old fixed300development episode was explicitly superseded with its partial trace retained. First launch attempts under v126exited at0controls because the launcher omitted the established Isaac shell/EULA environment; both original technical-failure records remain. V128restores the working runtime/graphics environment and has actually started the complete model, worker20263/owner20222. The most recent saved point has 20executed controls and 20actual model-tensor receipts. No new full endpoint success or independent formal SR is claimed at this point. Publisher20217waits for both fixed development seeds and at least one actual success before publishing the original32fresh resets for each full/ablation checkpoint. The new owner separates nonzero-exit infrastructure failures from task-SR outcomes.
The requested videos now have read-only development instrumentation: actual GRU128,4x64nodes,3x32edges, contact probabilities, and actual16x5candidate world-state predictions are detached to CPU without extra model calls or RNG changes. Actual CPU fixture checks and a real recorded control2tensor/projection check passed. Two encoded real-prefix preview videos (21and105frames) were decoded and visually inspected. They are explicitly incomplete development previews. The approved standalone CPU renderer-v129respects frozen sensor order fixed_detail,wrist; projects tool/cube candidate futures and predicted cube wireframes through the original per-frame optical+Z calibration; and distinguishes highest-score samples from returned MPPI sequences. After a real endpoint pass it generates the final two MP4files in visualization-v129; local relay46316downloads them only after verified actual-success metadata. GRU activations are not called attention and predicted states are not represented as generated future RGB. The older automatic visualization-v128output has unreviewed reversed camera labels and is excluded from delivery. Formal inference recording remains disabled; integrated simulator-side metrics still do not replace standalone no-Isaac timing.
QAT continues untouched with ordinary/contact each at62real paired optimizer commits in this snapshot, with62contributions per FP16/W8A8profile; contact has2435ranked pairs and62nonzero-ranking-gradient commits. A separate live process check shows pending cursor advancing to11/W8A8ranking and fresh fit/status.json, so the long H10component is running rather than frozen at62. App Goal remains blocked in the tool while the server controllers continue; no requirement is marked achieved.
Task2termination text was updated in the existing main/supplement files. Both PDFs were compiled twice in place using XeLaTeX, Times New Roman retained, with no LaTeXerrors/unresolvedreferences/overfullhboxes; edited mainpage8andsupplementpage3were visually checked. Main10pages,supplement6pages. Evidence: round11_goal_progress_20261103_v129.json.


### 2026-11-03 Actual recording continuation V130
The actual native full-model worker20263 has 23completed controls and 23real model receipts in the latest saved point. It is still planning; no endpoint success or independent SR is claimed. Corrected renderer-v129has been visually checked after MP4decoding: camera labels and optical projection are consistent, GRU has a signed blue/orange scale, tool and cube futures are visible, and captions/panels avoid overlap. CPU coordinator21226and local delivery46316wait for actual endpoint success before final-video delivery. QATowner610240naturally started bounded block2worker632371; the journal last verified {"ordinary": 64, "contact": 64}commits. The new worker initialization temporarily has empty counters; it does not erase the already committed checkpoint. See round11_video_continuation_20261103_v130.json.


### 2026-11-03 Actual Task2 stall and QAT progress V132
The new protocol development worker20263 has 68executed controls. Public RGB target error remains about69.29um; no public completion trigger or stable observation/final success exists, so full-success videos remain pending. Ordinary/contact QAT each have68real paired commits, with both FP16/W8A8 contributing68times. Main/ablation training is complete but independent32cohorts have not been published. The latest selected planning logs also predict about71um target error with completed-region membership0; this is not a success-detection false positive. Recent selected terminal states have zero predicted lift, supporting further investigation of grasp/transport and short-horizon scoring. The first old/new development actions differ by about1e-4even before contact; attribution to recording overhead has not been established and no source/weights/action rule is changed on this assigned run. Detailed planner records and preserved old/new action comparison: TASK2_PLANNING_STALL_V132.json. Latest actual status: round11_actual_progress_20261103_v132.json.


## 2026-11-03: transport and speed repair v139

The v128 development trial was preserved and interrupted at87controls for the user-requested repair. Atcontrol28, the model forecast+4.08um object rise while the next RGB posterior estimated-23.41um: grip loss during transport, not a completed placement. No formal SR was produced.

A new immutable v139 deployment retains the complete1,098,888-parameter trained M0 and all original qualified contact equations/constraints. It adds a soft cost for opening during predicted unsupported transport away from the visually estimated goal (weight10,height5um,XY25um), without action scripts or truth inputs. The prospective common MPC budget is H3/K16/I1. The same cost/budget applies to ablations/PTQ/QAT. QAT training keeps its frozen base ranking objective; report base and deployed-score ranking separately.

Seven cost checks and actual full-model CPU integration passed. Three saved public-belief H3 replays retained feasible candidates, with candidate-bank+returned-sequence times31.707,27.360,10.568s; these include development effects and are not paper standalone latency. Neural weights were verified unchanged. Compaction, CPU execution, exact-QP shortcuts and complete iteration fusion were not deployed after accuracy/performance checks.

Native owner35834 and worker35892 launched the new two-seed development job M0-transport-retention-v139-development-H10. Scene initialization was observed; new full closed-loop success is still pending. A100 QAT continues independently: ordinary/contact each80 committed updates, FP16/W8A8 each80 contributions. W8A8 remains emulated floating execution. Independent32 test seeds remain unconsumed. Success-triggered approved dualRGB/GRU/contact-graph and candidate-imagination video recording/relay was rebound to v139.


## 2026-11-03: transport budget v140, actual native launch

The fixedH3 v139 development trial ended at36controls for an explicit budget repair; its recordings and interrupted outcome remain intact. Early steady planning averaged11.926s across5calls versus24.642s in the earlierH5development execution. This comparison involves different trajectories and is not a standalone paper speedup. The far-field approach slowed, so H3 is no longer used for all states.

The new immutable package44d7931d1e9a3c6d315f304c71ad7eba351d09b7ad8c071b90aa3c91fefabb7d retains the full1,098,888-parameter M0 checkpoint5333b263fdf6579189c6bd1805bb6bd634fa268d341a222ccfad174c2aa22082 and original physical solver. It preservesH5forreach/release and usesH3onlywhen the public belief estimates objectlift>=5um,bothfingergaps<=2um,and targetXYdistance>25um. K16/I1 and the soft transport-retention cost are common to all future float,ablation and precision profiles. This is a deterministic development allocation rule, not a trainedPPOselector. All actions still come from the full-model MPC.

Nine allocation tests and full-model CPU integration passed. Actual native reference/deployed MPPI agreed exactly on the firstH5action and all candidate feasibility flags. Owner37859/worker37917 started actual execution. Full placement,withdrawal and fixed1sstability success are still pending; no formalSR is claimed. The primaryXY10um endpoint and maximum300totalcontrols are unchanged. Native success-video coordinator37862 and local relay54804 follow the new actual-success job. A100 ordinary/contactQAT each82committed updates atlastverification and continues unchanged.


## 2026-11-03: contact-gated retention v142

The new v140 cost had an approach side effect: tiny predicted positive object heights caused opening penalties even when the tool had not grasped the part. A same-bank CPU score intervention reproduced the actualMPPIaction to<=2.4e-7 and showed this penalty weakened descent and biased premature closure. The v140 development interruption and all rawdata remain preserved; no formal test seed was used.

The v142 cost now applies only within a5um envelope of BOTH fingers and above5um lift (smooth contact proximity and positive height excess), retaining weight10,heightscale5um,targetscale25um. It is zero for far approach/regrasp and small support-height error. Ten targeted cost checks,nine unchangedH5/H3allocationchecks,and actual full-model CPU integration passed. Full1,098,888-parameter M0/checkpoint5333b263... and original qualified physical equations/constraints are unchanged. H5reach/release,H3onlyheldtransport,K16/I1 remains a deterministic development allocation rule; it is not trainedPPO. All prospective matched deployments use the same rule and cost.

Native owner41003/worker41060 launched M0-transport-contactgate-v142-development-H10 with packageSHAa24dfdf36ef040b7123b70bb0afbf805c15ed4567336cf1e3c19514caf5ba6fd. The new first native agreement and full success were still pending at this snapshot; no formalSR is claimed. Success coordinator41005,CPUpublic-history auditor41637 and localdelivery32900 follow this job. The two development episodes lead to registered M0/A1/A2/A3independent32 tests only if prospective acceptance passes. A100ordinary/contactQAT each86commits with bothFP16/W8A8at86 atlastverification; training objectives stay frozen and ranking must be analyzed separately for base/deployed costs.

Earlier H3 early-call speed measurements and H3branchreplays are historical evidence for unchanged physical computation, not latency measurements of v142. ContactH5planning still reached40-65s; preserve that remaining limitation. The fixed300maximum/publiccompletion+1sstability/XY10um success endpoint is unchanged.


### v142 actual grip/transport milestone

The first native reference/deployed fullMPPI check passed with exactly equal actions and feasibility. Bycontrol32 the public visual history measured peaklift28.18um and targetXYerror88.94um (initial150um); the latest one-step prediction error was0.089um. Continued transport reached about67.22umXYerror bycontrol36, while retaining the lifted part. H3was actually selected; recent calls were11.75-11.81s,with some earlier contact calls considerably slower. This is an actual development trajectory, not formalSR or a completed pick/place success. Full placement,withdrawal,fixed1sstability remain pending.

An external nonblocking py-spy sample was denied byOSpermissions without stopping the model. A bounded full-model Torchoperatorprofile(pid43460) is queued under the same GPUlease after the current episode; it will not interrupt live control or claim instrumented times as paperlatency.


### 2026-11-03 16:56 Asia/Shanghai — v149 actual IO-resilient development status

Frozen full M0 (1,098,888 parameters), the same10 episodes, and the shared300-control/10um/fixed1s observation protocol remain in effect. Active source package is v147, SHA256 7acd4be02dfeb95a45077ddfc33a7cec5fa3f68b85455ff87888cc67ca76780c. The current development seed has executed 79 controls. Latest public XY error is 3.684um; no full completed Task2 success or formal SR has been established. Independent diagnostics show the part was released around60um above support at controls66–67 and settled outside the10um target tolerance; public-only recovery continues. The prior v142 seeds ended at45 and64 controls with actual OSError(EIO), retained as technical terminations in addition to the recorded physical grip loss in seed1. They are not newly completed formal failures or successes. 

Ordinary/contact QAT actual paired commits: {'ordinary': 104, 'contact': 104}, target300 each. FP16/W8A8 here are fake-quant training profiles, not native INT8 latency results. A100 training was not interrupted. The standalone H1/K16 operator profile completed (3.23s with profiler, not full-loop benchmark) and showed tens of thousands of small FP64 GEMV/copy launches. The v148 pressure contraction candidate is queued under the exclusive GPU lease, not admitted or deployed. CPU telemetry and actual-success video coordination were repaired for transient NFS reads; the local relay now follows the active family. Main/ablation training is complete; fresh32-seed cohorts await the predeclared development qualification. Detailed actual counter/source/diagnostic record: round11_actual_resilient_transport_v149.json.


### 2026-11-03 17:01 Asia/Shanghai — v149 actual IO-resilient development status

Frozen full M0 (1,098,888 parameters), the same10 episodes, and the shared300-control/10um/fixed1s observation protocol remain in effect. Active source package is v147, SHA256 7acd4be02dfeb95a45077ddfc33a7cec5fa3f68b85455ff87888cc67ca76780c. The current development seed has executed 94 controls. Latest public XY error is 3.874um; no full completed Task2 success or formal SR has been established. Independent diagnostics show the part was released around60um above support at controls66–67 and settled outside the10um target tolerance; public-only recovery continues. The prior v142 seeds ended at45 and64 controls with actual OSError(EIO), retained as technical terminations in addition to the recorded physical grip loss in seed1. They are not newly completed formal failures or successes. 

Ordinary/contact QAT actual paired commits: {'ordinary': 105, 'contact': 105}, target300 each. FP16/W8A8 here are fake-quant training profiles, not native INT8 latency results. A100 training was not interrupted. The standalone H1/K16 operator profile completed (3.23s with profiler, not full-loop benchmark) and showed tens of thousands of small FP64 GEMV/copy launches. The v148 pressure contraction candidate is queued under the exclusive GPU lease, not admitted or deployed. CPU telemetry and actual-success video coordination were repaired for transient NFS reads; the local relay now follows the active family. Main/ablation training is complete; fresh32-seed cohorts await the predeclared development qualification. Detailed actual counter/source/diagnostic record: round11_actual_resilient_transport_v149.json.


### 2026-11-03 17:08 Asia/Shanghai — v149 actual IO-resilient development status

Frozen full M0 (1,098,888 parameters), the same10 episodes, and the shared300-control/10um/fixed1s observation protocol remain in effect. Active source package is v147, SHA256 7acd4be02dfeb95a45077ddfc33a7cec5fa3f68b85455ff87888cc67ca76780c. The current development seed has executed 104 controls. Latest public XY error is 3.774um. This development trial completed successfully:94 learned task controls followed by exactly10 zero servo increments (1s),104 controls total. Final independent XY error is4.335um; lift, target reach, withdrawal and stable placement all pass, including the secondary5um endpoint. This is one development success, not a fresh-test success rate. The second prespecified development seed has started. Independent diagnostics show the part was released around60um above support at controls66–67 and initially settled outside the10um target tolerance. Subsequent public-only recovery is retained in the full trajectory. The prior v142 seeds ended at45 and64 controls with actual OSError(EIO), retained as technical terminations in addition to the recorded physical grip loss in seed1. They are not newly completed formal failures or successes. 

Ordinary/contact QAT actual paired commits: {'ordinary': 107, 'contact': 107}, target300 each. FP16/W8A8 here are fake-quant training profiles, not native INT8 latency results. A100 training was not interrupted. The standalone H1/K16 operator profile completed (3.23s with profiler, not full-loop benchmark) and showed tens of thousands of small FP64 GEMV/copy launches. The v148 pressure contraction candidate is queued under the exclusive GPU lease, not admitted or deployed. CPU telemetry and actual-success video coordination were repaired for transient NFS reads; the local relay now follows the active family. Main/ablation training is complete; fresh32-seed cohorts await the predeclared development qualification. Detailed actual counter/source/diagnostic record: round11_actual_resilient_transport_v149.json.


### 2026-11-03 17:10 Asia/Shanghai — First actual complete Task2 success; video delivered

Seed2026112101, full unchanged M0, packagev147, frozen10 data, completed94 learned controls plus10 fixed zero servo observation controls (104total), actual outcome success. Independent final XY4.3351475um; both10um primary and5um secondary pass; lifted/reached/withdrawn/stable all true. This is a development success, not a formal SR. Both requested original-RGB overlays were rendered, decoded and downloaded, with server/local SHA256 matching. The second development seed2026112102 was verified running at6controls. Ordinary/contact QAT each107/300actual commits. Steady planning mean28.541s,p9569.332s in this development run; not real time. v148 numerical optimization remains queued. Public-only v151 contour replay confirms trigger83/100frames but remains undeployed; current success actually used the unchanged original monitor and triggered94. Full paired artifacts and local video paths: round11_first_actual_Task2_success_v149.json.


### 2026-11-03 17:47 Asia/Shanghai — v149 actual IO-resilient development status

Frozen full M0 (1,098,888 parameters), the same10 episodes, and the shared300-control/10um/fixed1s observation protocol remain in effect. Active source package is v147, SHA256 7acd4be02dfeb95a45077ddfc33a7cec5fa3f68b85455ff87888cc67ca76780c. The current development seed has executed 104 controls. Latest public XY error is 3.774um. This development trial completed successfully:94 learned task controls followed by exactly10 zero servo increments (1s),104 controls total. Final independent XY error is4.335um; lift, target reach, withdrawal and stable placement all pass, including the secondary5um endpoint. This is one development success, not a fresh-test success rate. The second prespecified development seed has started. Independent diagnostics show the part was released around60um above support at controls66–67 and initially settled outside the10um target tolerance. Subsequent public-only recovery is retained in the full trajectory. The prior v142 seeds ended at45 and64 controls with actual OSError(EIO), retained as technical terminations in addition to the recorded physical grip loss in seed1. They are not newly completed formal failures or successes. 

Ordinary/contact QAT actual paired commits: {'ordinary': 113, 'contact': 113}, target300 each. FP16/W8A8 here are fake-quant training profiles, not native INT8 latency results. A100 training was not interrupted. The standalone H1/K16 operator profile completed (3.23s with profiler, not full-loop benchmark) and showed tens of thousands of small FP64 GEMV/copy launches. The v148 pressure contraction candidate is queued under the exclusive GPU lease, not admitted or deployed. CPU telemetry and actual-success video coordination were repaired for transient NFS reads; the local relay now follows the active family. Main/ablation training is complete; fresh32-seed cohorts await the predeclared development qualification. Detailed actual counter/source/diagnostic record: round11_actual_resilient_transport_v149.json.


### 2026-11-03 17:52 Asia/Shanghai — Formal Task2 finite-range evaluation and separate persistent challenge

User requests no persistent adhesion for the initial main-model evaluation. The existing frozen condition already uses synthetic finite-range attraction (0.5um range,4nN fingers,2nN support), not persistent attachment or zero adhesion. Keep the current full frozen M0/A1/A2/A3 checkpoints, paired32 independent test resets,10um primary endpoint,300-control limit and fixed1s observation. Main FP32 testing need not wait for QAT. All four completed H1/H5/H10 100/100/100 update receipts and checkpoint hashes were rechecked. The existing publisher automatically releases formal tests after the two prespecified development trials finish with at least one success; the first has succeeded, the second is running. No gate, checkpoint, active package or running control is changed by this registration.

Later baseline evaluation with persistent adhesion is a distinct challenge condition; include the same QAWM checkpoint under that same condition for comparative claims. A finite-range main-model SR versus a persistent-adhesion baseline SR is not a matched method comparison. Persistently adhesive law and parameters remain unimplemented/unfrozen in this registration. No new persistent-adhesion episode was launched. Complete registration and actual readiness snapshot: round11_formal_conditions_v152.json.


### 2026-11-03 18:04 Asia/Shanghai — Actual second-development grasp progress and QAT115

The verified first complete Task2 development success remains104 controls,94task+10fixed observation,finalXY4.335um. The second prespecified development seed2026112102 is still running (latest independent diagnostics69 controls), with maximum actual object-centre lift7.155um and no stable grasp/lift established. Recent public prediction audit reported one-step error12.258um at control67; this remains diagnostic and is never actor input. Recent second-trial planning calls span24–80s. Formal M0/A1/A2/A3 plans have not yet been published; all32-seed independent cohorts remain unstarted and formal SR is unavailable. Publisher/owner are live under the same finite-range adhesive condition; persistent adhesion is off. Ordinary and contact-aware QAT each115/300 actual paired commits, FP16/W8A8 each115; contact recipe has4494 trained ranking pairs and115 nonzero-ranking-gradient updates. Pressure-contraction v148 remains queued under the shared GPU lease, not deployed. No checkpoint, active package, actor, data, threshold or acceptance rule was changed by this read-only status audit. Complete counters and diagnosis: round11_actual_development_and_QAT_status_v153.json.


### 2026-11-03 18:44 Asia/Shanghai — Fixed weights: learned visual errors isolated, runtime compiler repaired

All1,098,888 master parameters and checkpoint5333b263...a22082 remain unchanged; CPU causal replay of78failed-development frames preserves NN digestac55def1...148c5. Raw neural visual centre error median9.126um,p9519.825um,max25.734um;36/78frames exceed10um. Orientation output reaches41.66deg (18/78above20deg). CPU replay matches saved GPU posterior positions within0.0064um maximum and uses no world-prior rows; these errors originate in learned visual outputs, not solely the temporal tracker or missing-observation prior. This identifies the affected learning path but does not yet distinguish weak-label quality from optimization/generalization.

Four controlled same-public-state/action H1 tests retain all weights. RGB-only pose correction changes hybrid next-state errors at controls55/65/70/74 from4.281/3.090/0.652/25.036um to0.536/0.385/0.935/25.766um. Removing the learned residual leaves the large control74error. Pose+RGB-velocity follow-up is preserved separately; these are CPU diagnostics, not deployed task results, and private references only score completed public-only forecasts. The16frame training-label audit had zero accepted independent full-outline fits and is inconclusive, so no training labels were altered.

The pressure-fusion candidate had failed with a TorchDynamo shared-code/global-namespace NameError. Independent recursive code objects repair the wrapper;12real pressure-QP CPU regression cases now match bitwise. Full-world GPU qualificationv155 is queued with a blocking exclusive lease behind the current formal trial; no physical equation, support, precision, iteration or NN tensor is removed, and no production speedup is claimed yet.

Development seed2026112102 terminated at77controls because optional model-visualization/model-077.pt torch serialization failed. Original status/attempt remain retained; a technical-classification sidecar excludes interpreting that termination as a completed policy-SR failure. Weak grasp before termination is real (peak7.155um). Formal runner disables this recorder. Publisher had released formal plans after recording two development attempts; only the first is a complete valid task success. The diagnostic correction does not change any formal action, checkpoint, reset, source or metric, and formal testing continues. Full evidence, allfour intervention outcomes, pending qualification and current counters: round11_fixed_weight_learning_attribution_v162.json.


### 2026-11-03 19:24 Asia/Shanghai — Parallel-SR request: memory measured and forecast isolation qualified on CPU

The user requests parallel evaluations. Live4090 samples show16,711/24,564MiB used,7,505MiB free and GPU compute utilization1/37/42/43percent; completed-development Torch peak reserved is only601,882,624bytes, so duplicating a complete Isaac+RTX instance is not admitted without memory qualification. Native host quota is20CPU cores; the A100 container quota remains2cores and Isaac is not installed there. The current frozen official worker is preserved; actual SR concurrency remains1.

A CPU two-history forecast batch test passes with distinct wrist calibrations, equal feasible masks and equal returned first actions. A separate same-episode two-candidate partition test also passes, retaining one joint MPPI normalization and unchanged sampler state/NN digestac55def1...148c5. These are small CPU numerical checks, not full parallel task execution or a production throughput measurement. GPU qualificationv167 (worker64198) is queued behind the current trial and prior pressure qualification, to compare the unchanged16candidate bank against8+8partitions atH1/H3/H5. No NN, budget, source or success endpoint is changed.

Preferred low-memory next prototype is one Isaac instance with two lightweight world-model rollout workers, followed by joint scoring of the original16candidates. RPC transport and actual concurrent execution/throughput are not yet implemented/admitted. Full simultaneous task episodes need a shared multi-scene Isaac driver with independent physics groups, cameras, GRU histories, sampler states and per-trial1s observation; the present scene hardcodes one/World namespace. Concurrency SR would retain per-trial results and run primary standalone single-robot latency separately. Record and qualification evidence: round11_parallel_evaluation_qualification_v168.json.


### 2026-11-03 20:33 Asia/Shanghai — Off-campus SSH restored via Tailscale campus jump (v170)

Both rae and xiang Tailscale SSH jumps authenticate and reach the original QAWM A100 and native endpoints. Direct training Tailscale is offline; original native port25118 is reachable through both jumps; proposed25821 is not. Native identity interactive89897 remains RTX4090 24GB with matching frozen checkpoint/source hashes. A bounded12h loopback-only tunnel restores local monitoring/checkpoint relays; credentials stay in memory and private keys remain local. Remote training/evaluation were not interrupted.

First formal M0 seed2026112501 is still running. At control173 the public monitor estimates XY113.369um and conservative tool clearance1.316um; both fail the unchanged10um/20um gates, so the fixed1s observation has not triggered. Independent diagnostic control174 confirms the object is on the support near the source, about113um from the RGB target; no private diagnostic is sent to the actor. This is an unfinished test, not a completed failure or formal SR. Ordinary/contact QAT each have139 actual paired optimizer updates. Detail: round11_offcampus_connectivity_and_completion_v170.json.


### 2026-11-03 21:41 Asia/Shanghai — Actual full-M0 training curves (v173)

Downloaded and SHA256-verified all three M0 H1/H5/H10 training.jsonl logs from the repaired fixed10 run. Each contains100 committed B4 optimizer updates; global counters5369–5668 form300 actual new-data updates. Preserve the early10/10/10 interleaving and later90/90/90 continuation in chronological plots. Total loss is explicitly reconstructed from logged15 scalar terms and effective protocol weights. Original minibatch losses and all spikes are preserved, with trailing10-record means separately identified; actual zero event terms use a linear axis.

Within-phase first20 versus last20 mean total losses: H1 11.912→6.203; H5 11.128→7.889; H10 43.969→43.091. H10 motion_COM means36.710→36.699 provide no clear decrease in this summary; changing minibatches and lack of fixed validation curves prevent attributing the pattern to update count alone. Explicit event positive slots are zero in these committed rows; visible_events additionally includes RGB visual-attachment bag supervision. Generated PNGs, two-page PDF and phase-selectable canvas; PDF rendered and visually checked and canvas SDK type check passed. No model weights, training recipe or running formal evaluation changed. Detail: round11_main_training_curves_v173.json.


### 2026-11-03 21:49 Asia/Shanghai — First registered independent M0 Task2 trial completed with timeout (v174)

Frozen M0 v147 seed2026112501 completed300 controls with worker exit0 and outcome task_timeout. No public completion trigger or fixed1s observation occurred. This is a preserved task failure, not a technical crash: completed1of32, zero successes and one failure; no final32-trial cohort SR yet. Last public control299 estimates XY13.304um and conservative tool clearance7.995um; independent offline final control300 gives XY13.153um and clearance8.705um. The unchanged required XY<=10um and clearance>=20um were not satisfied. No private diagnostic was used to choose actions. All weights, raw failure records and frozen scoring thresholds remain unchanged. The owner advances to the next registered job under the shared GPU lease; the queued runtime qualifications execute between trials. QAT ordinary/contact each have151 actual commits at the latest sampled A100 owner state. Detail: round11_first_formal_task2_timeout_v174.json.


## 2026-11-03 continuation600-v175

User requested M0, A1/A2/A3 and paired QAT training to600 effective optimizer updates. Each float variant resumes its100/100/100 checkpoint to200/200/200, with unchanged10 episodes, full active architecture, batch4, objectives and learning rates. GPU1 owner672204 waits for existing QAT worker671096 to save its bounded transaction; the former supervisor610240 is stopped to prevent duplicate scheduling and will exit after its child. Then exclusive1800s blocks rotate M0,A2,A1,A3,QAT. CPU resume preflight confirms all four checkpoints contain optimizer/RNG state and no pending batch. Registration counts are300 per float variant and155 per QAT recipe; no new float update is claimed yet. QAT keeps the frozen300-update M0 teacher, with an explicitly versioned source-digest/budget amendment to600; it is not QAT of the future600-update M0. Original checkpoints, formal failures and ongoing frozen300 evaluation remain unchanged. New600 results require separately frozen checkpoints and fresh evaluation seeds. Full record: round11_training_and_QAT_continuation600_v175.json.


## 2026-11-03 training-speed-audit-v176

Live QAT remains at164 paired updates at sampling. Recent within-worker commit intervals: H1 roughly74-114s; H5 roughly325-359s; H10 roughly627-748s. Each paired update executes12 task/ranking components across ordinary/contact and FP16/W8A8. Four registered stack snapshots locate ranking backward and contact geometry/position projection. GPU1 samples100/36/38/38 percent, approximately2.9GB VRAM; no sustained utilization benchmark is claimed. Container CPU quota is2 cores, but sampled throttled-time delta was only0.0404s over roughly13s, so quota alone is not established as dominant. Last200 logs contain38 commits and162 teacher-geometry/velocity rejections; frequency is not time fraction. Source, weights, objectives, and running jobs unchanged. Full evidence: round11_training_speed_audit_v176.json.


## 2026-11-03 continuation-handoff-repair-v177

QAT completed its bounded block at169 paired updates and saved all pending state. Continuation owner exited with KeyError(command) because old live owner heartbeat omitted argv. Repaired owned supervisor to use exact immutable HANDOFF_START worker argv and validate teacher SHA; no weights, data, loss, numerical backend or optimizer changes. Restarted owner675633, worker675662. M0 actually committed9 new H1 updates (H1=109,H5=100,H10=100,total309) at verification. Formal300-model evaluation: M0 first trial timeout300; A3 residual-off first trial succeeds with110task+10stable controls, finalXY7.539um,10um pass/5um fail; A1 active; A2 trial suffered infrastructure EIO at15controls with no valid endpoint and requires retry. First A3 success is not evidence of main-model success or a complete SR. Fixed local monitor to count correctly terminated early successes; preserved timeout failures. Restarted dead CPU-only endpoint publisher after EIO; original scientific source unchanged. Record: round11_continuation_handoff_repair_and_first_A3_success_v177.json.


## 2026-11-04: training convergence audit v180

Audited immutable v179 training logs and the bound loss/optimizer source. M0 H1 continuation has three motion-loss spikes above 10,000; maximum 5,250,123 at phase update196 with max pre-clip gradient3,388,437,248. Global clipping threshold10 scales every module together. Original/continuation M0 H1 protocols differ only in target update count; learning rates, dataset, objectives and source hashes are unchanged. Current image-coordinate loss at that spike is1.807; motion uses squared1-pixel-normalized reprojection. This localizes the observed instability to the prediction/projection training chain, but does not yet identify the physical substep or label responsible. QAT173 matched updates contain real changed tensors and distinct batches; frozen300 teacher lineage retained. No training code, running job, checkpoint or evaluation rule changed. Evidence and next replay plan: training_convergence_audit_v180.json.


## 2026-11-04: rigid-body position repair and bounded training pilot v181

Fixed-window CPU replay localized the325k motion-loss anomaly to a1.366mm post-contact lateral position correction. Adding rotational degrees of freedom and incremental manifold corrections reduces that same checkpoint/window loss to53.27, preserving all8 previously accepted H1 cases and the1 pre-existing neural-readiness rejection. Full B4 backward reports102 nonzero finite parameter gradients. Normal-window errors are not uniformly improved; this is numerical repair evidence, not heldout accuracy or task success. H10 extension still fails atcontrol2, so a complete support-corner fallback is under separate qualification. A bounded two-update full-model GPU pilot is queued behind the current A3 transaction, with exact optimizer/RNG resume and original-owner auto-resume/watchdog. Original training, QAT teacher lineage and frozen Task2 conditions are preserved. A2 EIO attempt has been archived and its identical seed/checkpoint queued for one technical retry. See round11_position_projection_training_repair_v181.json for immutable comparisons and remaining limitations.


### v181 same-turn follow-through

The all-eight-support-corner fallback now completes all40 physical steps of the B4 H10 replay; motion loss177.17, CPU forward129.67s. Its first actual fallback state passes finite VJPs and unchanged constraints. The six-iteration rotational main-model GPU pilot completed2 genuine B4 H1 optimizer updates in23.50s, with102 parameter tensors changed at each update; motion losses0.983 and1.355. These are additional pilot updates from the immutable300 parent, not new formal SR measurements. Original GPU owner resumed and QAT is running. A separate bounded H10 full-support training pilot is queued after the current QAT block and automatically restores the original owner. Existing M0/A1/A2/A3 continuation and frozen Task2 evaluations remain intact. Full evidence and current counters are appended to round11_position_projection_training_repair_v181.json.


## 2026-11-04: active paper-result goal and uniform repaired continuation v182

The user explicitly requested a new persistent goal for optimization, monitoring and competitive formal results. Goal is active. The v181 full-support H10 GPU pilot committed one actualB4 full-horizon update in63.57s; original paired QAT reached178 updates with its original frozen300 teacher. Registered a new matched continuation from each variant's immutable300 checkpoint with optimizer/RNG resume, uniform rotational/all-support position repair and target200/200/200. New owner681930 is waiting for the existing A2 worker681883 to checkpoint naturally; old owner is recoverable until the new branch commits a real update, then it is retired with all artifacts preserved. This avoids mixing variants with different durations of the repaired physical model. Prepared a separate native package that installs the exact training-bound solver in reference and accelerated engines and validates the200-stage recipe; it has not executed or changed the old evaluation cohort. Final QAT is to be bound to repaired600 M0, not silently reuse the old300 teacher. Goal includes matched independent Task2 SR>80percent, ablations, precision/PTQ/QAT/budget comparisons, uncertainty/resource measurements and evidence-backed paper updates. No final success claim. Detail: round11_uniform_repaired_training_and_active_paper_goal_v182.json.


### 2026-11-04 — v183/v184: first full M0 Task2 success and repaired600 QAT queue

The original frozen300 complete M0 checkpoint succeeded on independent seed 2026112502: 196 learned task controls, then the fixed 10-control (1 s) stability observation. Final XY error was 1.946 um, peak lift 61.743 um, and placement/withdrawal/stability predicates passed. Seed 2026112501 remains a timeout failure: the completed subset is 1/2, not a final success rate. This result predates the repaired v182 training branch. The untrimmed recorded dual-RGB video contains 207 observations and uses simulation time; internal GRU/contact tensors were not recorded for this episode.

An inference-only early-KKT QP candidate agreed on 48 captured/perturbed training cases and reduced isolated CPU QP time by 4.28x. One full B4 H10 replay produced exactly matching saved physical trajectories, validity and loss; measured time was 129.67 versus 119.42 s under shared CPU conditions. This is not a full-planner or GPU speed claim. The frozen live evaluation was not modified.

The matched repaired600 supervisor remains queued at the old transaction boundary. A dedicated QAT supervisor now waits for the immutable repaired M0 200/200/200 export, then prepares fresh training-only calibration and ordinary/contact QAT with both FP16/W8A8 on each B4 update. Target is 600 commits per recipe; current new-teacher QAT count is zero. The earlier 178/178 QAT branch remains separately attributable. The queue safely interleaves bounded GPU1 slots with the owned float scheduler and does not stop unrelated jobs.

A fresh 32-seed final catalogue (2026114601–2026114632) is frozen before outcomes, with identical reset distribution, finite-range adhesion, 300-control cap, 10 um XY tolerance and fixed1s stability observation for all variants. It has not executed. Detailed evidence and remaining work are in `round11_first_M0_success_and_formal_QAT_queue_v184.json`.


## 2026-11-04: repaired400 checkpoints, native handoff and inference qualification v189

M0 and A2 each completed the repaired H1 continuation: H1=200, H5=100, H10=100, total400 actual updates. A1 has begun the same continuation; the full-model architecture, ten trajectories, batch4 and shared600-update recipe are retained. Old continuation artifacts remain immutable. The final QAT supervisor is live and waits for repaired M0 actual600 before fresh calibration/ordinary/contact fitting; its new-teacher count is zero. The earlier178/178 QAT results retain their original300 teacher lineage.

The hash-verified repaired M0 H1 checkpoint is executing in the native v186 development package (seed2026112101, observed19 controls). The first identical-input reference/accelerated comparison returned exactly equal actions and candidate/mean feasibility:44.556s versus33.768s. This is one native first-plan comparison, not a standalone latency benchmark; later contact-sensitive calls remain slower (last sampled planning64.244s). The runner now records actual GRU, graph and imagined-state tensors. No repaired-checkpoint complete success or final SR is claimed. The entire old numerical-version cohort was retired for source replacement; all raw outcomes remain. A2's unfinished old trial at103 controls is an administrative interruption, not a new task failure.

A12-hour local relay streams immutable completed checkpoints and receipts, verifies SHA256 at both endpoints, and publishes native development plans automatically. A13.35MB checkpoint transfer completed in64.107s. Final evaluation is separately gated on frozen source/checkpoints and the untouched32 fresh seeds.

An additional active-set cache proposal passed131 CPU and GPU numerical cases and retained reference gradients. However GPU time0.681s exceeded the existing early-KKT0.508s, and full B4H10 CPU time was essentially unchanged (121.014s versus121.649s). H10 validity matched, but trajectories were not bitwise identical and loss differed by3.05e-5. This candidate is retained as an unsuccessful optimization and is NOT deployed. The current native episode continues with qualified v186. Detailed records: `round11_repaired400_native_handoff_and_speed_v189.json`.


## 2026-11-04: repaired400 M0 completes Task2 and actual model-overlay videos v192

The repaired400 full M0 checkpoint a36d890a...f589c1 completed development seed2026112101 successfully:67 learned controls plus10 fixed stability controls,77 total. The public RGB/robot-state completion trigger estimated XY7.945um and tool clearance26.887um; the fixed1s observation completed and offline scoring passed. Full source, checkpoint and raw outcomes remain bound. This is one completed development trial, not an independent final SR or evidence of SR>80percent. The original300-checkpoint successes/failures remain a separate cohort. The next repaired400 development seed2026112102 is running.

Both requested visualizations have been rendered from actual logged tensors and SHA-verified locally:dualRGB+GRU128+contact graph (234frames,30fps) and candidate/imagined trajectories over actual RGB (1080frames,30fps). Belief overlays retain the last learned state during the fixed stability observation, explicitly labeled; GRU coordinates are not attention. The trajectory video includes actual scores and distinguishes returned MPPI sequences from highest-scoring sampled candidates. Future RGB is not synthesized. A separate offline exporter measures posterior and actually-executed one-step forecasts against private diagnostics, with cube-symmetry-aware orientation and per-frame provenance. Private diagnostics remain outside training/policy/termination. Unexecuted future actions are not compared against later replanned execution.

All four variants have completed400 actual updates. At snapshot 2026-11-04T05:46:26.768070+08:00, M0 is at419 with H1=200,H5=119,H10=100; A1/A2/A3 remain400 and continue the matched schedule. The live H5 worker is not paused. Supervisor681930 is temporarily stopped by bounded qualification owner685515, which waits for the worker to checkpoint and has an independent resume watchdog. New repaired600-teacher QAT remains0, automatically waiting for M0all600; original-teacher ordinary/contact178 are preserved separately.

The CUDA Graph position-QP proposal passed72 CPU and72 GPU cases. GPU isolated aggregate time was0.049285s versus current early-KKT0.215168s (4.366x); cold capture0.056-0.087s is separate. Full active-set enumeration and physical constraints remain. Initial capture and duplicate-mixin harness failures are retained; r3 fixes the harness and queues the complete B4H10 comparison. This candidate is not deployed and makes no full-MPPI speed claim. Actual native successful episode walltime2398.94s for7.7 simulated seconds confirms planning speed remains unresolved.

The RGB-supervision audit finds171 positive any-finger attachment frames across the existing10 demonstrations. M0's100 repaired H1 updates contain157 positive bag instances in84 commits. These are RGB co-motion/attachment positives with a noisy-OR contact objective; they do not identify an occluded individual edge or provide calibrated contact truth. No additional labels or trajectories were added. Full record:round11_repaired_development_success_and_graph_qualification_v192.json.


## 2026-11-04: native full-MPPI graph qualification queued v193

Prepared a bounded local bridge23316 that waits for successful v190-r3 full B4H10 GPU numerical comparison, verifies the tested source hashes, and queues native comparison after the current episode releases the shared GPU lease. It never interrupts live scientific workers. Native comparison uses separate fresh processes and the repaired400 checkpoint, with three recorded visual histories at controls0/30/62. Reset sampler state and RNG are matched per input; proposal banks, candidate scores/feasibility, best sample, full returned sequence and all neural state tensors are compared. First-call original-reference calibration is labeled separately. No actions are executed and no Isaac instance is launched; the experiment is inference qualification, not a formal SR or full standalone latency benchmark. Native capture capacity is bounded at32 signatures to support active-prefix batch sizes up to16; the tensor math and constraints remain identical. Current v186 deployment stays unchanged. Artifact: round11_native_MPPI_graph_qualification_queue_v193.json.


## 2026-11-04: wrapped-objective offline replay repaired and CPU startup verified v194

The r3 full-H10 numerical comparison stopped before forecasting:inspect.getsource followed the base objective while the cloned globals came from a metadata wrapper, leaving DEFAULT_WEIGHTS undefined. No optimizer or closed-loop action was affected; float scheduling resumed automatically and A2 enteredH5. The repaired offline harness edits only the original base function's training-only requires-grad assertion inside its own process, retaining the metadata wrapper and all objective arithmetic. Global-name resolution and complete model construction now pass CPU startup in both reference/candidate modes, with zero optimizer updates. All prior failures are preserved.

R4 qualifier686602 is live, waiting for owned A2 H5 worker686406 to checkpoint naturally; only float supervisor681930 is intentionally paused and an independent watchdog restores it. Local bridge48932 waits for the R4 proof and then queues a separately versioned native full-MPPI comparison under the existing lease. M0 has433 actual updates(H1=200,H5=133,H10=100); A2 has408, A1/A3 each400 at the recorded snapshot. The repaired400 native second development seed is atcontrol40. Its first development success remains67+10 controls. New600-teacher QAT remains0 and waits automatically; older178/178 results remain separate. No completed formal SR or whole-planner speed gain is claimed. The manuscript status file now distinguishes current development evidence from pending formal results. Record:round11_wrapped_objective_replay_repair_v194.json.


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


### 2026-11-04 — v199: user stops training and freezes current520 M0

The user explicitly stopped further training to evaluate the current full main model. The active H10 optimizer transaction finished and committed20 additional updates. M0 was frozen atH1=200,H5=200,H10=120 (520 actual phase commits), SHA `e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8`. The float supervisor and waiting new-teacher QAT owner terminated; a live process scan confirmed no registered float/QAT training remained. The600-only native publisher and checkpoint relay also stopped. Preserve every checkpoint and optimizer state for an explicitly resumed future training run.

The new study evaluates this actual520 checkpoint on the already registered32 fresh full-task resets. It does not claim the previous600-update curriculum finished. Full architecture, physical transition, MPPI,16 candidates, common endpoint and finite-range adhesion remain the same. A versioned admission guard binds the actual partial-training counters instead of silently relabeling them as600. Evaluation preparation/transfer is in progress; no fresh-test outcome exists yet. Training must not restart automatically. Evidence: `round11_user_training_stop_current520_independent_test_v199.json`.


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


### 2026-11-04 — v200: current frozen520 evaluation timing and retry attribution

Across112 completed policy calls, mean observation update was0.0968s and planning50.0305s. Mean simulator/bridge execution was2.1572s and public completion monitoring0.0443s. Planning accounts for95.61% of this accounted per-control time, excluding initialization and uninstrumented storage overhead. This percentage applies to the whole planning block, not a separately timed physical submodule.

Actual runtime counters contain1116 batched physical transition calls and271 fine retries. At50 coarse substeps and200 fine substeps, these produce55,800 coarse plus54,200 retry microsteps:49.27% of the batched microstep count comes from fine recomputation. The immutable current source was SHA-verified: a failing coarse row triggers whole-batch fine recomputation, with row selection only after the complete fine solve. These are batched steps, not16 serial candidate executions. Contact position/velocity constraints and mean-trajectory validation multiply this work. Selective per-row refinement is a prospective optimization candidate requiring off-test numerical equivalence proof; no current frozen weights, runtime, budgets, stopping rules or trial outcomes were changed. Training remains user-paused. Evidence: `round11_current520_inference_bottleneck_v200.json`.


### 2026-11-04 — v201: selective fine integration and cached/rowwise contact solving

Implemented a separate inference candidate that integrates only coarse-failed rows at the fine resolution, preserves the original dense NN residual callback shape, merges returned states/audits, caches numerical-selector compilation, and transfers the coarse validity vector to host once. A second candidate caches QP combination/mask/identity constants and fuses scalar conjunctions. A third retains per-row KKT-certified solutions while enumerating unresolved rows completely. All neural modules and physical force/friction/adhesion/constraint limits remain present; training remains paused.

Two CPU reference transitions and six initial-state GPU comparisons completed. The six-state GPU round passed but exercised no retry, so it is not admission evidence. Five later imagined-development states then exercised real mixed retries. The direct subgroup candidate retained all feasibility flags and every coarse-accepted row bitwise, but two inputs had strict pose/velocity/impulse mismatches; that numerical comparison failed and remains preserved. The candidate was not deployed. R3 owner697957 now isolates the rowwise KKT/cache change before combining it with selective integration. All data comes from preexisting development captures, not the active fresh-test episode. Failed harness attempts and all source/result versions are recorded. The original frozen520 formal evaluation continues unchanged. Evidence: `round11_selective_refinement_and_rowwise_QP_v201.json`.


## 2026-11-04 — v205: inference cache validation and storage repair

User requested failed-row fine retries and fewer repeated solver operations/synchronizations. Training/QAT stay paused; frozen520 full1,098,888-parameter model retained. Rowwise KKT/constants passed5 retry-state strict comparisons; three native full-MPPI queries had identical proposals, scores, ranking and actions. Those native queries had0 fine retries and do not admit subgroup integration. Failed subgroup results remain archived (2/5 strict comparisons fail; batch-global position projection is the first divergence). Cached selector/metadata adapter R5 passed all5 retry inputs with the complete residual/physics. Three selector host transfers now share1 copy. Single-run native warm timings showed only modest changes, no real-time or publication speedup claim.

Frozen v199 formal seed4601 ended after161 controls due storage EIO before a task endpoint. Complete records retained, no task SR committed. The rename recovery verification-stat escape is fixed and2 fault injections pass on Windows and native Linux. New immutable v205 package contains exact caches and I/O repair; selective subgroup fine integration disabled. Native owner28868 runs the final complete-planner comparison; bounded watcher28946 may activate the new package and resume the same registered32-seed frozen-weight cohort only after zero action/sequence differences. No training or QAT restart. See `round11_selective_refinement_cache_validation_v205.json` and actual live qualifier/activation state.

Final v205 admission update: all3 native complete-planning queries have zero action/sequence/score differences; all input histories and actual checkpoint bytes match. Initial postprocessor path-equality failure is preserved and corrected by content-SHA validation, with numerical gates unchanged. Package b4032a69…fd55e activated; owner48517 launched new fixed520 evaluation worker29063 on registered seed4601. At final snapshot the scene is initializing,0 completed trials, SR unavailable. Old161-control storage-interrupted trial remains archived. Two warm native planning queries: reference14.743/27.616s, candidate14.688/28.134s; this single run establishes no stable overall speedup. Selective subgroup integration remains disabled and explicitly pending; reductions in host-transfer counts must not be presented as demonstrated wall-clock improvement.

Additional selective development (v207/v209/R10): independent per-row position stopping/fallback plus original-shape NN/geometry passed all5 retry inputs versus its own independent-position reference (R9). It is a separate numerical executor and was not promoted as old-reference equivalence. Retaining the original position algorithm with padded geometry then matched all5 state-field comparisons and feasibility masks versus the original deployed numerical reference (R10). One rejected row still has control-impulse diagnostic delta9.83e-17Ns, so the original aggregate strict gate remains failed; the failure is preserved and selective integration remains disabled in formal v205. There is no demonstrated wall-clock improvement; padded geometry adds work. A single A100 diagnostic transition split75.84s into coarse12.89s and fine62.94s (200 fine microsteps). Subsequent work should target the fine loop/solver dispatch rather than claiming subset size alone improved latency. No additional training, QAT or formal-source edits.


## 2026-11-04 — v211: user enables selective integration and starts evaluation

User explicitly requested enabling selective fine integration in formal evaluation and starting it. New immutable package `package-selective-runtime-v211` SHA8ad4a857…12d5b1 uses the full frozen520 checkpoint e7cf453c…ec6f8, unchanged1,098,888parameters, K16/I1, existing H3/H5 allocator,300-control cap,10um/1s endpoint. Coarse-passed rows are retained; only coarse-failed rows receive fine contact integration. NN and geometry batch shapes stay dense; all contact/SQP constraints and cached selector metadata remain. R10 five-input state/feasibility comparisons match; one rejected-row aggregate impulse delta9.83e-17Ns remains disclosed. This is a user-enabled measured runtime study, not a claim that the old aggregate diagnostic gate passed or that latency improved.

Old v205 trial was gracefully ended via SIGINT to its verified owned worker after the new package was concrete and bound. All observations/actions and user-switch receipt retained; do not report it as completed task SR or pool it with the new runtime. Same registered32 resets are restarted for this separate version; the first reset has earlier partial exposure, so do not call all32 wholly unused. Stable owner48517 started new worker29905 on seed2026114601. At first observation native scene initialization is running,0 completed trials, SR unavailable. Float/ablation/QAT training stay paused,0 updates. See `round11_user_selective_formal_v211.json`.

V211 execution verified: SDK started,5 actual controls executed, full1,098,888 logical/resident parameters and e7cf453c…ec6f8 frozen checkpoint confirmed. Returned policy record has `selective_refinement_runtime.enabled=true` and the actual planner adaptive schema is `qawm-selective-refinement-v211`,50 control-transition predictions/425 accepted coarse rows so far,0 fine retries (approach phase). First-plan reference admission completed before actions.0 completed episodes, SR unavailable; do not call the feature toggled-on a measured fine-branch speedup. Actual adaptive counters are nested under `record.planner.adaptive_integration.adaptive_integration`.

2026-11-04 13:28 status: v211 worker29905 live,24 controls completed,0/32 completed trials and SR unavailable. Actual planner statistics now show5 fine retries, each1 of16 candidates,1000 fine row-microsteps and15000 full-batch row-microsteps avoided;0 regime fallbacks. These operation counts do not establish wall-time speedup. Independent public RGB completion monitor sees0 peak lift and112.96um XY error, no completion trigger; no completed pick/place success. No source, weights, controls, success labels or training jobs changed during this read-only observation.

2026-11-04 14:00 first v211 assigned outcome: seed2026114601 ended after40 controls, success=False, raw classification planning_or_perception_failure. Last policy call40 failed with explicit CUDA out-of-memory RuntimeError; no action returned. Public completion monitor never triggered stable observation; peak public lift3.26um, endpoint XY error100.96um. Preserve the failed raw result and error; do not describe this as a completed full grasp/place or silently exclude the runtime failure. No complete32-trial SR yet. Seed2026114602 is live (23 controls at snapshot), owner48517/worker33225. No source, checkpoint, success criteria or training jobs changed during this status check.


## 2026-11-04 — read-only v212 investigation of v211 CUDA-capture OOM

Both first v211 trial failures enter the selective fine transition and fail at cuda_graph_kernel.py:31 / torch.cuda.graph capture_end, in the captured contact/repair velocity solver. First run fine batches1/2/3/4, second1/2/5; both retain increasing per-shape graph variants. Model weights4,395,552bytes; PyTorch peak reserved893,386,752 and868,220,928bytes respectively. Generic CUDA OOM is therefore not proof that model weights exhausted24GB VRAM. Current NVML during third trial reports9791MiB used/14426MiB free (not an OOM-instant sample). Container RAM limit68,719,476,736bytes, recorded max68,718,714,880bytes, failcnt3; current usage62.38GB includes47.77GB file cache, which is partly reclaimable. Historical cgroup failures are evidence of pressure, not proof of the allocation cause.

Leading hypothesis: dynamic selective batch sizes multiply persistent CUDA graph variants and associated resources without a shared byte budget, interacting with host/driver memory pressure. CapturedContactKernel has a per-object8-shape limit, so do not call every cache unbounded; normal projection retains a separate handle per signature. Exact GPU/driver/host allocation still needs controlled development reproduction. Prior statement equating the error directly with full GPU VRAM was too strong. Short correctness tests did not establish long resource stability. Proposed repair is bounded graph ownership or exact eager contact execution for uncommon fine shapes, with all physics and NN modules retained. This investigation leaves current evaluation and user-paused training unchanged.


## 2026-11-04 - bounded CUDA graph cache v213

Frozen520 M0 and selective fine refinement continue with a process-lifetime cap of eight graph captures, at most two per solver kernel. Rare batches and fine/repair calls use the original tensor physics. A native B16 development replay matched eager physical states and impulses within tolerance and all row flags exactly, including a selective retry. The cached replay used six captures and 2,554 rare eager dispatches. The separate registered 32-seed evaluation launched on seed2026114601, PID35944. Actual policy records reached eight captures and 12,600 budget fallbacks. Results from v211 remain separate. Full-run memory stability and cohort success rate are pending.
