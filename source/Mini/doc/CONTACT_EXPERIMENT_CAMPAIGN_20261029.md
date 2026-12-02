# Native QAWM-Contact experiment campaign, 29 October 2026

The user explicitly authorized starting experiments and parallel work on 29 October 2026: “可以，开始速速推进实验，并行进展”. The previous training hold is preserved under `Mini/new_data/contact_physics_v1/campaign-20261029-v1/before/`; the current authorization does not replace physics, camera, orientation or learned-controller qualification.

## Version and scope

- Actual task: 50 µm metal cube on a 350 µm fixed support. This is distinct from the earlier 80/200 µm draft and the old Task-1 insertion model.
- Original initialized native checkpoint and manifest remain unchanged.
- New resident package: 885,095 parameters, including separate orientation and learned-transition heads. Hybrid execution does not use all resident heads.
- Source-v2 snapshot contains 70 files. `source-manifest.json` SHA256: `465f90f2e399e30de4409154f95dcd12db5045282d54efe9a01965eff5744882`.
- No Task-2 learned-policy SR, real-robot result, deployed-INT8 speedup or successful QAT result has been measured by this campaign yet.

## Work completed

1. Added a non-colliding fixed RGB goal marker, same-frame rendered optical poses, actual action memory, and explicit reset-curriculum arguments. Camera pose updates must be enabled in Isaac; the default caches initialization poses.
2. Static marker projection/adapter audit passed in `scene-inspect-a2`: fixed-detail 0.14388 px and wrist 0.69512 px. The support precheck also passed. These do not qualify learned localization or contact/grasping.
3. Adapter/geometry/MPPI regression adds invalid-ray rejection, temporal fallback, 6D rotation representation, distinct transition modes, warm start and returned-sequence rescoring.
4. Physics regression adds 6DoF transitions, substeps, unilateral normal response and tangential friction limited by existing normal load. Touching without squeeze is not a grasp; opening releases the object. Closure stiffness and command-tip offset remain declared uncalibrated priors.
5. Added strict native episode/data split validation, real-RGB visible-keypoint supervision, bounded fitting CLI, QAT preparation and frozen Q/DQ reference. The Q/DQ reference is floating arithmetic, not a deployed integer GPU engine.
6. A100 environment `/opt/qawm-contact/envs/train` uses independent Python 3.11.14 and torch 2.7.1+cu128, without changing the CPU-only base. Both 80 GB A100 cards passed short CUDA forward/backward/update probes. Those probes are environment tests, not model experiments.

## Recorded failures retained

- `scene-inspect-a0`: zero camera quaternion because the camera pose update option was disabled; error artifacts retained. Its finalized failed worker needed owned-process cleanup after hanging in application shutdown.
- `scene-inspect-a1`: GPU admission rejected while the previous CUDA context was draining. Admission now waits within a bounded deadline.
- `integrated-cpu-v1`: test/quantization source-version mismatch during integration; retained as an integration failure, not an algorithm result.
- A100 immutable source-v2 CPU integration: 56 passed / 1 failed. The failing multistep backward test exposes NaN gradients. World-model fitting is blocked until fixed; perception-only fitting does not call that path.

## Data and experiment boundaries

`rgb-pilot-b0` collects bounded correlated random exploration, with disclosed physically ungrasped reset curricula and randomized source offsets. It contains public dual RGB, camera calibration, robot telemetry/action memory, executed actions and scalar environment reward. RGB-visible annotations are generated from declared appearance, not simulator pose projections. Diagnostic truth is stored separately and never fed to the action sampler or observation adapter.

The pilot assigns episodes to train/prediction-holdout before fitting. Immutable completed prefixes may be published as explicit pilot subsets while later collection continues. They are not final test data. A native endpoint evaluator is separate from action selection and requires final-window stable placement and tool withdrawal; it is not the old Task-1 detector.

Formal ACT/DP/π0.5 Task-2 behavioral-cloning experiments require verified successful human-visual or learned-policy demonstrations. Random exploration and old scripted scene reviews must not be relabeled as successful demonstrations. Old Task-1 baseline data has a different input/action contract and historical teacher lineage.

## Scheduling

- 4090: scene qualification and native data collection; final policy latency is measured separately without Isaac or competing GPU jobs.
- A100 GPU 0: perception/world-model fits and core transition/representation ablations after their respective gates.
- A100 GPU 1: ACT/DP and QAT fits as dependencies permit. The existing π0.5 recipe is two-card OpenPI/JAX FSDP; retaining it requires a two-card reservation, not an assumed single-card run.
- QAT compares FP32/FP16/PTQ/ordinary QAT/contact QAT under matched modules and search settings. Actual INT8 export, kernel inspection and deployment measurement remain separate requirements.

Runtime artifacts and bounded job commands are under `Mini/new_data/contact_physics_v1/campaign-20261029-v1`. A100 environment/probe records are under `/opt/qawm-contact/bootstrap`.


## Executed first batch and source-v4 release

Two A100 appearance pilots completed 200 actual optimizer updates per seed (0 and 9) on 3 training episodes and one independent prediction-holdout episode. Four episodes were conservatively relabeled from RGB; the original eight-episode exploration pilot remains immutable. The retained dataset manifest SHA256 is `b0b664f00afd96bdad407e993e0bcb614adf1ea501f24544807b1f0b1826ab85`. Unique holdout has 16 real frames; fixed-cube / wrist-cube / fixed-target / wrist-target visible point counts are 14 / 4 / 16 / 16. Mean 2D L2 pixel errors after fitting are respectively 8.067 / 13.277 / 3.973 / 15.375 for seed0 and 7.172 / 13.151 / 2.239 / 14.141 for seed9. The supervised visible-region centroid is not physical COM. These pilots measure appearance fitting, not world-model prediction, Task-2 SR, physical localization precision or QAT.

Published appearance checkpoints under `native_model/artifacts/` are `qawm_contact_appearance_seed0_200_20261029.pt` (SHA256 `0d83bb4a1296396e5763c77eaf58ff002bb8975240cbcd34071975bab33602e4`) and `qawm_contact_appearance_seed9_200_20261029.pt` (SHA256 `1454b8ab0cc2eb25208ecefd1f27732240d9f63f4d61d97a8be348407e17ab06`). Checkpoint reload was verified. There are zero new world-model optimizer updates. Legacy optimizer totals are not inferred to be dynamics updates; current code uses separate perception/world counters. No qualification flags were promoted.

The retained v2 NaN failure was fixed in v3 by nondimensionalizing impulse/angular computations and distributing support adhesion over the contact patch rather than an arbitrary corner. Invalid zero-confidence geometry is explicitly rejected before imagined dynamics. Source-v3 passed 108 CPU integration tests, zero failures/errors/skips, and valid-geometry H10 forward/backward on both A100 cards with finite gradients and unchanged weights. GPU fixtures used synthetic calibrated heatmaps while preserving the actual CNN feature-gradient chain; they are numerical validation, not learned-geometry measurements.

Source-v4 contains 88 immutable files; source-manifest SHA256 `b0b70fb506cb09e601f4d7e2243814b58997aedf72191394104e9bea21d7995d`. The physics/model/planner hashes match validated v3. Seventeen targeted training/QAT tests passed with zero skips. Selective QAT uses explicit standard signed W8A8 [-128,127] and original frozen fake-quant weight codes to preserve boundary rounding. Freeze-to-FrozenQDQ ONNX opset17 graphs pass checker. ONNX1.18 lacks the DQ v17 reference evaluator, so standard conversion to opset19 was used only for an extra CPU numeric check: maximum next-history error 5.96e-8. This does not establish opset17 target-runtime execution, TensorRT INT8 kernels, QAT student training, task SR or deployment speedup.

`rgb-pilot-b0` finished eight episodes, 128 dual-RGB observations and 120 random controls. Collection-phase wall time was 784.04 seconds, including resets/IO and excluding previous renderer startup. Short-episode cost must be profiled before extrapolating large task evaluations. All diagnostic truth remains outside public input and RGB supervision.

The first contact diagnostic (`profile-contact-c1`) completed 22 controls / 4,400 physics ticks. Maximum reported finger overlap was 0.0721 um; a 20 um tool lift produced approximately 20.0012 um object lift, followed by release to support and no residual tool contact. Held-state instantaneous linear/angular speeds remain large (about 1.8 mm/s and 69 rad/s at control snapshots), so stable grasping and scene physics are not qualified. This fixed-action diagnostic is excluded from training demonstrations and learned-policy success statistics. It lacks an adhesion-off matched control, so lift cannot be attributed to adhesion.

The c1 CPU profile was invalidated by the SDK replacing CPython's profiler hook; the invalid output was retained. The c2 scene correctly rejected a colliding video filename before any control; no recording was overwritten. The c3 job uses a unique child ID and reinstalls/dumps the profile around the actual post-startup scene. Only complete, covered c3 output may be used for component attribution.

User confirmed that no successful human-visual or learned-policy Task-2 demonstrations currently exist. ACT/DP data contracts and author-model factories are prepared, but formal behavioral cloning has not started. The pi0.5 native OpenPI/JAX recipe still needs full factory/tokenizer/checkpoint qualification and reserves both A100 cards. The next world-model gate is validated scene contact dynamics plus sufficient public visual geometry/orientation coverage; a perception warmup cannot serve as the floating dynamics teacher for QAT.


## Final bounded diagnostics and archive relocation

The c3 profile completed 22 controls / 4,400 physics ticks with verified scene-call coverage and 31/31 captured source files matching v4. SDK startup/queue was 137.51s, followed by 225.75s profiled scene host time. PhysX fetch_results self-time was 94.15s (41.7%); the NFS4 review status-file Path.replace self-time was 45.39s (20.1%); all IK inclusive time was 6.54s and all rendering 5.16s. Nested inclusive categories must not be summed. This is a profiled review workload, not policy latency or bulk-collection timing. Review writes status per control while bulk collection writes per episode, so its IO fraction cannot be transferred directly. The c3 owned workers exited, the shared lease was released and no GPU compute process remained. Held-state jitter and adhesion causal effects remain unqualified.

A real sequential observe audit on the 16 unique holdout frames loaded both appearance checkpoints under v4 without heatmap override, diagnostic truth, MPC or new fitting. Every heatmap min-view confidence was 1 and triangulated depths were positive, but fresh object/goal geometry passed in only 1/16 and 1/16 frames for seed0, and 2/16 and 1/16 for seed9. Reprojection was the principal rejection reason under the unchanged 3px threshold. After actual history decay, object/goal confidence >=0.5 counts were 3/4 and 5/4; simultaneous valid object+goal frames were 0/16 for both seeds.

A CPU RGB-annotation-only triangulation audit isolates the immediate cause: the goal has16/16 paired labels passing the same3px gate (mean reprojection0.178px, max0.390px). Object dual-view valid annotation overlap is only2/16, with both passing (mean0.421px, max0.763px). On those same two frames both models fail (mean reprojection8.341/7.718px); goal prediction means are7.927/6.512px. Thus prediction accuracy and very limited paired-object coverage are the immediate blockers on these available frames. This does not establish physicalCOM accuracy or general reliability from two object examples.

The local C drive ran out of free space during c3 download. Original remote artifacts remain intact. Complete new archives and mirrored earlier pilot/validation reports are under D:/qawm-contact-experiments-20261029. A partial C-side c3 download must not be treated as complete. No unrelated files were deleted. Current detailed dashboard is QAWM-experiment-progress.canvas.tsx on D. Research dynamics updates, Task2 learnedSR, QAT student training and deployment INT8 measurement remain zero/unmeasured, and all qualification flags remain unchanged.


## 2026-10-29 late batch: cleanup and matched perception pilots

Windows C drive recovered from about57MB free to about12.0GB free. Seven physically-on-C archive directories (8,467 files;11,976,431,913 logical bytes) were SHA256-verified on healthy E before removing only redundant C copies; original paths remain accessible through junctions. The previously linked pi_dart ancestor was excluded from reclaimed-space counts. New experimental artifacts remain on D and servers. Original datasets, checkpoints, paper files and active chat/application history were preserved. Detailed desktop audit: D:/qawm-contact-experiments-20261029/cleanup/cleanup-summary.json.

Existing exploration8 was reused without new collection. New immutable dataset rgb-exploration8-labels-v3 contains6train/2prediction-holdout episodes with unchanged reset-group splits; first4 completed shard bytes are retained. Dataset manifest SHA256 cadf51c8907fdaabe070473a9e9c1a4199f37025e240ade434d5e27acd4c074b. New holdout ep298 has16 paired object annotations; RGB-only labels pass the unchanged3px stereo test. Both holdouts have now been inspected for development diagnosis, and are not fresh final test episodes.

Three matched perception variants completed seed0/9 from scratch,1000 actual updates each, batch2 and LR3e-4. All6 checkpoints reload, world updates remain zero, and no control/scene/orientation qualifications were promoted. Base source-v4 manifest b0b70fb506cb09e601f4d7e2243814b58997aedf72191394104e9bea21d7995d; coord10 candidate99f7ceff430145b769159de64797b22f9637488c4f446885b459eab0162c4093; kernel5 candidate04d27c930862ed2ba3d47913a73226f874794951131502cc0868b658c087bb78. Coord10 altered only existing normalized coordinate-loss weight and did not consistently repair stereo geometry. Kernel5 altered only the heatmap head1x1 to5x5 with padding2; original untrained kernel at center and zero outer ring preserve initial outputs and all shared initial weights. Default/legacy behavior and reload passed16 targeted CPU tests. Resident parameter count increases885095 to888167; actually updated vision parameters57986 to61058.

On new holdout298, kernel5 wrist target mean2D L2 is1.77/1.44px for seeds0/9, versus13.60/11.61px base; wrist object2.21/2.41px versus22.53/21.33px. Fresh target geometry passes16/16 in both seeds. Joint object+goal history-valid frames remain7/16 and8/16, versus base2/16 and3/16, so object geometric localization remains a blocker. Old holdout294 kernel5 joint history-valid15/16 and16/16. Full per-seed/per-episode errors and fresh/history coverage: D:/qawm-contact-experiments-20261029/results/appearance8-labels-v3-kernel5/matched-three-way-comparison.json. These are perception debugging comparisons, not contact-graph ablations or Task2 SR.

A2000Hz native contact diagnostic collected4401 consecutive states for each TGS and PGS matched run. TGS lifted20.00024um but showed odd/even-step pose oscillation (x peak-to-peak0.149um, orientation excursion0.329deg), with stationary finger poses. Cached and direct PhysX states agree. PGS only changed solver_type, lifted0.00058um and penetrated up to0.325um; it is not a valid repair. Effective inherited position iteration counts are cube32, robot/articulation192 and scene maximum192, not uniformly32; velocity counts were32. Old manifests omitted effective solver_type, so the new independent audit records config/USD/tensor sources separately. The official-default TGS velocity1 diagnostic is the final predeclared configuration check in this batch; no blind search is planned.

TensorRT CLI is8.5.1 while the installed Python package is10.13.3.9; they are not mixed. First true CLI8.5 build parsed ONNX but rejected the old FrozenQDQ int8-constant Cast/Mul/Q/DQ chain. An independent strict graph normalizer canonicalizes verified weights to int8 initializer directly into DQ, preserving every initializer byte, scale,axis and zero point. Six CPU regressions passed;18 opset19 reference cases agree exactly before/after. The deployment target graph remainsopset17 and is not declared runtime-validated before the subsequent real build. This is an operator-fixture engineering check, not a trained Contact engine/QAT benefit. Formal QAT students, Task2 learnedSR and ACT/DP/pi0.5 fits remain pending; no successful Task2 demonstrations exist.


## Release-v5 closure, 30 October 2026 (Asia/Shanghai)

The final matched official-default TGS velocity1 probe retained19.99986um lift and release. Held x peak-to-peak decreased0.14901 to0.001431um (104.17x); relative orientation excursion0.32882 to0.001632degrees (201.46x); finite-difference speed p95 decreased283.77 to1.924um/s. Worst finger overlap remains approximately0.07203um; support precheck and post-release contact disappearance passed. Canonical velocity defaults were corrected8 to1, with generic physics_hz still1000 and an explicit reference profile for the tested2000Hz. Effective cfg/USD/available-tensor provenance and a stable settings SHA now distinguish conditions. Old TGS32/PGS32 missing runtime audits are explicitly source-derived replays, not retroactively invented measurements. No scene/orientation/control qualification was automatically promoted.

Canonical native_model now supports the optional5x5 head and reloads both published1000-update perception checkpoints. Frozen sources, original initialization, older checkpoints and old manifests remain unchanged. The optional strict ONNX normalizer and six portable CPU regressions were published independently of the PyTorch quantization forward. Fourteen changed/added release files were byte-hash verified equal across C dynamic source, D source and the server; the combined delta is archived under release-v5-combined against frozen-v4.

The same normalized opset17 operator graph built and executed with the existing TensorRT10.13.3.9 Python builder/runtime. All4 GEMMs used trueINT8 tactics with no GEMM floating fallback; recurrent gates/state and publicI/O remainedFloat. Exactly one enqueue, no warmup or speed benchmark; next_h/reward max absolute errors are5.96e-8 relative to the FrozenQDQ PyTorch reference. The fixture has329 parameters, so this is backend operator acceptance rather than a full Contact engine or QAT task result. Two olderCLI8.5 failures remain intact and are not reinterpreted as compatible. All owned GPU workers exited and released their leases.

The next full-model gate remains object geometry/orientation and contact-rich data under the corrected reference configuration. New-holdout kernel5 object+goal history-valid coverage is7/16 and8/16; no world-model optimizer update, formal Task2 learnedSR, QAT student or ACT/DP/pi0.5 fit was produced. The six1000-update runs are perception diagnostics, not the paper's core graph/history/physics ablations. See campaign-round2-summary.json and the per-seed/per-episode raw reports for all measured values.


## Round3 causal geometry and contact-data audit,30 October2026 (Asia/Shanghai)

The visible gold-region centroid was identified as a different target from the uniform cuboid physical COM. A frozen current-RGB cuboid fitter now uses the declared robot CAD, public robot FK and projected occlusion masks; it does not read object pose/contact truth. The unchanged fit gates accepted15/16 frames of inspected holdout298. An isolated evaluation-only comparison after source/gate freeze measured COM error mean0.4774um,p950.5855um and orientation error modulo24cube symmetries mean1.401degrees. That inspected holdout is not a fresh final test. Original shards, split membership and earlier masks remain unchanged. Frozen all8sidecars accept30/96train and23/32prediction-holdout frames; zero-coverage episode293 is retained in the report. No simulator-derived pose targets enter fitting or training.

A public-CAD FK audit matched23declared robot-tip snapshots within0.003183um. The old2.5um-sphere tip proxy was geometrically inconsistent with the actual100um grooved tapered needle: during a real reference grasp it predicted3.80--3.85um gaps, closing the2um residual gate. A new isolated candidate represents each tip by24adjacent convex slabs and the proximal body by its declared mesh hull, preserving the groove. The pure-CAD conservative maximum surface approximation is0.088076um and tip volume difference0.068681percent; the overall convex hull would fill approximately11.94percent extra volume and is excluded. The candidate also corrects zero-action actuator command tracking using declared50um/s per-finger speed,7.5N/m compliance and3uN force limit.

The first contact-rich collection retry completed3shards before stop, but native deep-overlap diagnostics reached26.910um during unrestricted closing. Independent mesh checks confirmed35/38deep-contact windows really intersected. The entire run is quarantined with world_fit_allowed=false; no successful training/physics claim uses those data. A separately frozen2episode diagnostic batch uses public-command-only aperture and tool-height limits; requested versus effective actions are recorded separately. This restricted operating envelope is not the nominal Task2 benchmark or a measured hardware limit. Results are pending while the owned bounded collector runs.

The predictor also exposed a support-solver failure: filtering to the currently lowest vertex discarded other swept-contact constraints, producing hundreds of micrometres of spurious displacement in0.1s from a slightly tilted RGB state. Keeping all8unilateral support constraints removed this explosion. An independent exact3variable floor-normal QP reference agrees across10/2/0.5ms steps on the isolated normal-only case. Full finger/friction integration is being tested separately; normal-only reference results are not complete contact-model qualification. Original solver failures and the independently frozen baseline remain preserved.

Formal Task2 learnedSR, QAT student results and behavioral-cloning baseline fits remain unavailable at this stage. The planned first motion-only diagnostic fit freezes perception and uses only current-RGB-derived geometry/projection targets; it must record actual nonvisual motion gradients and numerical parameter changes. A diagnostic checkpoint cannot be promoted by relabeling its stage to bypass formal world/QAT qualification.


## Collector closeout and conditional endpoint QA,30 October2026 (Asia/Shanghai) [collector-closeout-v1]

The unrestricted near-contact retry completed3episodes/75observations/72random controls before a physical QA stop. Native penetration reached26.910um and original-mesh checks intersected35/38inspected deep-contact endpoints. All r2 data remain quarantined with world_fit_allowed=false; no favorable fragment is used as a successful demonstration. The initial-reset CAD check was clear before the first physics tick, so this failure arose during unrestricted random closing rather than being hidden by reset settling.

The sole limited-envelope retry used the predeclared aperture floor52.508729um and command-height floor equal to the known support plus50.500052um. The public-command projection does not read object/contact truth; requested and effective actions are separated and effective action memory is verified. CAD boundary clearance passed. Episode305 stopped after its first control when the physics-rate native minimum was -0.103080645um against the unchanged -0.1um guard, approximately3.08nm beyond the threshold. The final original-mesh endpoint was nonintersecting; this does not erase the within-window violation. Its2observations/1action prefix remains an unsafe partial, episode306 did not run, and the entire batch is excluded from world fitting. No further collector retry was launched. All owned Isaac collector workers exited and released the shared lease.

Old rgb-pilot-b0 was separately audited only for endpoint-quality eligibility under its historical2000Hz/TGS velocity32 condition. Missing physics-rate histories and unlogged exact finger-body orientation preclude global/contact-rate qualification. The first transition of each episode is rejected because its initial object truth was unlogged. Isolated QA combines object diagnostic pose with the declared24-slab CAD geometry, FK rotation, recorded-tip discrepancy margins and the fixed -0.1um threshold; missing or >0.1um FK datum mismatch rejects. The slab outer surface bound is0.08807568um. Endpoint eligibility is99/120 and transition eligibility91/120. Requiring every burn-in/rollout transition to pass gives61/88burn2/H3windows:41/66train and20/22prediction-holdout. This is a conditional old-configuration prediction domain, not a physics qualification or nominal Task2 benchmark.

All public observation tensor fields/dtypes/shapes/bytes and all actions/rewards across8raw/derived episodes were matched; only RGB weak labels differ. The active derived manifest remains cadf51c8907fdaabe070473a9e9c1a4199f37025e240ade434d5e27acd4c074b. The mask-only artifact transition-quality-mask-derived-v3.json has SHA66470bce9d189c248f4265b35ceae069ae73ee3693acfd528c9ca47790afe78a; lineage receipt SHA06667b73a72451195cfd0974858b896fac78c7d9a8df7bf4ffaa7be49ec6cb8e. Trainer receives only Boolean eligibility, reasons and source hashes; diagnostic pose/forces remain in a separate private QA directory. Original shards/splits and failed collections are preserved.

The independent collector-review-v1 payload fixes native Nx1/empty/None parsing, explicit optional curricula, static public-command diagnostic projection, owner safe-stop and atomic failed-prefix retention. It also separates camera success from formal physics qualification and embeds actual cfg/USD/available-tensor settings provenance plus a stable fingerprint. Thirty CPU tests, including real native-contact replay and original unsafe-public action-memory checks, pass without a GPU. Wide-v1 reset/default benchmark behavior is preserved; local-contact-v1 remains opt-in diagnostic collection only. After root review, the6-file delta was hash-guarded, backed up and published to C/D/4090 dynamic source; canonical CPU replay passes30/30. Release receipt SHA4c3cc830f0627fceabc0d02251b59b425e4c4095783a1204b8d3c3aa62e1f83d. The two-edge native summary requires corresponding finite minima/contact counts and valid physics tick counts; missing counts/ticks cannot silently pass as no contact. These changes do not promote scene/orientation/control flags or establish Task2 learnedSR/QAT results.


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


## Round4 matched dt and collision-geometry audit,30 October2026 (Asia/Shanghai) [round4-dt4k-audit-v1]

One matched4kHz control reproduced reset305 and its original first effective action. All19initial non-RGB public fields matched exactly; captured cfg/USD effective settings differed only in physics_hz2000to4000 and dt0.5to0.25ms. The fixed -0.1um native-gap gate failed: minimum was -0.108012930um versus the old2k -0.103080645um. The400tick record is complete. A first pre-control interface attempt was separately rejected by a JSON list/tuple/default-decimal comparison guard; it executed0controls and is not a4k physics result. Restoring every original JSON config value and normalizing the roundtrip resolved the interface issue. All owned diagnostic workers subsequently exited; no new contact dataset was collected from this failed condition and no qualification flag was promoted.

Private CPU analysis found39/400ticks with original mesh surface intersection. A triangle linear program measured maximum original surface intrusion into the cube of0.101793706um at tick124; the24-slab conservative SAT minimum was -0.101793706um. This surface metric is not the minimum translation distance of a nonconvex solid. Native separation at tick124 was positive0.001712855um; at tick125 native separation was -0.108012934um while the solver-updated original CAD geometry was already separated. Contact data and postsolver geometry therefore require phase-aware interpretation. They are not interchangeable instantaneous depths.

The actual needle-tip AABB longest extent is99.999905um. NVIDIA documents SDF spacing as longest mesh AABB extent divided by resolution, yielding0.097656157um for1024. The authored sparse settings are subgrid6 and BitsPerPixel32; runtime contactOffset is0.5um and restOffset0. An ideal exact-sample trilinear Lipschitz interpolation scale is0.08457um, but actual cooked-grid/sampling error was not read back, so this is not a certified PhysX error bound. These observations motivate the single next matched SDF1024to2048 condition, not a relaxed penetration threshold or a sweep of Hz/PD values. That condition is separately preregistered and queued after the independent development closed-loop worker; it has no result at this journal entry.

Readonly USD reconstruction verifies that the current mesh-composite option combines source-base constant-density scaling with actual shaft/tip closed-triangle volumes and a declared7800kg/m3 steel prior. Each finger total is2.236590287e-7kg (base5.800781219e-8 plus needle1.656512165e-7), versus recorded legacy2.986336585e-5kg:133.522times for the complete model. The512factor applies only to base geometric mass scaling. Cube/finger free-pair effective mass would change only0.431percent; fixed PD would become more overdamped, so mass-ratio scale alone is not evidence of a contact repair. No inertia or PD value was changed.

The synthetic adhesion formula has a4nNto0 discontinuity below -0.1um, with an isolated force-only velocity scale of1025.6um/s per4k step for the declared cube mass. The recorded left adhesion did not shut off at the observed violation (2.948nN at tick125,3.632nN at126), because other contact samples remained eligible. The failure is not attributed to complete adhesion cutoff. Diagnostic truth stays private under round4/native-physics; none of these pose/force records is a model target, policy input or action selector.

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


## Round4 native proxy and failed341 prefix,30 October2026 (Asia/Shanghai) [round4-proxy-prefix341-v1]

The requested SDF2048 follow-up failed with the same -0.108012930um native minimum. Backend cooking explicitly capped both Tip resolutions to1250; it is therefore not a measured2048 grid. Its400tick raw trace is byte-identical to4k1024 (SHA39a98d7a50d5323d1c8296d8de6780876d9863bd7ca50c750e76c2af6a99f2e3). No authored cooked-data buffer was found in the original USD. This does not prove a cache bug; sparse planar interpolation can be unchanged. No data were admitted from this condition.

A new declared stage-only proxy replaced each active Tip SDF collider with24adjacent convex slabs, keeping original USD/render meshes unchanged. The8vertex hulls directly reuse original Tip point indices and its parent transform. Static surface error bound is0.08807568um and all48hulls are closed. Physics-purpose material, offsets, collision collections and filtered pairs are preserved; shader bindings were not substituted as physics. Anonymous-stage authoring and a fresh timeline reset rebuilt asset/contact handles. Actual mass/COM/inertia and every readable drive tensor matched the original SDF baseline exactly. Native max_shapes changed16to64; finger/support contact buffers remain256/64.

The single old305 action passed under the4k convex proxy: native minimum -0.00574457um, support plane minimum -0.00129632um, conservative outerCAD minimum +0.00070820um, zero original-mesh intersections over400ticks. Peak contact counts were47/4, below256/64. Geometry condition SHA is78829bac25349c0625c1b606a55b367a5b1e73522483b7fc00f87bc6a87d506b. Reported speed/angular peaks8.42mm/s and597.56rad/s differ substantially from pose-FD1.48mm/s and25.56rad/s. This is geometry-qualified-only diagnostic evidence, not full velocity/control/physics qualification or the original SDF benchmark.

The preregistered random341-344 collection then stopped at341control2. Native window minima were -0.562015/-0.530253um; endpoint native -0.551929/-0.529310um agreed with actual-pose outerCAD gaps -0.560540/-0.513261um. Thus the failed grasp constraint is not explained solely by cache phase. Support endpoint gap was -0.001044um. Only2controls/3observations were retained in episode-202610341-unsafe-partial.pt (SHA725c23589cf0b3a3ee07346cf5742e95d645d0327cfe005fd71fba0683fd2d45). There are0complete clean episodes;342-344did not start. The failure prefix is excluded from all world training; an independently authorized perception-only3frame current-RGB diagnostic may read public tensors without object/contact truth. No clean prefix was published.

A first proxy interface attempt executed0controls because the installed SDK STOP callback entered its interactive while-not-playing render loop. Matching the SDK reset lifecycle guard fixed stage rebuilding. A real faulthandler trace later showed the same loop during SimulationApp.close; future runners guard close as well. These software failures, old snapshots and cleanup receipts remain separate from physics results. No source asset was modified and no qualification flag was promoted.

The next sole numerical condition is16kHz with the same341reset and two frozen effective actions. Requested, effective and servo commands remain distinct. CPU replay verified exact requested/reset values, envelope idempotence and servo integration agreement within2.69e-16m. Each of3200physics calls will log actual post-state/CAD and native samples before and after the same call, without inventing a backend narrowphase timestamp. This probe is pending at this entry and generates no world training data.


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


### 2026-10-30 native matched 16 kHz replay: persistent geometric interference [round4-native16k341-v1]

The single preregistered dt comparison replayed the exact two effective actions of failed reset 202610341, with the same 48-slab native proxy, legacy mass/COM/inertia, PD, adhesion, 10 Hz control and reset. Physics frequency changed from 4 kHz to 16 kHz; 3,200 before/after call pairs were recorded. All 19 non-RGB public initial fields matched the 4 kHz recording exactly. Servo position endpoint error was at most 1.74e-16 m; aperture error was below 3e-18 m. The requested action was not substituted for the clipped effective action.

The original -0.1 um gate still failed: native minimum separation -0.551871494 um versus -0.562014931 um at 4 kHz. Actual declared-CAD slab separation reached -0.538507634 um; 1,307/3,200 post-call states crossed -0.1 um, and 1,450 states intersected the original Tip triangle surface. At the selected worst-CAD state, exact triangle/box LP found 0.524080148 um of original Tip surface intrusion (a surface-depth metric, not full nonconvex solid MTD). Native-vs-actual CAD difference had median 0.003751438 um / p95 0.012858897 um. Before/after pose continuity was exact. Therefore this two-action failure is not explained by a stale contact cache alone, and 4x frequency did not eliminate interference.

Maximum native contact force norm was 0.811171 uN. Support minimum gap was -0.000960933 um; contact buffers peaked at 40 finger / 4 support samples without overflow. Reported angular speed peaked at 45.5892 rad/s versus quaternion finite-difference 7.29788 rad/s; global velocity/physics/control qualifications remain false. This diagnostic generated no training data and no Task 2 success-rate result.

Evidence: campaign `round4/native16k-matched341-v1/run/{summary.json,private-control-comparison.json,private-phase-trace.jsonl,private-analysis/summary.json}`. The 20,130,595-byte private phase trace SHA256 is `f65fe748c95eb76e7814ac472df0471fbb0bfc5b469c20a9b1c5e0bc8ce21e3e`. Physics fingerprint `37a07f769f5d587fe3b8b11a14653f9ea2170fada70b29628c7164468898c30a`; proxy geometry condition `78829bac25349c0625c1b606a55b367a5b1e73522483b7fc00f87bc6a87d506b`. Owner 4037 / worker 4038 exited, GPU applications were empty, and the shared lease was acquired/released nonblocking for verification.

Next single diagnostic: an SI-equivalent numerical length-unit comparison at the original 4 kHz. Candidate source rescales referenced robot/table instances, prismatic initialization and camera clipping, while retaining original asset units in FK. CPU audit found SI collider-vertex and joint-anchor errors below 4e-18 m, and five property-conversion regression tests passed. Runtime mass/COM/inertia/drive, prismatic-limit and actual mesh SI checks must pass before any action. Actual physics-material compliance, cfmScale and contactSlopCoefficient will be audited rather than assumed. This candidate is isolated under `round4/native-units1e4-matched341-v1`; its result is pending, and it does not modify canonical defaults or old data.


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


### 2026-10-30 numerical-unit audit and rejected scale10 articulation condition [round4-native-units-closeout-v1]

The length-unit candidate changed 1e-3 m to1e-4 m with equivalent robot/table instance scale, fixed original-USD FK anchor units, prismatic initialization and clipping. CPU checks matched 63 collider meshes (including48Tip slabs),25 joint anchors and table vertices in SI to below4e-18m. Runtime mass/COM/inertia/drive readbacks passed declared float32 tolerances; prismatic limits and original body-local collider vertices also matched. These static checks did not qualify the dynamics.

Two setup audit errors were retained and corrected in isolated versions: v1 compared importer-normalized live USD prismatic limits against the old unit; immutable original USD gives the correct expected bound. V2 geometric preflight used Gf.ExtractRotation directly on scale10 matrices, causing a13.7144degree rotation error and3.0733um local-vertex error. CPU replay reproduced the false right-slab intersection and removed it with positive-uniform-scale/SVD decomposition. Nine valid-rotation and four invalid-transform CPU cases passed; the old unit result remained unchanged. No audit threshold was relaxed.

The corrected v4 condition then passed all static SI and initial-geometry gates but failed at the first zero-action physics preflight tick (250us). Initial mesh clearance was0.692665um and support gap+0.100004um. One tick later the cube moved3.421mm in y, the pinch moved4.159mm, the right finger hit q=0 with reported velocity-1.646m/s, and native separation reached-0.626620um. Arm joint angles changed by tenths of a radian although the public command was unchanged; both finger adhesion forces were zero. Thus this scaled-articulation numerical condition is unusable, and it does not provide a matched Task2 result. It produced0target341controls and0training episodes; conditional IDs371-374 never started. Owner14537/worker14538 exited and shared GPU/lease were released. No further unit sweep is planned.

Actual in-memory material audit found the scene fallback needle material static/dynamic friction1.0 and cube/support0.600000024 with average combination (nominal finger-cube pair approximately0.8). Resolved compliant stiffness/damping were0, acceleration spring false, restitution0. Finger cfmScale was authored0; other arm links retained schema default0.0250000004. All resolved contactSlopCoefficient values were0. These are resolved stage/API settings; unexposed backend internal solver tolerances remain unknown.

Evidence remains under campaign round4/native-units1e4-matched341-v1/v2/v3 and native-units1e4-contact-bootstrap-v4. CPU rotation proof is v3/rotation-extraction-CPU.json; v4/run/preconditioning-preflight1.json preserves the complete private before/after diagnostic. No private pose/force is exported as training supervision.

A separate force-cap candidate is now preregistered at the original1e-3m unit and4kHz. Its only intended physical config change is grip_force_limit_n3uN to30nN; PD/mass/inertia/adhesion/proxy and frozen341effective actions are unchanged. This is a new disclosed actuator-constraint regime, shared by all future baselines/model priors, not a gain under identical capacity. A flat bilateral Coulomb estimate at mu0.8 needs about5.978nN normal force per finger for the9.565nN cube weight; this motivates the30nN candidate without asserting hardware calibration or successful grasping. Original341two-control QA must pass before conditional371-374 random nine-frame episodes; only whole complete clean episodes can be admitted. Full condition metadata includes units, actual actuator readback, geometry, material, solver, dt and physical source hashes. The running attempt is campaign round4/native-force30n-contact-bootstrap-v1 (owner16603,bounded1200s); outcome pending.


### 2026-10-30 — [round4-implicit-v5-fullH1-AD-FD-incomplete-v1]

The independent implicit-v5 tensor-path fullH1 derivative fixture completed on actual public00 RGB/K/robot telemetry and a frozen reconstructed generic candidate1 action. The200 physics microsteps all included at least one estimated finger gap below2um. Tensor forward took68.12s and backward49.12s, peak allocated654180352bytes; total147.66s is numerical debug timing. Tensor versus CUDAgraph inference physical position/velocity/quaternion/angular-velocity outputs were bitwise equal. Motion gradients were finite and nonzero for fusion, posteriorGRU, graph, imaginationGRU, contact head and residual head; reward/event heads had no gradient. All parameter/buffer digests were unchanged,0 optimizer updates were added, originalworld10 counters and false qualification flags were retained.

The central finite-difference check did not agree: residual_head.2.bias[5],epsilon0.001, AD=-4.58446e-6 versus FD=-0.104904. This establishes neither a validated contact-training derivative nor an optimization benefit. FP32 resolution/contact active-set sensitivity must be separated from an implementation derivative error before newcontact fitting. Raw status records job completion, while ROUND4_INDEX explicitly records full_H1_AD_qualified=false and finite_difference_passed=false. GPU0 worker378473 and supervisor378472 exited, the shared lease was free and no compute app remained at release. Evidence: round4/implicit-v5-h1-AD-public-v1.

A separate development-timing-budget-v1 source version fixes the inherited four-candidate timing label at its source. The runner derives horizon/candidates/iterations and resident learned precision from the actual planner and validates metadata at initialization and writing. Two CPU regressions passed, including rejection of an inherited candidate_batch=4 label forK64. It starts no GPU/SDK job and changes no model/planner math. Historical attempt sources/raw timing files remain unchanged.


### 2026-10-30 contact-rich bootstrap completed under declared30nN regime [round4-force30n-clean4-v1]

The new operating regime retains original1e-3m numerical units,4kHz,TGSvelocity1,48Tip convex slabs, legacy mass/COM/inertia, PD and synthetic adhesion. CPU config roundtrip verified that the only intended physical parameter change is grip_force_limit_n3e-6 to3e-8N. Runtime force readback was verified against this declared0.01factor; other mass/COM/inertia/actuator properties passed the original-SI checks. Physical source modules arm_config/arm_environment/adhesion/native_tip_proxy/physx_com match the original4k snapshot hashes; canonical defaults and old/frozen data were not changed.

The two frozen effective actions of failed reset341 completed800calls and passed the original-0.1um native, independentCAD and support gates. Native minimum was-0.0444490um, conservative outerCAD-0.0613689um, original triangle-surface LP maximum intrusion0.0597289um, support gap-0.00284115um. All intersecting original-surface states were checked. This is a new force-cap regime, not a claim of improvement at identical actuator capacity. Motor drive cap30nN does not bound transient collision reaction; the probe contact-force peak was197.24nN.

After this gate the same SDK instance collected the preregistered random near-contact pool371-374. All four complete episodes passed every control's original native QA and independent physics-rateCAD/support QA: each9RGB/proprioception observations and8effective actions,36observations/32transitions total. IDs371-373 are training and374prediction holdout; no split/seed/action edits or selected successful prefixes were used. The12800physics-call private trace is43107459bytes, SHA2564fc12d60f27882cd4953b6b1e6b8b2e845927d439a6f807beff1ee9ebf8f443a. All4attempts remain in the freeze; failed/unstarted0.

The dataset has contact coverage:11622/12800ticks had a native sample within2um and11135ticks had a finger reaction above1pN. Native minimum over the pool was-0.0186927um; independent outerCAD minimum-0.0417215um. Reported native angular speed reached73.08rad/s while adjacent-postpose finite-difference speed reached2.82rad/s; velocity and global physics/control/orientation qualifications remain false. These private diagnostics are not policy fields or pose/contact training labels.

The final immutable public aggregate contains only whitelisted RGB/robot observations, effective actions, environment scalar rewards, RGB centroid annotations, Boolean eligibility and lineage hashes. Reset/physics truth fields are excluded. It is campaign round4/native-force30n-contact-bootstrap-v1/run/collection/public-dataset-v1, with manifestSHA256 c1928f19ef9402862d2981b5af6feec4e91c317815a563e7e3a8ea15bec0b202 and public quality-maskSHA256476ae0205f3df983db201822125d8c4801090110486839a571d51856afd51131. Raw manifestSHA4eda006181198df9bfb037ea9f25a610d1dd10a4ee3a30a668fdafb76d6dd7cd and raw maskSHAcedda46cb4dc1c811ec819d60c3fc326bdda14813a680f9ef832e58858ad12a2 remain unchanged.

Full actual-condition fingerprint a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8 includes numerical units, actual SI body/actuator readbacks, materials/contact settings, geometry definition, solver/dt, asset and physical-source hashes. Geometry-conditionSHAfd0571e3ec54d0e134cb2aef4e8514a75dab731a1f35d922e3b74cca9ea759c0 and proxy-definitionSHA0de7c377cb33dbaf5dacd30f58aff0613ba45002afec796a101e9af5eeb7189f are additionally preserved. Future baselines and learned-physics priors must share the30nN actuator constraint; transient contact impulses must not be clipped to the drive cap merely for consistency.

Each completed episode was published early as an immutable public prefix for current-RGB visual labeling; visual/training agents received the final aggregate and fixed split. FrozenRGB weak labels and a separate diagnostic fit protocol remain required before world fitting. These are random contact-rich diagnostic sequences, not nominal pick-and-place evaluations or successful demonstrations. Nine observations support short-horizon bootstrap, notH10 windows. This collector performed0optimizer updates and produced no Task2SR.

Owner16603/worker16604 finished naturally after823.57s within the1200s bound. GPU applications were empty and the shared lease was acquired/released nonblocking; release receipt is run/release-receipt.json. The public aggregate, four verified atomic shards, full privateQA/probe traces and isolated source were mirrored under D:/qawm-contact-experiments-20261029/round4/native_physics/native-force30n-contact-bootstrap-v1; no large raw files were written toC. CPU freezer regression4cases passed. The native-data lane is released to the next learned-model development probe; no global qualification flags were promoted.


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


### 2026-10-30 frozen contact-map CPU AD audit [round4-contact-local-map-cpu-v1]

The originalimplicit-v5/3uN captured public-RGB belief/proposal (backendmanifest a71d6d7de7372eec0c36b73a7851a8d723384b2fca906804ebf1eecf4856fdbf) was audited onCPU only. No newGPU/SDK job, optimizer step, frozen-source edit or qualification promotion occurred. The reported first-microstep AD/FD discrepancy is causally explained by zero residual at the inclusive friction-cone apex: identity-branch tangentAD1 versus ideal projected tangentFDmu^2/(1+mu^2)=.26470588. The1e-20Ns implicit clamp further changes sufficiently small finite differences. With captured FP64 incoming v/omega direction, the original velocity core's local AD=-6.65719630139e-7 agrees with FD; this does not establish geometry-direction or whole-horizon gradients. The second position projection is identity for all captured delta rows.

Independent exact-method counterexamples also verify that the complete8-iteration position projection can have a20nm forward jump as a contact gap crosses0, and that sparse normal-pressure selection can make the full contact kernel depend on equivalent floor-vertex numbering (25.3947um/s velocity and.502357rad/s omega differences in an analytic flat-square case). The real captured first-microstep pressure permutation passes, so the latter is not established as its cause or as the cause of whole-H2 Inductor drift. A unique secondary minimum-L2 pressure can preserve the normal resultant in tested fixed-contact cases; contact-set/global AD remains unproved. Mathematical fixed-metric projection examples are not calibrated or installed production physics.

Archive index: D:/qawm-contact-experiments-20261029/round4/contact_ad_v1/index.json (SHA2566cf6d8df88e3f36bf7a52a95ccca10149539128f7d602fd708e5234df40b88d2). Complete exact-source snippets, captured CPU inputs, runnable scripts, numerical reports, source-lineage verification and derivation-and-next-patch-boundaries.txt are mirrored to campaign round4/contact-ad-cpu-v1 and A100 /opt/qawm-contact/round4/contact-ad-cpu-v1. Next patches require independently specified residual feasible-correction semantics, continuous floor/finger projection and unique admissible pressure before motion AD fitting; no detach/STE/epsilon tuning is treated as validation. Native30nN data and neural-only QAT remain separate tasks/conditions.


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
