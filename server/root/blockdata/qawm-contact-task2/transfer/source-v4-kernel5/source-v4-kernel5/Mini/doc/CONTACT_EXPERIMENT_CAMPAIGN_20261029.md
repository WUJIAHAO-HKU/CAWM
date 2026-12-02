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
