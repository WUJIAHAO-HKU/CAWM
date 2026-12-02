# Task-2 native baseline adapters

This package adapts the existing **author ACT** and **native Diffusion Policy** implementations. It does not replace them with a small MLP. `pi05_inputs.py` prepares native OpenPI Pi0.5 inputs; a new JAX/LoRA training qualification is still required before a Pi0.5 run.

## Existing Task-1 inventory

The source machine contains `/opt/data/private/qawm_assembly/baseline/checkpoint-packages/completed-baselines-20261025/`:

- `act/source`: pinned ACT author commit `742c753c0d4a5d87076c8f69e5628c79a8cc5488`; CVAE/DETR + ResNet18. Three fitted Task-1 seeds exist. Seed 0 completed 1,050,000 updates; its selected best epoch is 160. Native action projections were adapted to six commands.
- `dp/source`: native `DiffusionUnetImagePolicy`, ResNet18, UNet, EMA, 100-step DDPM, horizon 16, two observation steps, eight executed actions. The preserved best checkpoint is update 91,515; the full fit stopped as configured at update 189,131, before its 1M target.
- `pi05`: OpenPI/JAX LoRA adapters and a final checkpoint at step 29,999 after 30,000 updates; recorded global batch 32 and two-device FSDP. This is not a validated single-card Torch training package.

These checkpoints were fitted on **Task 1**, not the native cube. The common old training export has 4,198 train and 525 validation successful trajectories, single wrist RGB96, 14 state values (joints plus estimated socket pose), and six actions. Its historical behavior-policy ancestry and the collector's terminal failure are explicitly preserved in its original protocol. The old success metric does not establish stable cube placement or tool release.

## New public input and data admission

`adapter.encode_observation` accepts the complete `PublicObservation` whitelist only. Its fixed 96D state vector contains robot/controller signals, executed-action memory, declared support/task constants, and camera calibration. It adds no object truth or derived exact goal. Native raw cameras remain distinct `fixed_detail, wrist` RGB512. ACT/DP embodiment projections use state96/action5 and two actual images; ACT remains the native CVAE/DETR, DP remains its native multi-image UNet policy.

`data.SuccessfulEpisodes` reads the same native `.pt` episode shards as the world model, with the following additional **BC** admission fields in each eligible manifest entry:

```json
{
  "collection_policy": "human_visual_demo",
  "imitation_eligible": true,
  "source_policy_input_contract": "public_rgb_robot_calibrated_geometry",
  "success_evidence": {"path": "evaluation/episode-id.json", "sha256": "actual-file-digest"}
}
```

`learned_policy` is also admissible if its input lineage is disclosed. Random exploration and scripted diagnostic controllers are rejected even if marked eligible. The success evidence must be an independent record with schema `qawm-cube-success-evidence-v1`, matching episode ID and `task=native_cube_pick_place`, `task_success`, `tool_separated`, `post_withdrawal_stable`, `evaluator_revision`, and a `protocol_sha256` matching the dataset-level `success_protocol_sha256`. These records filter demonstrations and never enter observations or action selection. The reader verifies the supplied evidence and its digest; it does not re-simulate success.

Validation is by reset group in `prediction_holdout`, never the final test. Statistics are fitted on train episodes only. ACT has an explicit padded-action mask. DP preserves its preceding/current observation and action-window alignment. Pi0.5 admits only complete future chunks because its native flow loss lacks ACT's padding mask.

## Source and environment preparation

On the source machine, after deploying this package into the project tree:

```bash
cd /opt/data/private/qawm_assembly
envs/wam/bin/python -m Mini.contact_physics_v1.baselines.package_sources \
  --package-root baseline/checkpoint-packages/completed-baselines-20261025 \
  --openpi-source /opt/data/private/openpi \
  --output /tmp/qawm-native-baseline-sources-20261029.tar.gz
```

Transfer the resulting source bundle and verify its digest on the A100 machine. Extract into `/opt/qawm-contact/native-baselines/`. The bundle includes native author source and the released ACT ImageNet backbone, not old Task-1 fitted weights or data. The experiment source tree and admitted Task-2 dataset are synced separately. Keep native model code hashes in each new run.

Use an isolated ACT/DP environment with the already validated Torch 2.7.1 / torchvision 0.22.1 GPU pair. Install `requirements-native.txt` there rather than changing the base image or the world's training environment. The dependency set is for the adapter's native policy imports; it is not a promise to reproduce the old full Python-3.9 DP workspace environment. CPU and CUDA construction/loss/reload checks are required before a large run.

## Admission and bounded training commands

Assuming the frozen experiment source is `/opt/qawm-contact/source` and eligible data manifest is `/opt/qawm-contact/data/task2/manifest.json`:

```bash
cd /opt/qawm-contact/source
PYTHONPATH=. /opt/qawm-contact/envs/baselines/bin/python -m Mini.contact_physics_v1.baselines.validate \
  --manifest /opt/qawm-contact/data/task2/manifest.json \
  --output /opt/qawm-contact/results/task2-baseline-admission.json
```

No eligible successful demonstrations gives an explicit nonzero exit, rather than generating replacement data. After admission and GPU/environment qualification:

```bash
CUDA_VISIBLE_DEVICES=1 TORCH_HOME=/opt/qawm-contact/native-baselines/act/cache/torch \
  PYTHONPATH=. /opt/qawm-contact/envs/baselines/bin/python -m Mini.contact_physics_v1.baselines.train \
  --family act --manifest /opt/qawm-contact/data/task2/manifest.json \
  --source /opt/qawm-contact/native-baselines/act/source \
  --output /opt/qawm-contact/results/task2-act-seed0-pilot \
  --steps 2000 --max-seconds 7200 --batch-size 2 --seed 0 \
  --lease-file /tmp/qawm-a100-gpu1.lock

CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. \
  /opt/qawm-contact/envs/baselines/bin/python -m Mini.contact_physics_v1.baselines.train \
  --family dp --manifest /opt/qawm-contact/data/task2/manifest.json \
  --source /opt/qawm-contact/native-baselines/dp/source \
  --output /opt/qawm-contact/results/task2-dp-seed0-pilot \
  --steps 2000 --max-seconds 7200 --batch-size 2 --seed 0 \
  --lease-file /tmp/qawm-a100-gpu1.lock
```

The two commands are sequential on GPU 1, never concurrent. The scheduler must use the same lease path. These are explicitly bounded Task-2 pilot recipes, not the old ACT 2,000-epoch or DP 1M-update runs. Pilot validation defaults to 128 deterministic uniformly spaced held-out origins, saved in the protocol, so an initial check does not consume the whole pilot budget. Use `--validation-max-examples 0` for the complete admitted holdout and freeze the selection rule before formal runs. Protocol, actual optimizer steps, loss history, best/latest checkpoints and failures are saved. No simulator SR is claimed by offline fitting. For the final experiments freeze the chosen training budget before fresh evaluation and repeat fitting seeds independently.

## Pi0.5 remaining work

`NativeCubePi05Inputs` maps the real fixed view to `base_0_rgb`, the real wrist view to `left_wrist_0_rgb`, and masks the absent third camera. Native image resize to 224 must be disclosed in its input/compute comparison. All 96 public state values are normalized from train statistics and tokenized before the continuous state placeholder is set to its native 32D shape; actions are padded 5→32. Use `Pi0Config(pi05=True, discrete_state_input=True, action_horizon=10, max_token_len=512)` with `model_transforms()` and reject any sequence that fills/truncates that token budget.

No new Pi0.5 training launcher is claimed ready. Before use, bind the dataset to its native `DataConfigFactory`, validate tokenizer completeness and train-only normalization, confirm the released-base or explicitly disclosed Task-1 warm-start lineage, and rerun JAX update/save/restore qualification. Preserving the proven two-card FSDP recipe requires reserving both A100 cards. A single-card alternative requires a separate qualification and disclosed batch/sharding changes.

## Current blockers

1. No independently verified successful Task-2 public-input demonstration corpus has been supplied. Current random exploration can train perception/dynamics but is not BC data.
2. Author source/backbone and a validated isolated dependency environment must be synced to A100 before ACT/DP fitting.
3. Pi0.5 needs the native JAX environment, model weights/tokenizer, full-state tokenization/data-loader binding and its own save/restore qualification.
4. All trained policies still require the unified 4090 closed-loop evaluator and separately isolated deployment profiling; old Task-1 SR/latency is not carried forward.
