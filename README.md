# CAWM: Contact-Aware World Model for Visual Micromanipulation

CAWM studies contact inference, hybrid contact dynamics, and budget-aware planning for microscale insertion and release under adhesion.

This repository collects the available project source code, experiment configurations, model/runtime snapshots, evaluation tools, and source provenance. Historical Python identifiers and directories retain the name **QAWM** so existing imports and recorded source bindings remain intact.

## Start here

- [Native contact world model](source/Mini/contact_physics_v1/native_model/model.py): contact belief, visual history, and learned dynamics.
- [Contact physics](source/Mini/contact_physics_v1/native_model/physics.py) and [MPPI planner](source/Mini/contact_physics_v1/native_model/planner.py).
- [Learned budget allocator](experiments/round11/learned-budget-v215/learned_allocator.py), [QAT export](experiments/round11/learned-budget-v215/qat_export.py), and [deployment](experiments/round11/learned-budget-v215/deployment.py).
- [Training entry point](experiments/round11/rigid-position600-v182/train_full_joint.py) and [protocol](experiments/round11/rigid-position600-v182/PROTOCOL.json).
- [Task 2 baseline interface](server/root/blockdata/qawm-task2-vdw-eval-v226/HANDOFF_zh.md).
- [Latest archived execution chain](server/root/qawm-execution-repair-v16-20261109/runtime.py) and its [audit](server/root/qawm-execution-repair-v16-20261109/CHAIN_AUDIT.json).
- [Task 1 visualization toolkit](visualization/task1/README.txt).

## Repository layout

- `source/`: Mini contact simulation/model modules, configurations, documentation, and unit tests from the local source snapshot.
- `experiments/round11/`: training, continuation, QAT, allocator, evaluation, solver, and visualization development snapshots.
- `server/`: source/configuration/scene snapshots arranged by their original Linux absolute paths. For example, `server/root/blockdata/...` corresponds to `/root/blockdata/...`.
- `handoff/`: implementation snapshots, data contracts, verification scripts, and recorded execution/provenance reports.
- `visualization/task1/`: recording helpers, visualization, integration examples, and tests.
- `docs/`: release scope, dependency guidance, and validation results.
- `SOURCE_MANIFEST.json`: SHA-256 and size of every published source file.

## CPU checks

Python 3.10 is suitable for the following checks. Use a dedicated environment:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install -r requirements-cpu.txt
python tools/run_cpu_checks.py
python tools/verify_release.py
```

The release validation ran 18 existing CPU tests: **17 passed and 1 failed**. The failed historical test expects `microphysics.adhesion_enabled` to be false, while the included configuration returns true. Its source and behavior are preserved. See [validation](docs/VALIDATION.md).

## Training and simulation

GPU/native execution requires the corresponding Isaac Sim/Isaac Lab environment, CUDA/PyTorch, compiled native contact backend, datasets, checkpoints, and the path bindings recorded by each experiment. The archived launchers contain absolute paths and hash checks. Follow [runtime setup](docs/RUNTIME.md) before using a launcher.

This upload contains code and configuration snapshots. Large training datasets, weights, recorded videos, caches, private SSH credentials, and installed third-party environments are outside this Git repository. Original run manifests retain references to these external artifacts. The historical execution audit is included with its original pass/fail state; this release does not rerun or certify the full GPU experiment chain.

For Windows clones containing long historical paths, enable `git config --global core.longpaths true` or clone under a short directory.

## Provenance and licensing

See [release scope](docs/RELEASE_SCOPE.md) and the source manifest. Existing third-party copyright/license notices are retained in their original files. No new blanket license is assigned to the collected research snapshots.

## 中文说明

本仓库汇总 CAWM 的现有项目源码、配置、训练与评估入口、运行快照和来源记录。`QAWM` 是历史代码名称，保留这些名称以维持导入和哈希绑定。大体积训练数据、模型权重、视频及运行环境需另行准备；现有论文文件未因本次代码发布而修改。
