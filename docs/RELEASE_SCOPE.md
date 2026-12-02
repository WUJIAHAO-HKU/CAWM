# Source release scope

Prepared on 2026-12-02 (Asia/Shanghai) for WUJIAHAO-HKU/CAWM.

## Source collections

- `source/` comes from `work/qawm-contact-experiments-20261029/source`.
- `experiments/round11/` comes from `outputs/qawm-contact-paper-cvpr2026/round11`.
- `handoff/` comes from `outputs/qawm-project-handoff-20261104`.
- `visualization/task1/` comes from `outputs/qawm-task1-video-toolkit-20261111`.
- `server/` contains source/configuration/scene files from `/root/blockdata/qawm-contact-task2`, `/root/blockdata/qawm-task2-vdw-eval-v226`, `/root/blockdata/qawm-video-v225`, and `/root/qawm-execution-repair-v15-20261108` and `v16-20261109`.

Source code and recorded provenance are retained. Some source collections overlap because different experiments bind different snapshots; merging them would invalidate their source hashes. Historical model names, information-boundary declarations, diagnostic/synthetic labels, and failed checks are preserved.

## Excluded artifacts

This is a source-code upload. It excludes compiled libraries, checkpoints, tensor datasets, raw episode arrays, recorded videos, compressed delivery packages, caches, temporary logs, installed third-party repositories/environments, and private credentials. Individual non-code artifacts above 10 MB are outside the selected snapshot. Existing references to excluded artifacts remain in their original protocols; references are not download guarantees.

The current manuscript and proprietary font binaries were not published by this code-upload operation. No experiment result was generated or changed for this upload.

## Verification

`SOURCE_MANIFEST.json` records the files in this release, including their hashes and sizes. Run `python tools/verify_release.py` after cloning. `docs/VALIDATION.md` records the checks actually performed. Source completeness here means the available source files in the collections above; external dependencies and historical runtime bindings are documented separately in `RUNTIME.md`.
