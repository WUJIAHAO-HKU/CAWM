# Runtime and dependencies

## CPU model code

Add `source/` to `PYTHONPATH` to import `Mini.contact_physics_v1.native_model`. `tools/run_cpu_checks.py` does this for its child processes. The original native model documentation is in `source/Mini/contact_physics_v1/native_model/README.md`.

CPU verification used Python 3.10, PyTorch 2.7.1+cpu, NumPy 1.26.4, and pytest 8.4.2. The archived server environment reports PyTorch 2.7.0+cu128 and NumPy 1.26.0. These environments serve different execution paths.

## GPU runtime

1. Prepare a compatible Linux Isaac Sim / Isaac Lab and CUDA environment; those vendor environments are not vendored here.
2. Select one experiment protocol and its matching source/runtime snapshots. The latest archived execution chain is `server/root/qawm-execution-repair-v16-20261109/`; Task 2's evaluation interface is `server/root/blockdata/qawm-task2-vdw-eval-v226/`.
3. Resolve the absolute source, scene, dataset, checkpoint, and package bindings in that protocol. `server/` mirrors original Linux source paths. The historical alias `/opt/data/private/qawm_assembly` referred to `/root/blockdata/qawm-contact-task2`.
4. Supply the external training data/checkpoints and native dependencies required by the selected protocol. This repository does not contain them. Rebuild native libraries from the corresponding C++ source in the selected snapshot.
5. Verify the source and checkpoint hashes expected by the launcher. Rebinding or modifying files changes historical hash checks; record a new binding instead of bypassing the checks.
6. Run the selected entry point following its included README/protocol. Keep experiment output outside the source snapshot. GPU launchers retain their shared GPU lease/preflight requirements.

The top-level training wrapper `experiments/round11/rigid-position600-v182/train_full_joint.py` additionally refers to a qualified-owner directory and `QAWM600_SCIENTIFIC_ENTRY`. It is preserved as a historical entry point; a clean clone requires those dependencies to be supplied/rebound before this wrapper can execute. There is no claim that every archived experiment is standalone.

## Baseline and visualization dependencies

- ACT/Diffusion Policy adapters: `source/Mini/contact_physics_v1/baselines/requirements-native.txt` specifies the original separate environment. Keep it separate from the CPU checks.
- Task 1 video utilities: `visualization/task1/requirements.txt`.
- Native graphics/physics execution also needs the corresponding simulator assets, GPU drivers, and runtime tools described by the original experiment records.
