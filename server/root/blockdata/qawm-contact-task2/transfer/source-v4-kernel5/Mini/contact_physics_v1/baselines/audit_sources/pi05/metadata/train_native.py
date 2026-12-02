"""Fresh native pi0.5 LoRA on two devices; completion and qualification gated."""
import fcntl
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
import time

# Match the qualified allocator after run_env.sh applies its default.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "true"

ROOT = Path("/private/workspace/qawm/baseline")
OUT = Path(__file__).resolve().parent
ACT = ROOT / "runs/act-new-noisy-20261021"
ADAPTER = ROOT / "adapters/mini_new_noisy_pi05_concurrent_20261023_v6"
sys.path.insert(0, str(ADAPTER))
sys.path.insert(0, str(OUT))

def read(path):
    return json.loads(Path(path).read_text())

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def record(phase, **values):
    path = OUT / "status.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(phase=phase, updated_unix=time.time(), **values), indent=2) + "\n")
    os.replace(temporary, path)

def check_concurrent_admission():
    from coexistence import inspect_act
    state = inspect_act()
    assert state['healthy']

def check_two_gpu_qualification():
    proof = read(OUT / "qualification/admission.json")
    assert proof["status"] == "passed_native_pi05_lora_two_gpu_save_restore_update"
    assert proof["launch_spec_sha256"] == sha(OUT / "launch-spec.json")
    assert proof["gpus"] == [0, 1] and proof["fsdp_devices"] == 2
    assert proof["global_batch_size"] == 32 and proof["input_state_dim"] == 14
    assert proof["optimizer_updates"] >= 2 and proof["resumed_optimizer_updates"] >= 1
    assert proof["losses_and_gradients_finite"] and proof["frozen_parameters_unchanged"]
    assert proof["restored_model_optimizer_state_exact"] and proof["restore_update_passed"]
    assert proof["both_devices_used"] and proof["native_fsdp_sharding_verified"]
    assert proof["stock_checkpoint_concurrent_GB_per_item"] == 4
    assert proof["protocol_sha256"] == read(OUT / "launch-spec.json")["protocol_sha256"]
    assert proof["statistics_sha256"] == read(OUT / "launch-spec.json")["statistics_sha256"]
    assert not proof["custom_writer"] and not proof["accumulation"]
    for name in ["save_guard_out", "restore_guard_out"]:
        path = Path(proof[name]).resolve()
        path.relative_to((OUT / "qualification").resolve())
        guard = read(path / "guard-result.json")
        assert guard["exit_code"] == 0 and guard["reason"] is None
        assert guard["gpus"] == [0, 1]
        assert guard["owned_RSS_GiB"] == 48 and guard["working_set_GiB"] == 80
        assert guard["hard_container_GiB"] == 128
        assert guard["allocator_fraction"] == .90

def main():
    lock = (OUT / "training.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "0,1"
    assert os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION") == ".90"
    assert os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE") == "true"
    assert not (OUT / "checkpoints").exists(), "Fresh released-base training only"
    for filename, expected in read(OUT / "source-pins.json").items():
        assert sha(filename) == expected, filename
    check_concurrent_admission()
    check_two_gpu_qualification()
    from openpi.training import data_loader  # Preserve proven native import order.
    from pi_adapter import make_loader
    from lora_config import make_lora_config
    from stock_checkpoint_io import initialize_checkpoint_dir
    import jax
    from orbax.checkpoint._src.serialization import type_handlers
    assert len(jax.devices()) == 2 and jax.process_count() == 1
    assert all(d.platform == "gpu" for d in jax.devices())
    assert type(type_handlers.get_type_handler(jax.Array)) is type_handlers.ArrayHandler
    cfg = make_lora_config(OUT / "checkpoints", seed=42, fsdp_devices=2, resume=False)
    assert cfg.batch_size == 32 and cfg.num_train_steps == 30000 and cfg.fsdp_devices == 2
    assert cfg.model.pi05 and cfg.model.discrete_state_input and cfg.model.action_horizon == 10
    assert cfg.ema_decay is None and not cfg.resume and not cfg.overwrite
    spec = importlib.util.spec_from_file_location("native_train", ROOT / "repos/openpi/scripts/train.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native._data_loader.create_data_loader = make_loader
    native._checkpoints.initialize_checkpoint_dir = initialize_checkpoint_dir
    original_update = jax.config.update
    def local_compilation_cache(name, value):
        if name == "jax_compilation_cache_dir":
            value = str(OUT / "compilation-cache")
        return original_update(name, value)
    jax.config.update = local_compilation_cache
    record("native_main_running", global_batch_size=32, target_updates=30000,
           fsdp_devices=2, gpus=[0, 1], fresh_pi05_base=True, input_state_dim=14,
           stock_checkpoint_concurrent_GB_per_item=4, custom_writer=False)
    logging.basicConfig(level=logging.INFO)
    try:
        native.main(cfg)
    except BaseException as error:
        record("failed", error=repr(error))
        raise
    finally:
        jax.config.update = original_update
    record("native_training_complete_validation_pending", optimizer_updates=30000,
           global_batch_size=32, fsdp_devices=2, final_native_checkpoint_step=29999)

if __name__ == "__main__":
    main()
