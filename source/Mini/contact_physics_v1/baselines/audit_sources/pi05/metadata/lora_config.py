"""Native OpenPI LoRA options applied to the existing Mini Pi0.5 contract."""
import dataclasses

from openpi.training import data_loader  # Preserve native import initialization order.
from openpi.training import config as official_config
from pi_adapter import make_config as make_full_config


def make_lora_config(run, *, seed=42, fsdp_devices=2, resume=False):
    assert fsdp_devices == 2
    reference = official_config.get_config('pi0_libero_low_mem_finetune')
    base = make_full_config(run, batch_size=reference.batch_size,
                            steps=reference.num_train_steps, seed=seed,
                            fsdp_devices=fsdp_devices, resume=resume)
    model = dataclasses.replace(
        base.model,
        paligemma_variant=reference.model.paligemma_variant,
        action_expert_variant=reference.model.action_expert_variant,
    )
    assert model.pi05 and model.action_horizon == 10 and model.discrete_state_input
    return dataclasses.replace(
        base,
        name='mini_noisy_pi05_lora',
        model=model,
        freeze_filter=model.get_freeze_filter(),
        optimizer=reference.optimizer,
        lr_schedule=reference.lr_schedule,
        ema_decay=reference.ema_decay,
    )
