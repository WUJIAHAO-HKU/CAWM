"""Dual-view/public-state transforms for native OpenPI Pi0.5.

This is an input adapter, not a validated new Pi05 training launcher.  Native
JAX/LoRA save/restore and token-length qualification remain prerequisites.
"""
from __future__ import annotations
import dataclasses
import numpy as np
from .adapter import STATE_DIM,TASK


@dataclasses.dataclass(frozen=True)
class NativeCubePi05Inputs:
    def __call__(self,data):
        if set(data)-{"rgb","state","actions","prompt"}:raise ValueError("Unexpected Pi05 public input fields")
        rgb=np.asarray(data["rgb"])
        state=np.asarray(data["state"],np.float32)
        if rgb.shape!=(2,3,512,512) or rgb.dtype!=np.uint8 or state.shape!=(STATE_DIM,):
            raise ValueError("Require native dual RGB512 and the public96 state")
        if not np.isfinite(state).all():raise ValueError("Nonfinite public state")
        if data.get("prompt",TASK)!=TASK:raise ValueError("Use the declared Task-2 instruction")
        fixed,wrist=rgb.transpose(0,2,3,1)
        result=dict(state=state,image=dict(base_0_rgb=fixed,left_wrist_0_rgb=wrist,
            right_wrist_0_rgb=np.zeros_like(fixed)),image_mask=dict(base_0_rgb=np.True_,
            left_wrist_0_rgb=np.True_,right_wrist_0_rgb=np.False_),prompt=TASK)
        if "actions" in data:
            a=np.asarray(data["actions"],np.float32)
            if a.ndim!=2 or a.shape[-1]!=5 or not np.isfinite(a).all():raise ValueError("Expected finite Hx5 native actions")
            result["actions"]=a
        return result


@dataclasses.dataclass(frozen=True)
class CheckedNativeTokenize:
    tokenizer: object
    def __call__(self,data):
        from openpi.transforms import TokenizePrompt
        result=TokenizePrompt(self.tokenizer,discrete_state_input=True)(data)
        mask=np.asarray(result["tokenized_prompt_mask"])
        if mask.all():raise ValueError("Pi05 public-state tokens fill the limit; increase limit and verify no truncation")
        return result


@dataclasses.dataclass(frozen=True)
class PadActionsAfterStateTokenization:
    """Pi05 carries state in tokens; preserve native 32D action architecture.

    All 96 public values must already have been tokenized.  The unused continuous
    state placeholder follows native model io_spec, never a state truncation.
    """
    action_dim:int=32
    def __call__(self,data):
        if "tokenized_prompt" not in data:raise ValueError("Tokenize full public state before padding actions")
        data=dict(data);data["state"]=np.zeros(self.action_dim,np.float32)
        if "actions" in data:
            a=data["actions"]
            data["actions"]=np.pad(a,[(0,0),(0,self.action_dim-a.shape[-1])])
        return data


def model_transforms(model_config):
    from openpi import transforms as tr
    from openpi.models.tokenizer import PaligemmaTokenizer
    if not model_config.pi05 or not model_config.discrete_state_input or model_config.action_dim!=32:
        raise ValueError("Require native discrete-state Pi05 with its 32D padded action representation")
    return tr.Group(inputs=[tr.InjectDefaultPrompt(TASK),tr.ResizeImages(224,224),
        CheckedNativeTokenize(PaligemmaTokenizer(model_config.max_token_len)),
        PadActionsAfterStateTokenization(32)])
