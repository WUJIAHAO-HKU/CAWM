"""Instantiate preserved author implementations; only embodiment I/O is adapted."""
from __future__ import annotations
import os
import sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .adapter import STATE_DIM,shape_meta


def make_act(source,*,device="cpu",horizon=100):
    source=Path(source).resolve()
    if not (source/"detr/models/detr_vae.py").is_file():
        raise ValueError("Require the preserved ACT author source, not a replacement policy")
    sys.path.insert(0,str(source))
    sys.path.insert(0,str(source/"detr"))
    from detr.main import get_args_parser
    from detr.models import build_ACT_model
    from policy import ACTPolicy
    args=get_args_parser().parse_args(['--ckpt_dir','unused','--policy_class','ACT',
                                      '--task_name','NativeCube','--seed','0','--num_epochs','1'])
    options=dict(lr=1e-5,lr_backbone=1e-5,weight_decay=1e-4,backbone="resnet18",
        num_queries=horizon,hidden_dim=512,dim_feedforward=3200,enc_layers=4,
        dec_layers=7,nheads=8,camera_names=["fixed_detail","wrist"],kl_weight=10)
    for key,value in options.items():setattr(args,key,value)

    class NativeCubeACT(ACTPolicy):
        def __init__(self):
            nn.Module.__init__(self)
            self.model=build_ACT_model(args)
            d=args.hidden_dim
            # Native CVAE/DETR/ResNet remain intact; reset embodiment projections.
            self.model.input_proj_robot_state=nn.Linear(STATE_DIM,d)
            self.model.encoder_joint_proj=nn.Linear(STATE_DIM,d)
            self.model.encoder_action_proj=nn.Linear(5,d)
            self.model.action_head=nn.Linear(d,5)
            self.kl_weight=args.kl_weight
            self.to(device)
            groups=[dict(params=[p for n,p in self.model.named_parameters() if 'backbone' not in n and p.requires_grad]),
                    dict(params=[p for n,p in self.model.named_parameters() if 'backbone' in n and p.requires_grad],lr=args.lr_backbone)]
            self.optimizer=torch.optim.AdamW(groups,lr=args.lr,weight_decay=args.weight_decay)

    return NativeCubeACT(),dict(family="ACT",implementation="author DETRVAE/CVAE + shared ResNet18",
        source=str(source),source_commit="742c753c0d4a5d87076c8f69e5628c79a8cc5488",
        embodiment_changes=["two RGB cameras","96D public state projections","5D action projections"],
        image_size=512,policy=options,task1_trained_checkpoint_loaded=False)


def make_dp(source,statistics,*,device="cpu"):
    source=Path(source).resolve()
    if not (source/"diffusion_policy/policy/diffusion_unet_image_policy.py").is_file():
        raise ValueError("Require the preserved native Diffusion Policy repository")
    sys.path.insert(0,str(source))
    from diffusion_policy.policy.diffusion_unet_image_policy import DiffusionUnetImagePolicy
    from diffusion_policy.model.vision.multi_image_obs_encoder import MultiImageObsEncoder
    from diffusion_policy.model.vision.model_getter import get_resnet
    from diffusion_policy.model.common.normalizer import LinearNormalizer
    from diffusion_policy.common.normalize_util import (
        get_range_normalizer_from_stat,get_identity_normalizer_from_stat,get_image_range_normalizer)
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
    meta=shape_meta()
    encoder=MultiImageObsEncoder(meta,get_resnet("resnet18",weights=None),
        crop_shape=None,random_crop=False,use_group_norm=True,share_rgb_model=False,imagenet_norm=True)
    policy=DiffusionUnetImagePolicy(meta,DDPMScheduler(num_train_timesteps=100,beta_start=.0001,
        beta_end=.02,beta_schedule="squaredcos_cap_v2",variance_type="fixed_small",clip_sample=True,
        prediction_type="epsilon"),encoder,horizon=16,n_action_steps=8,n_obs_steps=2,
        num_inference_steps=100,obs_as_global_cond=True,diffusion_step_embed_dim=128,
        down_dims=[512,1024,2048],kernel_size=5,n_groups=8,cond_predict_scale=True)
    as_arrays=lambda d:{k:np.asarray(d[k],np.float32) for k in ("min","max","mean","std")}
    norm=LinearNormalizer()
    norm["qpos"]=get_range_normalizer_from_stat(as_arrays(statistics["state"]))
    norm["action"]=get_identity_normalizer_from_stat(as_arrays(statistics["action"]))
    for key in ("fixed_rgb","wrist_rgb"):norm[key]=get_image_range_normalizer()
    policy.set_normalizer(norm);policy.to(device)
    return policy,dict(family="Diffusion Policy",implementation="native DiffusionUnetImagePolicy / DDPM / MultiImageObsEncoder",
        source=str(source),horizon=16,observation_steps=2,execution_steps=8,denoising_steps=100,
        image_size=512,crop=None,cameras=["fixed_rgb","wrist_rgb"],state_dim=STATE_DIM,action_dim=5,
        vision_initialization="ResNet18 weights=None",EMA=True,task1_trained_checkpoint_loaded=False)
