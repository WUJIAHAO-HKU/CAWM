"""Bounded genuine ACT/DP fitting; no admissible demonstrations means no training."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time
import torch
from torch.utils.data import DataLoader,Subset
from .data import SuccessfulEpisodes
from .native_policies import make_act,make_dp


def write(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2));os.replace(temp,path)


def save_checkpoint(path,value):
    path=Path(path);temp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,temp)
    os.replace(temp,path)


def train(args):
    if min(args.steps,args.max_seconds,args.batch_size,args.validate_every)<1:
        raise ValueError("Positive bounded training/validation budgets required")
    if args.validation_split in ("train","test"):
        raise ValueError("Use a separately held-out prediction/validation split")
    if args.validation_max_examples<0:raise ValueError("Nonnegative validation subset size required")
    # Dataset admission precedes model construction/GPU allocation.
    horizon=100 if args.family=="act" else 16
    train_data=SuccessfulEpisodes(args.manifest,"train",family=args.family,horizon=horizon)
    validation=SuccessfulEpisodes(args.manifest,args.validation_split,family=args.family,horizon=horizon)
    stats=train_data.fit_statistics()
    if Path(args.output).exists():raise ValueError("Use a new immutable output directory")
    output=Path(args.output);output.mkdir(parents=True)
    lease=None
    if args.device.startswith("cuda"):
        import fcntl
        if not args.lease_file:raise ValueError("CUDA training requires the scheduler's shared GPU lease path")
        lease=open(args.lease_file,"a+");fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        visible=os.environ.get("CUDA_VISIBLE_DEVICES","")
        if not visible or "," in visible:raise ValueError("This independent baseline fit requires one explicitly assigned GPU")
        check=subprocess.run(["nvidia-smi","-i",visible,"--query-compute-apps=pid","--format=csv,noheader"],capture_output=True,text=True,check=True)
        if any(line.strip().isdigit() for line in check.stdout.splitlines()):
            raise RuntimeError("Assigned GPU already has compute processes; no preemption")
    random.seed(args.seed);torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    if args.family=="act":
        policy,description=make_act(args.source,device=args.device)
        optimizer=policy.configure_optimizers();ema=None;ema_policy=None
    else:
        policy,description=make_dp(args.source,stats,device=args.device)
        optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4,betas=(.95,.999),weight_decay=1e-6)
        from diffusion_policy.model.diffusion.ema_model import EMAModel
        ema_policy=copy.deepcopy(policy)
        ema=EMAModel(ema_policy,update_after_step=0,inv_gamma=1.,power=.75,min_value=0.,max_value=.9999)
    mean=torch.tensor(stats["state"]["mean"],device=args.device)
    std=torch.tensor(stats["state"]["std"],device=args.device)
    amean=torch.tensor(stats["action"]["mean"],device=args.device)
    astd=torch.tensor(stats["action"]["std"],device=args.device)
    def move(x):
        if isinstance(x,dict):return {k:move(v) for k,v in x.items()}
        return x.to(args.device)
    def loss_for(batch,network):
        batch=move(batch)
        if args.family=="act":
            return network((batch["state"]-mean)/std,batch["rgb"].float()/255.,
                (batch["action"]-amean)/astd,batch["is_pad"])["loss"]
        return network.compute_loss(batch)
    generator=torch.Generator().manual_seed(args.seed)
    loader=DataLoader(train_data,batch_size=args.batch_size,shuffle=True,num_workers=0,generator=generator)
    validation_indices=None
    if args.validation_max_examples and len(validation)>args.validation_max_examples:
        validation_indices=torch.linspace(0,len(validation)-1,args.validation_max_examples).long().tolist()
    validation_view=Subset(validation,validation_indices) if validation_indices is not None else validation
    val_loader=DataLoader(validation_view,batch_size=args.batch_size,shuffle=False,num_workers=0)
    protocol=dict(schema="qawm-native-cube-baseline-fit-v1",family=args.family,seed=args.seed,
        requested_steps=args.steps,max_seconds=args.max_seconds,batch_size=args.batch_size,
        manifest_sha256=hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        validation_split=args.validation_split,train_episodes=len(train_data.entries),validation_episodes=len(validation.entries),
        validation_scope="all admitted held-out origins" if validation_indices is None else "fixed uniformly spaced pilot held-out origins",
        validation_origins=len(validation_view),validation_indices=validation_indices,
        train_action_origins=len(train_data),input_condition="dual_RGB512_public96_state_5D_action",
        package_parameters=sum(p.numel() for p in policy.parameters()),implementation=description,
        optimizer="native ACT AdamW / DP AdamW",precision="FP32",EMA=args.family=="dp",
        learning_rate_schedule="constant, declared Task-2 pilot recipe; not the frozen Task-1 1M-update cosine run",
        normalization=stats,source_dir=str(Path(args.source).resolve()),GPU=os.environ.get("CUDA_VISIBLE_DEVICES"),
        success_metadata_used_only_for_data_admission=True,simulator_evaluation_performed=False)
    write(output/"protocol.json",protocol)
    best=float("inf");updates=0;started=time.monotonic();iterator=iter(loader)
    try:
        while updates<args.steps and time.monotonic()-started<args.max_seconds:
            try:batch=next(iterator)
            except StopIteration:iterator=iter(loader);batch=next(iterator)
            policy.train();optimizer.zero_grad(set_to_none=True)
            loss=loss_for(batch,policy)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite native-policy loss")
            loss.backward()
            gradient_checks=[torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None]
            if not gradient_checks or not torch.stack(gradient_checks).all():
                raise RuntimeError("Nonfinite native-policy gradients")
            optimizer.step();updates+=1
            if ema is not None:ema.step(policy)
            record=dict(updates=updates,train_loss=float(loss.detach()),elapsed_seconds=time.monotonic()-started)
            if updates==1 or updates%args.validate_every==0 or updates==args.steps:
                rng=torch.random.get_rng_state()
                cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith("cuda") else None
                network=ema_policy if ema_policy is not None else policy;network.eval()
                torch.manual_seed(91827);total=0.;count=0
                validation_complete=True
                with torch.no_grad():
                    for b in val_loader:
                        if time.monotonic()-started>=args.max_seconds:
                            validation_complete=False;break
                        value=loss_for(b,network);n=len(b["action"]);total+=float(value)*n;count+=n
                torch.random.set_rng_state(rng)
                if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
                record["validation_complete"]=validation_complete
                record["validation_examples"]=count
                if validation_complete and count:record["validation_loss"]=total/count
                checkpoint=dict(model=policy.state_dict(),ema_model=None if ema_policy is None else ema_policy.state_dict(),
                    optimizer=optimizer.state_dict(),optimizer_steps=updates,protocol=protocol,
                    rng_cpu=torch.random.get_rng_state(),rng_cuda=cuda_rng)
                save_checkpoint(output/"latest.pt",checkpoint)
                if validation_complete and count and total/count<best:
                    best=total/count;save_checkpoint(output/"best.pt",checkpoint)
            with (output/"metrics.jsonl").open("a") as stream:stream.write(json.dumps(record)+"\n")
            write(output/"status.json",dict(phase="training",**record))
        write(output/"status.json",dict(phase="fit_complete" if updates==args.steps else "budget_ended",
            actual_optimizer_steps=updates,best_validation_loss=best if best<float("inf") else None,elapsed_seconds=time.monotonic()-started,
            simulator_evaluation_performed=False))
    except BaseException as exc:
        write(output/"status.json",dict(phase="failed",actual_optimizer_steps=updates,error=repr(exc)));raise
    finally:
        if lease is not None:lease.close()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--family",choices=["act","dp"],required=True)
    p.add_argument("--manifest",required=True);p.add_argument("--source",required=True)
    p.add_argument("--output",required=True);p.add_argument("--device",default="cuda:0")
    p.add_argument("--steps",type=int,required=True);p.add_argument("--max-seconds",type=int,required=True)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--batch-size",type=int,default=2)
    p.add_argument("--validation-split",default="prediction_holdout")
    p.add_argument("--validate-every",type=int,default=200);p.add_argument("--lease-file")
    p.add_argument("--validation-max-examples",type=int,default=128,
                   help="Fixed dispersed pilot subset; 0 evaluates the complete admitted held-out split")
    train(p.parse_args())


if __name__=="__main__":main()
