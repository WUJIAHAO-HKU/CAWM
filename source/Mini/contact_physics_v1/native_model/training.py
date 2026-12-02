"""Bounded native RGB sequence fitting and QAT; no simulator-truth targets.

Run with ``python -m Mini.contact_physics_v1.native_model.training --help``.
This entry never generates demonstrations, invents data, or promotes a checkpoint
to scene/camera/control qualification. Those require separate measured audits.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict,fields,is_dataclass,replace
import json
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .contracts import NativeCubeModelConfig, PublicObservation
from .data import NativeEpisodeDataset, sha256_file
from .model import NativeCubeQAWMContact, _keypoint_pixels
from .quantization import prepare_qat, freeze_observers, QuantizationSpec


def public_at(batch: dict, time_index: int, device):
    return PublicObservation.from_dict({k: v[:, time_index].to(device) for k, v in batch.items()},
                                      batch["rgb"].shape[-1])


def project_points(points, intrinsic, camera_to_world):
    """points [B,H,3], camera matrices [B,H,V,...] -> pixels/depth."""
    rotation = camera_to_world[..., :3, :3]
    translation = camera_to_world[..., :3, 3]
    local = torch.einsum("bhvji,bhvj->bhvi", rotation, points[:, :, None] - translation)
    homogeneous = torch.einsum("bhvij,bhvj->bhvi", intrinsic, local)
    pixels = homogeneous[..., :2] / homogeneous[..., 2:3].clamp_min(1e-8)
    return pixels, local[..., 2]


def masked_mean(value, mask):
    mask = mask.to(value.dtype)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def _select_batch(value,index):
    if isinstance(value,torch.Tensor):return value[index]
    if is_dataclass(value):
        return replace(value,**{field.name:_select_batch(getattr(value,field.name),index) for field in fields(value)})
    return value


def visible_keypoint_loss(model, observations, labels, device):
    if "keypoints_xy_px" not in labels:
        return None
    rgb = observations["rgb"].to(device)
    batch, length = rgb.shape[:2]
    _, heatmap = model.vision(rgb.flatten(0, 1))
    pixel, _ = _keypoint_pixels(heatmap, model.cfg.image_size)
    pixel = pixel.reshape(batch, length, 2, 2, 2)
    target = labels["keypoints_xy_px"].to(device)
    mask = labels["keypoints_visible"].to(device)
    # Coordinate MSE alone admits broad/multimodal heatmaps with a correct mean.
    # Add visible RGB Gaussian heatmap supervision; confidence still needs a
    # separate geometric/calibration audit, regardless of heatmap sharpness.
    height, width = heatmap.shape[-2:]
    ys = (torch.arange(height,device=device,dtype=heatmap.dtype)+0.5)*(model.cfg.image_size/height)
    xs = (torch.arange(width,device=device,dtype=heatmap.dtype)+0.5)*(model.cfg.image_size/width)
    yy,xx = torch.meshgrid(ys,xs,indexing="ij")
    flat_target = target.flatten(0,1)
    squared = ((xx-flat_target[...,0,None,None])/(model.cfg.image_size/width)).square()
    squared = squared + ((yy-flat_target[...,1,None,None])/(model.cfg.image_size/height)).square()
    distribution = (-0.5*squared).flatten(-2).softmax(-1)
    ce = -(distribution*heatmap.flatten(-2).log_softmax(-1)).sum(-1).reshape_as(mask)
    coordinate = ((pixel-target)/model.cfg.image_size).square().sum(-1)
    loss = masked_mean(coordinate + 0.05*ce,mask)
    error = (pixel-target).norm(dim=-1)
    return loss,(error*mask).sum().detach(),mask.sum().detach()


def sequence_loss(model, batch, *, burn_in, horizon, device, mode="hybrid",
                  stage="world", teacher=None, qat_variant="ordinary", ranking_weight=0.05):
    observations, labels = batch["observations"], batch["labels"]
    components = {}
    pixel_result = visible_keypoint_loss(model, observations, labels, device)
    pixel_loss = None if pixel_result is None else pixel_result[0]
    if pixel_result is not None:
        components["visible_keypoint"] = pixel_loss
        components["metric/visible_pixel_l2_sum"] = pixel_result[1]
        components["metric/visible_point_count"] = pixel_result[2]
    if stage == "perception":
        if pixel_loss is None or not labels["keypoints_visible"].sum():
            raise ValueError("Perception fitting requires real, visible RGB keypoint annotations")
        return pixel_loss, components

    belief = None
    for index in range(burn_in + 1):
        belief = model.observe(public_at(observations, index, device), belief)
    valid=((belief.object_confidence>=model.cfg.geometry_confidence_gate)
        &(belief.goal_confidence>=model.cfg.geometry_confidence_gate)).all(-1)
    components['metric/world_window_count']=valid.new_tensor(valid.numel(),dtype=torch.float32)
    components['metric/world_valid_window_count']=valid.sum().float()
    if not bool(valid.any()):
        # Missing geometry is not a physical state. Continue only the permitted
        # visible-RGB warmup; it must not count as a dynamics optimizer update.
        if pixel_loss is None:
            raise ValueError('No valid world-model windows or visible perception supervision')
        return pixel_loss,components
    if not bool(valid.all()):
        keep=valid.nonzero(as_tuple=False).flatten()
        belief=_select_batch(belief,keep)
        observations={key:value[keep.cpu()] for key,value in observations.items()}
        labels={key:value[keep.cpu()] for key,value in labels.items()}
        batch={**batch,'actions':batch['actions'][keep.cpu()],'rewards':batch['rewards'][keep.cpu()]}
    actions = batch["actions"][:, burn_in:burn_in+horizon].to(device)
    prediction = model.imagine(belief, actions, mode=mode)
    reward = batch["rewards"][:, burn_in:burn_in+horizon].to(device)
    components["reward"] = F.smooth_l1_loss(prediction.reward, reward)
    components["metric/reward_absolute_error_sum"] = (prediction.reward-reward).abs().sum().detach()
    components["metric/reward_count"] = torch.tensor(reward.numel(),device=device)

    if "keypoints_xy_px" in labels:
        target = labels["keypoints_xy_px"][:, burn_in+1:burn_in+horizon+1, :, 0].to(device)
        mask = labels["keypoints_visible"][:, burn_in+1:burn_in+horizon+1, :, 0].to(device)
        K = observations["intrinsic"][:, burn_in+1:burn_in+horizon+1].to(device)
        T = observations["camera_to_world"][:, burn_in+1:burn_in+horizon+1].to(device)
        pixel, depth = project_points(prediction.object_position_m, K, T)
        # Keep visible targets in the denominator even when the prediction is behind the camera.
        normalized = (pixel - target) / model.cfg.image_size
        reprojection = normalized.square().sum(-1).clamp_max(100)
        depth_penalty = (-depth / model.cfg.position_scale_m).clamp_min(0).square()
        components["visible_motion_reprojection"] = masked_mean(reprojection + depth_penalty, mask)
        components["metric/motion_pixel_l2_sum"] = ((pixel-target).norm(dim=-1)*mask).sum().detach()
        components["metric/motion_point_count"] = mask.sum().detach()
        components["metric/motion_behind_camera_count"] = ((depth<=0)*mask).sum().detach()
    if "event_targets" in labels:
        target = labels["event_targets"][:, burn_in:burn_in+horizon].to(device)
        mask = labels["event_visible"][:, burn_in:burn_in+horizon].to(device)
        bce = F.binary_cross_entropy(prediction.event_probability.clamp(1e-6,1-1e-6), target, reduction="none")
        components["visible_event"] = masked_mean(bce, mask)
        for event in range(3):
            visible = mask[...,event]>0.5
            actual = target[...,event]>0.5
            predicted = prediction.event_probability[...,event]>0.5
            for label,value in (("tp",actual&predicted),("fp",~actual&predicted),("fn",actual&~predicted)):
                components[f"metric/event_{label}_{event}"] = (value&visible).sum().detach()
            components[f"metric/event_count_{event}"] = visible.sum().detach()

    if "object_corners_px" in labels:
        from .model import project_cube_corners
        quaternion = getattr(prediction,"object_quaternion_wxyz",None)
        if quaternion is None:
            raise ValueError("RGB corner supervision requires the declared quaternion prediction interface")
        corner_losses,corner_errors,corner_counts = [],[],[]
        # Include the posterior orientation head and the imagined future poses.
        poses=[(belief.physical.object_position_m,belief.physical.object_quaternion_wxyz,burn_in)]
        poses.extend((prediction.object_position_m[:,k],quaternion[:,k],burn_in+k+1) for k in range(horizon))
        for position,q,index in poses:
            pixel,depth=project_cube_corners(position,q,observations["intrinsic"][:,index].to(device),
                observations["camera_to_world"][:,index].to(device),model.cfg.cube_half_side_m)
            target=labels["object_corners_px"][:,index].to(device)
            mask=labels["object_corners_visible"][:,index].to(device)
            squared=((pixel-target)/model.cfg.image_size).square().sum(-1).clamp_max(100)
            squared=squared+(-depth/model.cfg.position_scale_m).clamp_min(0).square()
            corner_losses.append(masked_mean(squared,mask))
            corner_errors.append(((pixel-target).norm(dim=-1)*mask).sum().detach())
            corner_counts.append(mask.sum().detach())
        components["visible_corner_reprojection"] = torch.stack(corner_losses).mean()
        components["metric/corner_pixel_l2_sum"] = torch.stack(corner_errors).sum()
        components["metric/corner_count"] = torch.stack(corner_counts).sum()

    # Future RGB is used only for detached training targets, never inside imagine().
    with torch.no_grad():
        posterior = belief
        for index in range(burn_in+1, burn_in+horizon+1):
            posterior = model.observe(public_at(observations,index,device), posterior)
    components["belief_consistency"] = 0.1 * F.mse_loss(prediction.final_belief.hidden, posterior.hidden.detach())
    normalized_impulse = prediction.residual_impulse / max(model.cfg.mass_kg * model.cfg.residual_delta_v_cap_m_s,1e-20)
    components["residual_regularization"] = 1e-4 * normalized_impulse.square().mean()

    if teacher is not None and qat_variant == "contact":
        with torch.no_grad():
            teacher_belief = None
            for index in range(burn_in+1):
                teacher_belief = teacher.observe(public_at(observations,index,device), teacher_belief)
            teacher_prediction = teacher.imagine(teacher_belief,actions,mode=mode)
        components["qat_event_distillation"] = 0.2 * F.binary_cross_entropy(
            prediction.event_probability.clamp(1e-6,1-1e-6), teacher_prediction.event_probability.detach())
        components["qat_motion_distillation"] = 0.1 * F.smooth_l1_loss(
            prediction.object_position_m/model.cfg.position_scale_m,
            teacher_prediction.object_position_m.detach()/model.cfg.position_scale_m)
        if ranking_weight:
            candidates = 4
            bank = (actions[:,None].expand(-1,candidates,-1,-1) +
                    torch.randn(actions.shape[0],candidates,horizon,5,device=device)*0.12).clamp(-1,1)
            bank[:,0] = actions
            flat_bank = bank.flatten(0,1)
            with torch.no_grad():
                t = teacher.imagine(teacher_belief.repeat_interleave(candidates),flat_bank,mode=mode)
                teacher_scores = t.reward.sum((1,2)).reshape(-1,candidates)
                teacher_distribution = teacher_scores.softmax(-1)
            student = model.imagine(belief.repeat_interleave(candidates),flat_bank,mode=mode)
            student_scores = student.reward.sum((1,2)).reshape(-1,candidates)
            components["qat_candidate_ranking"] = ranking_weight * F.kl_div(
                student_scores.log_softmax(-1),teacher_distribution,reduction="batchmean")
    total = sum(value for name,value in components.items() if not name.startswith("metric/"))
    return total, components


@torch.no_grad()
def evaluate(model, loader, *, burn_in, horizon, device, mode, stage, max_batches=32):
    model.eval()
    totals, component_counts, count = {}, {}, 0
    for batch in loader:
        _, components = sequence_loss(model,batch,burn_in=burn_in,horizon=horizon,device=device,mode=mode,stage=stage)
        for name,value in components.items():
            totals[name] = totals.get(name,0.0) + float(value)
            component_counts[name]=component_counts.get(name,0)+1
        count += 1
        if count >= max_batches:
            break
    if not count:
        raise ValueError("Empty prediction holdout")
    result = {name:value/component_counts[name] for name,value in totals.items() if not name.startswith("metric/")}
    if "metric/visible_point_count" in totals:
        visible = totals["metric/visible_point_count"]
        result["visible_point_count"] = visible
        result["visible_pixel_mean_l2_px"] = totals["metric/visible_pixel_l2_sum"]/max(visible,1)
    if "metric/motion_point_count" in totals:
        visible = totals["metric/motion_point_count"]
        result["motion_visible_point_count"] = visible
        result["motion_visible_mean_l2_px"] = totals["metric/motion_pixel_l2_sum"]/max(visible,1)
        result["motion_behind_camera_count"] = totals["metric/motion_behind_camera_count"]
    if "metric/reward_count" in totals:
        result["reward_mae"] = totals["metric/reward_absolute_error_sum"]/max(totals["metric/reward_count"],1)
    if "metric/corner_count" in totals:
        result["corner_visible_count"] = totals["metric/corner_count"]
        result["corner_visible_mean_l2_px"] = totals["metric/corner_pixel_l2_sum"]/max(totals["metric/corner_count"],1)
    if 'metric/world_window_count' in totals:
        result['world_window_count']=totals['metric/world_window_count']
        result['world_valid_window_count']=totals['metric/world_valid_window_count']
        result['world_geometry_coverage']=totals['metric/world_valid_window_count']/max(totals['metric/world_window_count'],1)
        result['world_metrics_scope']='conditional on valid public geometry; missing geometry is reported in coverage'
    for event,name in enumerate(["support","slip","visible_separation"]):
        if f"metric/event_count_{event}" not in totals:
            continue
        tp,fp,fn=(totals[f"metric/event_{key}_{event}"] for key in ["tp","fp","fn"])
        result[f"{name}_visible_label_count"] = totals[f"metric/event_count_{event}"]
        result[f"{name}_precision"] = tp/(tp+fp) if tp+fp else None
        result[f"{name}_recall"] = tp/(tp+fn) if tp+fn else None
        result[f"{name}_f1"] = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None
    return result


def _qualification(path: Path, stage):
    document = json.loads(path.read_text())
    if document.get("training_authorized") is not True:
        raise RuntimeError("Training protocol does not contain the user's current authorization")
    if document.get("target_marker_camera_qualified") is not True:
        raise RuntimeError("Camera/target qualification is required before fitting")
    if stage == "world" and document.get("scene_physics_qualified") is not True:
        raise RuntimeError("World-model fitting requires qualified scene physics")
    # No checkpoint flags are promoted here, even when the audit is valid.
    return document


def restore_checkpoint_model(saved):
    """Reconstruct the exact declared float/QAT structure before state loading."""
    cfg=NativeCubeModelConfig(**saved["config"])
    model=NativeCubeQAWMContact(cfg)
    metadata=saved.get("fit_report",{}).get("quantization")
    if metadata:
        if metadata.get("arithmetic") != "fake_quant_float":
            raise ValueError("Only a declared float/QAT training checkpoint can be restored here")
        if (metadata.get('quant_min'),metadata.get('quant_max'))!=(-128,127):
            raise ValueError('QAT checkpoint must declare the supported full-range INT8 numerics; legacy ranges cannot be silently changed')
        spec=QuantizationSpec(prefixes=tuple(metadata["prefixes"]),weight_bits=metadata["weight_bits"],
                              activation_bits=metadata["activation_bits"],weight_axis=metadata["weight_axis"],
                              quant_min=metadata['quant_min'],quant_max=metadata['quant_max'])
        model=prepare_qat(model,spec)
    model.load_state_dict(saved["state_dict"])
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--protocol",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--seed",type=int,default=2026102901)
    parser.add_argument("--keypoint-kernel-size",type=int,choices=[1,5],default=1)
    parser.add_argument("--max-steps",type=int,default=1000)
    parser.add_argument("--max-seconds",type=float,default=3600)
    parser.add_argument("--batch-size",type=int,default=2)
    parser.add_argument("--burn-in",type=int,default=3)
    parser.add_argument("--horizon",type=int,default=10)
    parser.add_argument("--learning-rate",type=float,default=1e-4)
    parser.add_argument("--mode",choices=["hybrid","residual_off","physics_only","learned_transition"],default="hybrid")
    parser.add_argument("--stage",choices=["perception","world"],default="world")
    parser.add_argument("--qat",choices=["none","ordinary","contact"],default="none")
    parser.add_argument("--observer-freeze-step",type=int,default=100)
    parser.add_argument("--ranking-weight",type=float,default=0.05)
    args = parser.parse_args(argv)
    if args.max_steps < 1 or args.max_seconds <= 0:
        raise ValueError("Training must have positive, bounded steps and time")
    if args.qat != "none" and args.checkpoint is None:
        raise ValueError("QAT requires a frozen trained float checkpoint")
    protocol = _qualification(args.protocol,args.stage)
    random.seed(args.seed);torch.manual_seed(args.seed)
    saved = torch.load(args.checkpoint,map_location="cpu",weights_only=True) if args.checkpoint else None
    model = restore_checkpoint_model(saved) if saved else NativeCubeQAWMContact(
        NativeCubeModelConfig(keypoint_kernel_size=args.keypoint_kernel_size))
    cfg = model.cfg
    teacher = None
    if args.qat != "none":
        if int(model.world_optimizer_steps) == 0:
            raise ValueError("An initialization checkpoint is not a QAT teacher")
        if saved.get("fit_report",{}).get("stage") != "world" or saved.get("fit_report",{}).get("quantization"):
            raise ValueError("QAT requires a trained floating world-model teacher, not a perception-only or QAT checkpoint")
        import copy
        teacher = copy.deepcopy(model).eval().to(args.device)
        for parameter in teacher.parameters():parameter.requires_grad_(False)
        model = prepare_qat(model)
    model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(),lr=args.learning_rate)
    train = NativeEpisodeDataset(args.manifest,"train",horizon=args.horizon,burn_in=args.burn_in,image_size=cfg.image_size)
    loaders = {h:DataLoader(NativeEpisodeDataset(args.manifest,"prediction_holdout",horizon=h,burn_in=args.burn_in,image_size=cfg.image_size),batch_size=args.batch_size)
               for h in [1,5,10]}
    loader = DataLoader(train,batch_size=args.batch_size,shuffle=False,num_workers=0)
    args.output.mkdir(parents=True,exist_ok=False)
    record = {"schema":"qawm-native-fit-v1","seed":args.seed,"stage":args.stage,"mode":args.mode,"qat":args.qat,
              "manifest_sha256":sha256_file(args.manifest),"protocol_sha256":sha256_file(args.protocol),
              "max_steps":args.max_steps,"max_seconds":args.max_seconds,"horizon":args.horizon,
              "burn_in":args.burn_in,"batch_size":args.batch_size,"learning_rate":args.learning_rate,
              "torch":str(torch.__version__),"device":args.device,"qualified_for_control":False,
              "quantization":getattr(model,"_qat_metadata",None)}
    (args.output/"fit_manifest.json").write_text(json.dumps(record,indent=2))
    start, actual, stopped = time.monotonic(), 0, False
    actual_world=actual_perception=0
    updated_parameters={}
    with (args.output/"training.jsonl").open("w") as log:
        while actual < args.max_steps and not stopped:
            for batch in loader:
                if actual >= args.max_steps or time.monotonic()-start >= args.max_seconds:
                    stopped = True;break
                model.train()
                if args.qat != "none" and actual >= args.observer_freeze_step:freeze_observers(model)
                optimizer.zero_grad(set_to_none=True)
                loss, components = sequence_loss(model,batch,burn_in=args.burn_in,horizon=args.horizon,
                    device=args.device,mode=args.mode,stage=args.stage,teacher=teacher,
                    qat_variant=args.qat,ranking_weight=args.ranking_weight)
                if not torch.isfinite(loss):raise FloatingPointError("Nonfinite training loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
                for name,parameter in model.named_parameters():
                    if name not in updated_parameters and parameter.grad is not None and bool(parameter.grad.detach().ne(0).any()):
                        updated_parameters[name]=parameter.numel()
                optimizer.step();model.optimizer_steps.add_(1);actual += 1
                if args.stage=='world' and float(components.get('metric/world_valid_window_count',0))>0:
                    model.world_optimizer_steps.add_(1);actual_world+=1
                else:
                    model.perception_optimizer_steps.add_(1);actual_perception+=1
                log.write(json.dumps({"actual_updates_this_run":actual,"total_optimizer_steps":int(model.optimizer_steps),
                    "actual_world_updates_this_run":actual_world,"actual_perception_updates_this_run":actual_perception,
                    "elapsed_s":time.monotonic()-start,"loss":float(loss.detach()),
                    **{k:float(v.detach()) for k,v in components.items()}})+"\n");log.flush()
    metrics = {str(h):evaluate(model,l,burn_in=args.burn_in,horizon=h,device=args.device,mode=args.mode,stage=args.stage)
               for h,l in loaders.items()}
    record.update(actual_optimizer_updates=actual,total_optimizer_steps=int(model.optimizer_steps),elapsed_s=time.monotonic()-start,
                  actual_world_optimizer_updates=actual_world,actual_perception_optimizer_updates=actual_perception,
                  updated_parameter_names=list(updated_parameters),updated_parameter_count=sum(updated_parameters.values()),
                  updated_parameter_definition='union of parameters observed with a nonzero gradient during this run; not executed FLOPs or pruning',
                  prediction_holdout=metrics,qualified_for_control=False)
    (args.output/"fit_report.json").write_text(json.dumps(record,indent=2))
    torch.save({"config":asdict(cfg),"state_dict":model.cpu().state_dict(),"fit_report":record},args.output/"checkpoint.pt")
    print(json.dumps(record,indent=2))


if __name__ == "__main__":
    main()
