"""Stable log-space likelihood for the existing RGB any-finger contact cue.

This preserves the intended Bernoulli union likelihood. It removes the old
floating-point cancellation and probability clamp that erase positive-label
gradients for strongly negative contact logits. No label, weight, neural
module, physical rule or planner action is added by this helper.
"""
import hashlib
import importlib
from pathlib import Path

import torch
from torch.nn import functional as F


def visual_attachment_bag_loss(logits, target, mask):
    from joint_losses import masked_mean
    left, right = logits[:, 0, 0], logits[:, 1, 0]
    # P(any)=P(left)+P(not left)*P(right), evaluated without ever forming
    # 1-prod(sigmoid(-logit)) or clamping the resulting probability.
    log_left = F.logsigmoid(left)
    log_right = F.logsigmoid(right)
    log_no_left = F.logsigmoid(-left)
    log_no_right = F.logsigmoid(-right)
    log_any = torch.logaddexp(log_left, log_no_left+log_right)
    log_neither = log_no_left+log_no_right
    y = target[:, 0, 0].to(log_any)
    loss = -(y*log_any+(1-y)*log_neither)
    return masked_mean(loss, mask[:, 0, 0])[0]


def install():
    losses = importlib.import_module('joint_losses')
    objective = importlib.import_module('joint_objective')
    original = losses.visual_attachment_bag_loss
    # Both the defining module and the existing imported-by-value caller must
    # reference this same function. No running immutable package is modified.
    losses.visual_attachment_bag_loss = visual_attachment_bag_loss
    if objective.visual_attachment_bag_loss is original or objective.visual_attachment_bag_loss is visual_attachment_bag_loss:
        objective.visual_attachment_bag_loss = visual_attachment_bag_loss
    else:
        raise RuntimeError('Unexpected visual-attachment objective alias')
    return dict(schema='stable-RGB-any-finger-likelihood-v1',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        patched_callers=['joint_losses.visual_attachment_bag_loss', 'joint_objective.visual_attachment_bag_loss'],
        intended_probability_likelihood_unchanged=True,
        removes_probability_clamp_zero_gradient=True, changes_neural_architecture=False,
        changes_data_or_supervision=False, requires_explicit_matched_training_admission=True)
