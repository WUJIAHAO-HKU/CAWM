"""Guarded FP32 MPPI entry point for the native cube model.

The gate deliberately blocks untrained or physically unqualified execution.
Candidate optimization is present for later qualified experiments; no selector.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from .model import Belief, NativeCubeQAWMContact

@dataclass
class PlanResult:
    first_action: torch.Tensor
    sequence: torch.Tensor
    predicted_return: torch.Tensor
    candidates: int
    horizon: int
    iterations: int

class GuardedMPPI:
    def __init__(self,model: NativeCubeQAWMContact,noise_std=0.35,temperature=1.0,mode="hybrid"):
        self.model=model
        self.noise_std=float(noise_std)
        self.temperature=float(temperature)
        if mode not in ("hybrid","residual_off","physics_only","learned_transition"):
            raise ValueError("Unknown dynamics comparison mode")
        self.mode=mode
        self._warm_sequence=None
        if self.noise_std<=0 or self.temperature<=0:
            raise ValueError("MPPI noise and temperature must be positive")

    def reset(self):
        """Call at every environment/episode reset, including evaluation."""
        self._warm_sequence=None

    def _assert_ready(self,belief: Belief):
        if int(self.model.optimizer_steps.item())==0:
            raise RuntimeError("Untrained model: optimizer_steps=0; planning blocked")
        world_updates=getattr(self.model,"world_optimizer_steps",None)
        if world_updates is None or int(world_updates.item())==0:
            raise RuntimeError("World dynamics untrained: world_optimizer_steps=0; perception updates do not qualify planning")
        if not bool(self.model.scene_qualified.item()):
            raise RuntimeError("Native cube contact scene not physically qualified")
        if not bool(self.model.target_marker_qualified.item()):
            raise RuntimeError("Target marker/camera calibration not visually qualified")
        if hasattr(self.model,"orientation_qualified") and not bool(self.model.orientation_qualified.item()):
            raise RuntimeError("RGB object orientation not visually qualified")
        gate=self.model.cfg.geometry_confidence_gate
        confidence=torch.cat((belief.object_confidence,belief.goal_confidence),-1)
        if not torch.isfinite(confidence).all() or (confidence<gate).any():
            raise RuntimeError("RGB object/target geometry confidence below gate")
        if self.model.training:
            raise RuntimeError("Call eval() before deployment planning")

    @torch.no_grad()
    def plan(self,belief: Belief,generator: torch.Generator | None=None):
        self._assert_ready(belief)
        if belief.hidden.shape[0]!=1:
            raise ValueError("First version MPPI supports one closed-loop scene")
        c=self.model.cfg
        if self._warm_sequence is not None and self._warm_sequence.shape==(c.planning_horizon,5):
            old=self._warm_sequence.to(device=belief.hidden.device,dtype=belief.hidden.dtype)
            mean=torch.cat((old[1:],torch.zeros_like(old[:1])),0)
        else:
            mean=torch.zeros(c.planning_horizon,5,device=belief.hidden.device,dtype=belief.hidden.dtype)
        for _ in range(c.planning_iterations):
            noise=torch.randn(c.planning_candidates,c.planning_horizon,5,
                              generator=generator,device=mean.device,dtype=mean.dtype)*self.noise_std
            proposals=(mean[None]+noise).clamp(-1,1)
            proposals[0]=mean
            pred=self.model.imagine(belief.repeat_interleave(c.planning_candidates),proposals,mode=self.mode)
            # Value and uncertainty penalties remain disabled until calibrated.
            score=pred.reward.squeeze(-1).sum(1)
            if not torch.isfinite(score).all():
                raise RuntimeError("World-model candidate scores are not finite")
            weights=torch.softmax((score-score.max())/self.temperature,0)
            mean=(weights[:,None,None]*proposals).sum(0)
        # The MPPI weighted mean need not be one of the sampled candidates.
        # Report the prediction for the sequence that is actually returned.
        returned=self.model.imagine(belief,mean[None],mode=self.mode)
        predicted_return=returned.reward.squeeze(-1).sum(1).squeeze(0)
        if not torch.isfinite(predicted_return):
            raise RuntimeError("Returned-sequence score is not finite")
        self._warm_sequence=mean.detach().clone()
        return PlanResult(mean[0].clone(),mean,predicted_return,c.planning_candidates,
                          c.planning_horizon,c.planning_iterations)

