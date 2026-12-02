"""Versioned RGB/robot episode shards; simulator diagnostics are not training data."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .contracts import PublicObservation

SCHEMA = "qawm-native-rgb-episodes-v1"
ALLOWED_POLICIES = {"random_exploration", "human_visual_demo", "learned_policy"}
LABEL_FIELDS = {
    "keypoints_xy_px", "keypoints_visible", "event_targets", "event_visible",
    "object_corners_px", "object_corners_visible",
}
ALLOWED_TOP = {"observations", "actions", "rewards", "labels"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError("Episode shard must be an existing file below the dataset directory")
    return path


def validate_shard(raw: dict[str, Any], image_size: int) -> dict[str, Any]:
    if set(raw) - ALLOWED_TOP or not {"observations", "actions", "rewards"} <= set(raw):
        raise ValueError("Shard contains unsupported or missing fields; diagnostics must be isolated")
    obs = raw["observations"]
    if not isinstance(obs, dict) or "rgb" not in obs:
        raise ValueError("observations must contain the complete public observation contract")
    public = PublicObservation.from_dict(obs, image_size)
    length = public.rgb.shape[0]
    if length < 2:
        raise ValueError("An episode requires at least two real observations")
    actions, rewards = raw["actions"], raw["rewards"]
    if actions.shape != (length - 1, 5) or rewards.shape != (length - 1, 1):
        raise ValueError("actions/rewards must align with the T-1 transitions")
    if not actions.is_floating_point() or not rewards.is_floating_point():
        raise ValueError("Actions and rewards must be floating-point values")
    if not torch.isfinite(actions).all() or (actions.abs() > 1).any() or not torch.isfinite(rewards).all():
        raise ValueError("Invalid actions or environment scalar rewards")
    if not torch.allclose(public.previous_action[1:], actions, atol=1e-6, rtol=0):
        raise ValueError("Action-memory mismatch: next observation must record the actual executed action")
    labels = raw.get("labels", {})
    if set(labels) - LABEL_FIELDS:
        raise ValueError("Only image-visible annotations are accepted; privileged pose targets are forbidden")
    pairs = [
        ("keypoints_xy_px", "keypoints_visible", (length, 2, 2, 2), (length, 2, 2)),
        ("event_targets", "event_visible", (length - 1, 3), (length - 1, 3)),
        ("object_corners_px", "object_corners_visible", (length, 2, 8, 2), (length, 2, 8)),
    ]
    for value_name, mask_name, shape, mask_shape in pairs:
        if (value_name in labels) != (mask_name in labels):
            raise ValueError(f"{value_name} requires its visibility mask")
        if value_name not in labels:
            continue
        value, mask = labels[value_name], labels[mask_name]
        if value.shape != shape or mask.shape != mask_shape:
            raise ValueError(f"Wrong shape for {value_name}/{mask_name}")
        if not torch.isfinite(value).all() or not torch.isfinite(mask).all():
            raise ValueError("Annotations must be finite, including masked entries")
        if (mask < 0).any() or (mask > 1).any():
            raise ValueError("Visibility masks must lie in [0,1]")
        if value_name == "event_targets" and ((value < 0).any() or (value > 1).any()):
            raise ValueError("Visible event targets must lie in [0,1]")
    return raw


class NativeEpisodeDataset(Dataset):
    """Deterministic contiguous windows; reset groups cannot cross split boundaries.

    One shard contains T real observations, T-1 executed actions/rewards and optional
    human/image-derived visible annotations. Frame windows never cross episodes.
    """

    def __init__(self, manifest: str | Path, split: str, *, horizon: int = 10,
                 burn_in: int = 3, stride: int = 1, image_size: int = 512):
        self.path = Path(manifest).resolve()
        self.root = self.path.parent
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != SCHEMA:
            raise ValueError(f"Expected dataset schema {SCHEMA}")
        if self.manifest.get("information_condition") != "public_rgb_robot_calibrated_geometry":
            raise ValueError("Dataset must disclose the public input/declared calibration condition")
        if horizon < 1 or burn_in < 0 or stride < 1:
            raise ValueError("Invalid sequence lengths")
        self.horizon, self.burn_in, self.image_size = horizon, burn_in, image_size
        groups: dict[str, str] = {}
        ids: set[str] = set()
        self.entries, self.index = [], []
        for entry in self.manifest.get("episodes", []):
            episode_id, group, entry_split = entry["episode_id"], entry["reset_group"], entry["split"]
            if episode_id in ids:
                raise ValueError("Duplicate episode ID")
            ids.add(episode_id)
            if group in groups and groups[group] != entry_split:
                raise ValueError("Reset-group leakage across dataset splits")
            groups[group] = entry_split
            if entry["collection_policy"] not in ALLOWED_POLICIES:
                raise ValueError("Diagnostic/scripted-controller trajectories are not permitted training data")
            if entry_split != split:
                continue
            if entry.get("annotation_source") not in ("rgb_visible_annotation", "human_rgb_annotation", "none"):
                raise ValueError("Annotation source must disclose image-visible provenance")
            shard = _relative_file(self.root, entry["shard"])
            if sha256_file(shard) != entry["sha256"]:
                raise ValueError("Episode shard checksum mismatch")
            raw = validate_shard(torch.load(shard, map_location="cpu", weights_only=True), image_size)
            length = raw["observations"]["rgb"].shape[0]
            row = len(self.entries)
            self.entries.append((entry, shard))
            self.index.extend((row, start) for start in range(0, length - burn_in - horizon, stride))
        if not self.index:
            raise ValueError(f"No complete {burn_in}+{horizon} windows in split {split}; no synthetic fallback")
        self._cached_row, self._cached = None, None

    def __len__(self):
        return len(self.index)

    def __getitem__(self, item):
        row, start = self.index[item]
        if self._cached_row != row:
            self._cached = validate_shard(torch.load(self.entries[row][1], map_location="cpu", weights_only=True), self.image_size)
            self._cached_row = row
        raw = self._cached
        end = start + self.burn_in + self.horizon
        return {
            "observations": {k: v[start:end + 1] for k, v in raw["observations"].items()},
            "actions": raw["actions"][start:end],
            "rewards": raw["rewards"][start:end],
            "labels": {k: v[start:end if k.startswith("event_") else end + 1]
                       for k, v in raw.get("labels", {}).items()},
            "episode_id": self.entries[row][0]["episode_id"],
            "reset_group": self.entries[row][0]["reset_group"],
        }
