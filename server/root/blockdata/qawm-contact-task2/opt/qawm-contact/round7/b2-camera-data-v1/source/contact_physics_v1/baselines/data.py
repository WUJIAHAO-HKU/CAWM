"""BC admission for genuine Task-2 successful public-input demonstrations."""
from __future__ import annotations
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset
from ..native_model.data import SCHEMA,sha256_file,validate_shard,_relative_file
from ..native_model.contracts import NativeCubeModelConfig
from .adapter import encode_observation


class SuccessfulEpisodes(Dataset):
    """Reject random/scripted data and require separately hashed success evidence.

    Evidence is metadata for dataset admission, never policy input.  This reader
    verifies supplied evaluator records; it does not claim to re-simulate success.
    """
    def __init__(self,manifest,split,*,family="act",horizon=100,cfg=None):
        self.path=Path(manifest).resolve();self.root=self.path.parent
        self.manifest=json.loads(self.path.read_text())
        self.cfg=cfg or NativeCubeModelConfig()
        if self.manifest.get("schema")!=SCHEMA or self.manifest.get("information_condition")!="public_rgb_robot_calibrated_geometry":
            raise ValueError("Require the native public RGB/robot episode manifest")
        if family not in ("act","dp","pi05") or horizon<1:
            raise ValueError("Unknown native baseline family or horizon")
        self.family,self.horizon=family,horizon
        groups,ids={},set()
        self.entries=[];self.index=[]
        for e in self.manifest.get("episodes",[]):
            if e["episode_id"] in ids:raise ValueError("Duplicate episode ID")
            ids.add(e["episode_id"])
            if e["reset_group"] in groups and groups[e["reset_group"]]!=e["split"]:
                raise ValueError("Reset-group leakage across splits")
            groups[e["reset_group"]]=e["split"]
            if e["split"]!=split or e.get("imitation_eligible") is not True:continue
            if e.get("collection_policy") not in ("human_visual_demo","learned_policy"):
                raise ValueError("Random/scripted trajectories cannot be successful BC demonstrations")
            if e.get("source_policy_input_contract")!="public_rgb_robot_calibrated_geometry":
                raise ValueError("Demonstration source must declare its public input contract")
            proof=e.get("success_evidence",{})
            evidence_path=_relative_file(self.root,proof.get("path",""))
            if sha256_file(evidence_path)!=proof.get("sha256"):
                raise ValueError("Success-evidence checksum mismatch")
            evidence=json.loads(evidence_path.read_text())
            if (evidence.get("schema")!="qawm-cube-success-evidence-v1"
                or evidence.get("episode_id")!=e["episode_id"]
                or evidence.get("task")!="native_cube_pick_place"
                or not all(evidence.get(k) is True for k in ("task_success","tool_separated","post_withdrawal_stable"))
                or not evidence.get("evaluator_revision")
                or evidence.get("protocol_sha256")!=self.manifest.get("success_protocol_sha256")
                or not self.manifest.get("success_protocol_sha256")):
                raise ValueError("Require protocol-pinned stable post-withdrawal Task-2 success")
            shard=_relative_file(self.root,e["shard"])
            if sha256_file(shard)!=e["sha256"]:raise ValueError("Episode-shard checksum mismatch")
            raw=validate_shard(torch.load(shard,map_location="cpu",weights_only=True),self.cfg.image_size)
            row=len(self.entries);self.entries.append((e,shard))
            count=len(raw["actions"])
            # Native Pi05 flow loss has no ACT-style padded-action mask.
            # Admit only complete future chunks rather than training on padding.
            origins=count if family!="pi05" else max(0,count-horizon+1)
            self.index.extend((row,t) for t in range(origins))
        if not self.index:
            raise ValueError(f"No admissible successful Task-2 demonstrations in {split}; no random-data BC fallback")
        self._row=None;self._raw=None;self._encoded=None

    def __len__(self):return len(self.index)

    def episode(self,row):
        if self._row!=row:
            self._raw=validate_shard(torch.load(self.entries[row][1],map_location="cpu",weights_only=True),self.cfg.image_size)
            self._encoded=encode_observation(self._raw["observations"],self.cfg)
            self._row=row
        return self._raw,self._encoded

    def __getitem__(self,index):
        row,t=self.index[index];raw,encoded=self.episode(row)
        n=len(raw["actions"])
        if self.family=="dp":
            # Native DP: observation t-1,t; action window begins at t-1 and
            # predict_action returns slice [1:1+n_action_steps].
            oi=torch.tensor([max(0,t-1),t])
            ai=torch.arange(t-1,t-1+self.horizon).clamp(0,n-1)
            from .adapter import dp_observation
            obs=dp_observation(encoded["rgb"][oi][None],encoded["state"][oi][None])
            return {"obs":{k:v[0] for k,v in obs.items()},"action":raw["actions"][ai]}
        actions=torch.zeros(self.horizon,5)
        count=min(self.horizon,n-t);actions[:count]=raw["actions"][t:t+count]
        return {"rgb":encoded["rgb"][t],"state":encoded["state"][t],
                "action":actions,"is_pad":torch.arange(self.horizon)>=count}

    def fit_statistics(self):
        if self.manifest["episodes"] and any(e["split"]!="train" for e,_ in self.entries):
            raise ValueError("Normalization statistics may be fitted on training episodes only")
        states=[];actions=[]
        for row in range(len(self.entries)):
            raw,encoded=self.episode(row)
            states.append(encoded["state"][:-1]);actions.append(raw["actions"])
        result={}
        for name,value in (("state",torch.cat(states)),("action",torch.cat(actions))):
            result[name]={"mean":value.mean(0).tolist(),"std":value.std(0,unbiased=False).clamp_min(.01).tolist(),
                          "min":value.amin(0).tolist(),"max":value.amax(0).tolist(),
                          "q01":torch.quantile(value,.01,dim=0).tolist(),"q99":torch.quantile(value,.99,dim=0).tolist()}
        result["fit_split"]="train"
        return result
