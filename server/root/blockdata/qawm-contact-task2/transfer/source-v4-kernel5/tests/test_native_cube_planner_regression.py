from types import SimpleNamespace
import pytest
import torch
from Mini.contact_physics_v1.native_model.planner import GuardedMPPI


class TinyBelief:
    def __init__(self,batch=1):
        self.hidden=torch.zeros(batch,4)
        self.object_confidence=torch.ones(batch,1)
        self.goal_confidence=torch.ones(batch,1)

    def repeat_interleave(self,n):
        return TinyBelief(self.hidden.shape[0]*n)


class TinyWorldModel:
    def __init__(self):
        self.cfg=SimpleNamespace(planning_horizon=3,planning_candidates=7,
            planning_iterations=2,geometry_confidence_gate=.5)
        self.optimizer_steps=torch.tensor(5)
        self.world_optimizer_steps=torch.tensor(5)
        self.scene_qualified=torch.tensor(True)
        self.target_marker_qualified=torch.tensor(True)
        self.orientation_qualified=torch.tensor(True)
        self.training=False
        self.calls=[]

    def imagine(self,belief,actions,mode="hybrid"):
        self.calls.append((actions.clone(),mode))
        return SimpleNamespace(reward=-(actions[...,:1]-.6).square())


def test_return_score_belongs_to_returned_sequence():
    model=TinyWorldModel()
    p=GuardedMPPI(model).plan(TinyBelief(),torch.Generator().manual_seed(41))
    expected=-(p.sequence[:,:1]-.6).square().sum()
    torch.testing.assert_close(p.predicted_return,expected)
    torch.testing.assert_close(p.first_action,p.sequence[0])
    assert model.calls[-1][0].shape==(1,3,5)
    torch.testing.assert_close(model.calls[-1][0][0],p.sequence)


def test_next_plan_shifts_warm_start_and_reset_discards_it():
    model=TinyWorldModel()
    planner=GuardedMPPI(model)
    p=planner.plan(TinyBelief(),torch.Generator().manual_seed(3))
    model.calls.clear()
    planner.plan(TinyBelief(),torch.Generator().manual_seed(4))
    expected=torch.cat((p.sequence[1:],torch.zeros_like(p.sequence[:1])),0)
    torch.testing.assert_close(model.calls[0][0][0],expected)
    planner.reset()
    model.calls.clear()
    planner.plan(TinyBelief(),torch.Generator().manual_seed(5))
    assert model.calls[0][0][0].abs().max()==0


def test_comparison_mode_is_preserved_for_sampling_and_returned_sequence():
    model=TinyWorldModel()
    GuardedMPPI(model,mode="physics_only").plan(TinyBelief())
    assert all(mode=="physics_only" for _,mode in model.calls)


def test_unqualified_orientation_blocks_free_cube_planning():
    model=TinyWorldModel()
    model.orientation_qualified.fill_(False)
    with pytest.raises(RuntimeError,match="orientation"):
        GuardedMPPI(model).plan(TinyBelief())


def test_perception_only_updates_do_not_qualify_planning():
    model=TinyWorldModel();model.world_optimizer_steps.zero_()
    with pytest.raises(RuntimeError,match="World dynamics untrained"):
        GuardedMPPI(model).plan(TinyBelief())


@pytest.mark.parametrize("confidence",[.1,float("nan")])
def test_nonfinite_and_low_confidence_geometry_cannot_plan(confidence):
    model=TinyWorldModel()
    b=TinyBelief();b.object_confidence.fill_(confidence)
    with pytest.raises(RuntimeError,match="confidence"):
        GuardedMPPI(model).plan(b)
