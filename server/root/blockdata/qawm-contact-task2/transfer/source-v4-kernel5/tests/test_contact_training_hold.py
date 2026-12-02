import json
from types import SimpleNamespace
import pytest
from qawm_assembly.contact_physics_v1.runtime import assert_training_authorized
from qawm_assembly.contact_physics_v1.runtime_hooks import preflight

def test_missing_or_held_permission_blocks_training(tmp_path):
    with pytest.raises(RuntimeError,match='held'):
        assert_training_authorized(tmp_path)
    (tmp_path/'configs').mkdir()
    path=tmp_path/'configs/contact_physics_v1_training_permission.json'
    path.write_text(json.dumps({'training_authorized':False,'user_instruction':'review first'}))
    with pytest.raises(RuntimeError,match='held'):
        assert_training_authorized(tmp_path)

def test_selector_hold_precedes_checkpoint_and_simulator(tmp_path):
    args=SimpleNamespace(project=tmp_path,mode='selector-train')
    with pytest.raises(RuntimeError,match='held'):
        preflight(args)
