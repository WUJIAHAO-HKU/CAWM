"""Avoid reinstalling the same rigid-body mixin in the offline replay harness."""
from pathlib import Path
import os, runpy, sys
import full_support_position
import rotational_position
original = full_support_position.install
def install_once(model):
    if isinstance(model.physics, rotational_position.RotationalPosition):
        return dict(existing_repaired_position_preserved=True, qualification_harness_only=True)
    return original(model)
full_support_position.install = install_once
source=Path(os.environ['QAWM_POSITION_COMPARE_ENTRY'])
assert source.name in ['replay_instance_entry.py','replay_entry.py']
sys.path.insert(0,str(source.parent))
runpy.run_path(str(source),run_name='__main__')
