"""Fresh-process whole-chain qualification using the admitted full backend."""
from pathlib import Path
import os,runpy,sys
D=Path(__file__).resolve().parent
sys.path[:0]=[str(D),str(D.parent/'optimization-v181'),str(D.parent/'support-qp-speed-v183')]
import full_support_position,rotational_position
original=full_support_position.install
mode=os.environ['QAWM_POSITION_COMPARE_MODE'];assert mode in ['reference','candidate']
if mode=='reference':from instance_position_early_exit_v186 import install_for_comparison
else:from instance_position_graph import install_for_comparison

def install_once(model):
    result=(dict(existing_repaired_position_preserved=True) if isinstance(model.physics,rotational_position.RotationalPosition)
            else original(model))
    assert not getattr(model.physics,'_offline_position_comparison_installed',False)
    result['comparison_executor']=install_for_comparison(model.physics)
    model.physics._offline_position_comparison_installed=True
    return result
full_support_position.install=install_once
runpy.run_path(str(D/'replay_readonly_v194.py'),run_name='__main__')
