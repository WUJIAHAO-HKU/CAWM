"""Exercise the deployable instance-local fast solver through the full H10 chain."""
from pathlib import Path
import sys,runpy
D=Path(__file__).resolve().parent;P=D.parent/'optimization-v181'
sys.path.insert(0,str(P))
import full_support_position
from instance_position_early_exit_v186 import install_for_comparison
original=full_support_position.install
def install(model):
    result=original(model);result['instance_early_exit']=install_for_comparison(model.physics)
    return result
full_support_position.install=install
sys.argv[0]=str(P/'replay.py')
runpy.run_path(str(P/'replay.py'),run_name='__main__')
