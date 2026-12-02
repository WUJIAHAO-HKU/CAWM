"""Offline full B4 H10 numerical comparison; never trains or uses test cases."""
from pathlib import Path
import runpy, sys
D = Path(__file__).resolve().parent
P = D.parent/'optimization-v181'
sys.path.insert(0, str(P))
import full_support_position
from instance_position_graph import install_for_comparison
original = full_support_position.install
def install(model):
    result = original(model)
    result['position_graph_candidate'] = install_for_comparison(model.physics)
    return result
full_support_position.install = install
sys.argv[0] = str(P/'replay.py')
runpy.run_path(str(P/'replay.py'), run_name='__main__')
