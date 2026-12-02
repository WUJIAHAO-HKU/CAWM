"""Compare full H10 trajectories with inference-only early KKT termination."""
from pathlib import Path
import inspect
import runpy
import sys
import importlib.util

D=Path(__file__).resolve().parent
P=D.parent/'optimization-v181'
sys.path.insert(0,str(P))
import full_support_position
import rotational_position
import small_position_qp
from early_kkt_projection import accelerated

source=inspect.getsource(small_position_qp)
def build(name,old,new):
    assert source.count(old)==1
    p=D/(name+'.py');p.write_text(source.replace(old,new))
    spec=importlib.util.spec_from_file_location(name,p)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
    return accelerated(mod.minimum_metric_projection)

rotational_position.project7=build('fast7_reference','dimension>4','dimension>7')
full_support_position.full.__globals__['project7']=build('fast13_reference','constraints>5 or dimension>4','constraints>13 or dimension>7')
sys.argv[0]=str(P/'replay.py')
runpy.run_path(str(P/'replay.py'),run_name='__main__')
