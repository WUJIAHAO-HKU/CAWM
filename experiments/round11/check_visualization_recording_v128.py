"""CPU engineering checks only; fixtures are never reported as task outcomes."""
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
import json,tempfile,sys
import torch
from record_model_visualization_v128 import install
from render_model_visualization_v128 import project
import numpy as np

@dataclass
class State:
    object_position_m:torch.Tensor
    contact_probability:torch.Tensor

with tempfile.TemporaryDirectory(prefix='qawm-video-cpu-') as tmp:
    s=State(torch.tensor([[0.,0.,1.]]),torch.tensor([[.1,.2,.3]]))
    belief=SimpleNamespace(physical=s,hidden=torch.arange(128.).reshape(1,128),
        graph_nodes=torch.zeros(1,4,64),graph_edges=torch.zeros(1,3,32))
    predicted=SimpleNamespace(object_position_m=torch.ones(2,5,3),states=[s]*5)
    policy=SimpleNamespace(model=SimpleNamespace(observe=lambda *a,**kw:belief,imagine=lambda *a,**kw:predicted))
    before=torch.random.get_rng_state().clone();capture=install(policy,Path(tmp))
    capture['begin'](3)
    assert policy.model.observe(None) is belief
    assert policy.model.imagine(belief,torch.zeros(2,5,5)) is predicted
    capture['finish']({'planner':{'returned_score':1.}})
    saved=torch.load(Path(tmp)/'model-003.pt',weights_only=True)
    assert torch.equal(saved['belief']['hidden'],belief.hidden)
    assert torch.equal(saved['belief']['physical']['contact_probability'],s.contact_probability)
    assert torch.equal(saved['rollouts'][0]['object_position_m'],predicted.object_position_m)
    assert torch.equal(before,torch.random.get_rng_state())
    assert saved['belief']['hidden'].data_ptr()!=belief.hidden.data_ptr()
    uv,valid=project([[0,0,1],[0,0,-1]],np.array([[100,0,256],[0,100,256],[0,0,1]]),np.eye(4),512)
    assert np.allclose(uv[0],[480,480]) and valid.tolist()==[True,False]
    result=dict(phase='CPU_engineering_checks_passed',outputs_and_pointer_identity_unchanged=True,
        RNG_unchanged=True,actual_values_copied_without_semantic_interpretation=True,
        CPU_copies_detached=True,positive_depth_projection_checked=True,no_task_success_claim=True)
    (Path(__file__).parent/'VISUALIZATION_CPU_CHECKS_V128.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
