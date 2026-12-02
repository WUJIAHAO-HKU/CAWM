"""Targeted regressions for runtime profiles, shape padding and budget restoration."""
import fcntl,json,sys
from pathlib import Path
from dataclasses import dataclass,asdict
from types import SimpleNamespace
import torch
from torch import nn
D=Path(__file__).resolve().parent
plan=json.loads((D/'REPLAY_BINDINGS.json').read_text())
sys.path.insert(0,plan['package']['path'])
from joint_budget import RolloutPrecision,quant_rows,install

@dataclass(frozen=True)
class Budget:
    horizon:int=5
    candidates:int=16
    iterations:int=1
    profile:str='FP32'
    def validate(self):return self

def main():
    # Serialize with other local QAWM GPU work.
    with open('/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock','a+') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        torch.manual_seed(211);torch.set_num_threads(1)
        tests=[]
        with torch.no_grad():
            for m,n,k in [(1,3,21),(8,32,300),(16,96,224),(2,1,7)]:
                model=nn.Module();model.graph=nn.Linear(k,n).cuda();model.eval()
                x=torch.randn(m,k,device='cuda');x[0]=0
                ref=model.graph(x).clone()
                executor=RolloutPrecision(model)
                executor.select(model,'W8A8');actual=model.graph(x)
                qx,sx=quant_rows(x);qw,sw=quant_rows(model.graph.weight)
                integer=qx.cpu().long()@qw.cpu().long().t()
                expected=integer.cuda().float()*sx*sw.t()+model.graph.bias
                assert torch.equal(actual,expected),(m,n,k,(actual-expected).abs().max())
                assert model.graph(x.reshape(1,m,k)).shape==(1,m,n)
                executor.select(model,'FP16')
                expected=nn.functional.linear(x.half(),model.graph.weight.half(),model.graph.bias.half()).float()
                assert torch.equal(model.graph(x),expected)
                executor.select(model,'FP32');assert torch.equal(model.graph(x),ref)
                executor.select(model,'W8A8')
                bad=x.clone();bad[0,0]=float('nan')
                assert model.graph(bad)[0].isnan().all()
                tests.append(dict(shape=[m,k,n],int8_matches_int64_reference=True))
            model=nn.Module();model.graph=nn.Linear(7,3).cuda();model.eval()
            physical=SimpleNamespace(object_position_m=torch.zeros((1,3),device='cuda'))
            belief=SimpleNamespace(physical=physical,goal_position_m=torch.tensor([[100e-6,0,0]],device='cuda'))
            gaps=torch.tensor([[100e-6,100e-6,0.]],device='cuda')
            model.physics=SimpleNamespace(gaps_and_normals=lambda p:(gaps,None,None))
            received=[]
            def search(b,*,budget,generator):
                received.append(asdict(budget))
                model.graph(torch.ones((budget.candidates,7),device='cuda'))
                if generator=='fail':raise RuntimeError('deliberate planner exception')
                return torch.zeros(5),dict(budget=asdict(budget))
            planner=SimpleNamespace(profile_setter=None,budget=Budget(),plan=search)
            policy=SimpleNamespace(model=model,planner=planner)
            install(policy);ex=planner._joint_allocator
            for expected,candidate in [('FP16',16),('W8A8',8),('FP32',16)]:
                if expected=='W8A8':gaps.copy_(torch.tensor([[0,0,10e-6]],device='cuda'))
                if expected=='FP32':belief.goal_position_m[:]=torch.tensor([10e-6,0,0],device='cuda')
                planner.plan(belief)
                assert received[-1]['profile']==expected and received[-1]['candidates']==candidate
                assert ex.profile=='FP32'
            belief.goal_position_m[:]=torch.tensor([100e-6,0,0],device='cuda')
            try:planner.plan(belief,generator='fail')
            except RuntimeError as e:assert str(e)=='deliberate planner exception'
            else:raise AssertionError('Exception swallowed')
            assert ex.profile=='FP32'
            report=dict(status='passed',linear_tests=tests,budget_sequence=received[:3],profile_restored_after_error=True,
                        gpu=torch.cuda.get_device_name(),torch=torch.__version__)
            (D/'REGRESSIONS.json').write_text(json.dumps(report,indent=2))
            print(json.dumps(report))
if __name__=='__main__':main()

