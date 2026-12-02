"""Capture actual training-replay support QPs; no optimizer or test episodes."""
from pathlib import Path
import sys,runpy,json,torch,time
D=Path(__file__).resolve().parent;P=D.parent/'optimization-v181'
sys.path.insert(0,str(P))
import full_support_position as module
function=module.full.__globals__['project7'];records=[]
def capture(A,b,w,**kwargs):
 result=function(A,b,w,**kwargs)
 records.append(dict(A=A.detach().cpu(),b=b.detach().cpu(),w=w.detach().cpu(),kwargs=kwargs,
  displacement=result.displacement.detach().cpu(),valid=result.valid.detach().cpu(),
  active_constraints=result.active_constraints.detach().cpu(),maximum_violation=result.maximum_violation.detach().cpu(),metric_cost=result.metric_cost.detach().cpu()))
 torch.save(records,D/'actual-support-QPs.pt')
 (D/'CAPTURE_STATUS.json').write_text(json.dumps(dict(phase='complete' if len(records)>=16 else 'capturing',epoch=time.time(),QPs=len(records),source='Fixed training window spike189; H1_200 checkpoint; no optimizer or heldout inputs'),indent=2))
 if len(records)>=16:raise SystemExit(0)
 return result
module.full.__globals__['project7']=capture
sys.argv[0]=str(P/'replay.py')
runpy.run_path(str(P/'replay.py'),run_name='__main__')
