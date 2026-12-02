"""Bounded AD qualification of the first actual all-vertex fallback state."""
from pathlib import Path
from dataclasses import fields,replace
import json,sys,runpy,torch,time,hashlib
import full_support_position as module
D=Path(__file__).resolve().parent
original=module.full
def checked(physics,state):
 with torch.enable_grad():
  values={f.name:getattr(state,f.name) for f in fields(state)}
  inputs={n:v.detach().clone().requires_grad_(True) for n,v in values.items() if torch.is_tensor(v) and v.is_floating_point()}
  trial=replace(state,**inputs);old=physics.last_position_audit;physics.last_position_audit=None
  output=original(physics,trial)
  position=output.object_position_m/physics.cfg.cube_half_side_m
  rotation=output.object_quaternion_wxyz
  finger=output.finger_joint_position_m/physics.cfg.cube_half_side_m
  objective=(position*position.new_tensor([.25,.5,1.])).sum()+(rotation*rotation.new_tensor([.25,.5,.75,1.])).sum()+finger.sum()
  grads=torch.autograd.grad(objective,list(inputs.values()),allow_unused=True)
  evidence={n:dict(used=g is not None,finite=g is None or bool(torch.isfinite(g).all()),max_abs=0. if g is None else float(g.abs().max())) for n,g in zip(inputs,grads)}
  feasible=physics.last_position_audit['feasible'].detach().tolist()
  physics.last_position_audit=old
 value=dict(schema='qawm-full-support-actual-state-VJP-v181',epoch=time.time(),all_gradients_finite=all(g['finite'] for g in evidence.values()),feasible=feasible,input_gradients=evidence,
  source_sha256=hashlib.sha256((D/'full_support_position.py').read_bytes()).hexdigest(),scope='First actual failing one-plane microstep of H10 training-window replay; no optimization or simulator state inputs')
 (D/'FULL_SUPPORT_GRADIENT.json').write_text(json.dumps(value,indent=2))
 if not value['all_gradients_finite'] or not all(feasible):raise RuntimeError('Support fallback VJP or feasibility failed')
 # Stop after the requested test; full H10 forward evidence is already saved.
 print(json.dumps(dict(support_gradient_qualified=True)),flush=True)
 raise SystemExit(0)
module.full=checked
sys.argv[0]=str(D/'replay.py')
runpy.run_path(str(D/'replay.py'),run_name='__main__')
