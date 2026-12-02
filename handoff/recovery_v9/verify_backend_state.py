"""Check complete external integrator state, including a missing-history control."""
from pathlib import Path
import json
import numpy as np
import torch
from native_recovery import library,state_dump,ptr
ROOT=Path(__file__).resolve().parent
def main():
    lib=library();base=ROOT/'baseline-r2';trace=np.load(base/'native_trace.npz');reports=[]
    for frame in (1200,3000,3480):
        p=torch.load(base/f'checkpoint-{frame}.pt',map_location='cpu',weights_only=False);states=[]
        for erase in (False,True):
            xx=np.zeros(3,np.float64);jj=np.zeros(6,np.float64);ctx=lib.init(ptr(xx),ptr(jj));state=p['backend'].copy()
            if erase:state[:2]=0;state[16:46]=0
            assert lib.import_state(ctx,ptr(state),75)==75;rows=[]
            for i in range(frame+1,frame+17):
                mount=np.ascontiguousarray(trace['mount_um'][i]);y=np.zeros(30,np.float64);assert lib.advance(ctx,ptr(mount),ptr(y))==0
                rows.append(state_dump(lib,ctx))
            lib.finish(ctx);states.append(np.stack(rows))
        expected=trace['backend_state'][frame+1:frame+17];assert np.array_equal(states[0],expected)
        reports.append(dict(frame=frame,complete_state_exact=True,zeroed_history_differs=not np.array_equal(states[1],expected),
          omitted_history_max_state_difference=float(np.abs(states[1]-expected).max()),omitted_history_max_position_difference_um=float(np.abs(states[1][:,3:6]-expected[:,3:6]).max())))
    assert any(x['zeroed_history_differs'] for x in reports)
    out=dict(status='PASS',data_origin='synthetic_native_isaac_recovery',complete_state_scalars=75,control='Zero twist and all ten tangential slip histories; keep pose/velocity/commands unchanged',reports=reports)
    (ROOT/'BACKEND_STATE_VALIDATION.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
