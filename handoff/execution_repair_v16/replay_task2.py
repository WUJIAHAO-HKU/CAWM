"""Independent fresh-process native replay of actually executed learned actions."""
from pathlib import Path
import argparse,gzip,json,sys,traceback
import numpy as np
from runtime import create_scene,save,sha

def main(a):
    import torch
    source=Path(a.source);out=Path(a.output);out.mkdir(exist_ok=False)
    result=json.loads((source/'result.json').read_text());episode=result['endpoint']
    env=create_scene(out);rows=[];checks=[]
    report=dict(data_origin='ACTUAL_NATIVE_REPLAY_IN_SYNTHETIC_ENVIRONMENT',passed=False,source=str(source),checks=checks)
    try:
        observation=env.reset(result['seed'])
        for index,action in enumerate(episode['actions'],1):
            with gzip.open(source/f'native-{index:03d}.pt.gz','rb') as f:expected=torch.load(f,map_location='cpu',weights_only=False)
            if not np.allclose(action,expected['executed_action'],rtol=0,atol=0):raise RuntimeError('Logged/executed action mismatch')
            observation=env.step(np.array(action,dtype=np.float32))
            current=env.e.ball.data.root_state_w.detach().cpu().numpy()
            delta=np.abs(current-expected['cube']);position_error=float(delta[...,:3].max()/env.e.u)
            velocity_error=float(delta[...,7:10].max()/env.e.u)
            quaternion_error=float(delta[...,3:7].max())
            row=env.endpoint_row();rows.append(row)
            check=dict(control=index,position_error_m=position_error,velocity_error_m_s=velocity_error,
              quaternion_error=quaternion_error,within_tolerance=position_error<=1e-7 and velocity_error<=1e-5 and quaternion_error<=1e-4)
            checks.append(check)
            save(out/f'native-{index:03d}.pt.gz',dict(action=action,cube=current,endpoint_row=row,diagnostic=env.row))
            if not check['within_tolerance']:raise RuntimeError('Native replay mismatch at control '+str(index))
        report.update(passed=bool(checks) and all(r['within_tolerance'] for r in checks),controls=len(checks),
          source_result_sha256=sha(source/'result.json'),same_reset_seed=True,endpoint_rows=rows)
    except Exception as e:report.update(error=repr(e),traceback=traceback.format_exc())
    finally:
        (out/'result.json').write_text(json.dumps(report,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))
        print('REPLAY',report.get('passed'),report.get('error'),flush=True);env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--output',required=True);main(p.parse_args())
