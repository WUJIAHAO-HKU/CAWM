"""Independent native-state, solver, camera and RGB continuation checks."""
from pathlib import Path
import argparse,json,hashlib
import numpy as np
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    base=root/'baseline-r2';bresult=json.loads((base/'RESULT.json').read_text());assets=json.loads((base/'ASSET_BINDINGS.json').read_text())
    baseline=np.load(base/'native_trace.npz');reports=[]
    for checkpoint in (1200,3000,3480):
        d=root/f'restore-{checkpoint}-r2';result=json.loads((d/'RESULT.json').read_text());r=np.load(d/'native_trace.npz');ix=r['frame']
        assert result['data_origin']=='synthetic_native_isaac_recovery' and result['completed'] and not result['formal']
        assert result['start']==checkpoint+1 and np.array_equal(ix,np.arange(checkpoint+1,result['total']))
        assert result['backend_binary_sha256']==bresult['backend_binary_sha256']
        assert hashlib.sha256((root/'baseline_capture_source.py').read_bytes()).hexdigest()==bresult['source_sha256']
        assert hashlib.sha256((root/'native_recovery.py').read_bytes()).hexdigest()==result['source_sha256']
        aa=json.loads((d/'ASSET_BINDINGS.json').read_text());assert aa['assets']==assets['assets'] and aa['runtime_config']==assets['runtime_config']
        comparisons={}
        for key in baseline.files:
            expected=baseline[key][ix] if key!='frame' else ix
            actual=r[key];error=float(np.max(np.abs(expected.astype(float)-actual.astype(float))))
            comparisons[key]=dict(max_absolute_difference=error,exact=bool(np.array_equal(expected,actual)),shape=list(actual.shape))
            assert np.array_equal(expected,actual),(checkpoint,key,error)
        immediate=np.load(d/'restored_native_state.npz')
        for key in immediate.files:assert np.array_equal(immediate[key],baseline[key][checkpoint]),('immediate',checkpoint,key)
        rgb=[]
        for frame in (checkpoint,*[int(k) for k in result['images'] if (base/f'frame-{int(k):04d}-wrist.png').exists()]):
            for view in ('fixed_detail','wrist'):
                p1=base/f'frame-{frame:04d}-{view}.png';p2=d/f'frame-{frame:04d}-{view}.png'
                x=np.asarray(Image.open(p1)).astype(float);y=np.asarray(Image.open(p2)).astype(float);assert x.shape==y.shape
                mae=float(np.abs(x-y).mean());rmse=float(np.sqrt(((x-y)**2).mean()));psnr=None if rmse==0 else float(20*np.log10(255/rmse))
                rgb.append(dict(frame=frame,view=view,mae_255=mae,psnr_db=psnr,pixel_exact=bool(np.array_equal(x,y)),predeclared_mae_limit=2.,within_predeclared_limit=mae<=2.))
        cameras=[]
        for key,sample in result['images'].items():
            if key not in bresult['images']:continue
            for view in ('fixed_detail','wrist'):
                for field in ('K','T'):
                    x=np.array(sample[view][field]);y=np.array(bresult['images'][key][view][field]);err=float(np.abs(x-y).max());assert err<1e-7
                    cameras.append(dict(frame=int(key),view=view,field=field,max_absolute_difference=err))
        if checkpoint==3000:assert result['outcome']==bresult['outcome']
        reports.append(dict(snapshot_frame=checkpoint,continued_frames=len(ix),continues_to_task_end=checkpoint==3000,
          state_comparisons=comparisons,rgb_comparisons=rgb,camera_comparisons=cameras,immediate_native_state_exact=True))
    rgb_rows=[x for r in reports for x in r['rgb_comparisons']]
    out=dict(status='PASS_STATE_RESTORE',data_origin='synthetic_native_isaac_recovery',formal=False,baseline_frames=len(baseline['frame']),
      fresh_process_restarts=3,continued_frames=sum(r['continued_frames'] for r in reports),all_native_and_solver_states_exact=True,
      renderer_tolerance='Predeclared MAE <= 2 / 255; not met by all images; original threshold retained',
      rgb_check_passed=all(x['within_predeclared_limit'] for x in rgb_rows),max_rgb_mae_255=max(x['mae_255'] for x in rgb_rows),
      render_cache_serialized=False,reports=reports,
      scope='v225 native Isaac hybrid scene: prescribed robot kinematics + complete external adhesion/contact integrator; not arbitrary PhysX warm-start restoration')
    (root/'NATIVE_RECOVERY_VALIDATION.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='reports'},indent=2))
if __name__=='__main__':main()
