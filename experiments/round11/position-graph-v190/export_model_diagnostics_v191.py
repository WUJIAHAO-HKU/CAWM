"""Offline observation/one-step prediction metrics from actual recorded tensors.

Private simulator state is read only by this standalone evaluator. It is never
fed to the policy, training or termination monitor. Future MPC steps are not
scored against replanned execution: those hypothetical actions were not executed.
"""
from pathlib import Path
import argparse, csv, hashlib, json, itertools
import numpy as np
import torch


def quaternion_error(a,b):
    a,b=np.asarray(a,dtype=float).reshape(4),np.asarray(b,dtype=float).reshape(4)
    a,b=a/np.linalg.norm(a),b/np.linalg.norm(b)
    return float(2*np.arccos(np.clip(abs(np.dot(a,b)),0,1))*180/np.pi)



def cube_symmetry_error(a,b):
    def matrix(q):
        q=np.asarray(q,dtype=float).reshape(4);q=q/np.linalg.norm(q);w,x,y,z=q
        return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                         [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                         [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    relative=matrix(a).T@matrix(b);angles=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1.,1.],repeat=3):
            symmetry=np.eye(3)[:,perm]@np.diag(signs)
            if np.linalg.det(symmetry)<0:continue
            cosine=(np.trace(relative@symmetry)-1)*.5
            angles.append(np.arccos(np.clip(cosine,-1,1)))
    return float(min(angles)*180/np.pi)


def statistics(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0:return None
    return dict(count=len(a),mean=float(a.mean()),median=float(np.median(a)),
                p95=float(np.percentile(a,95)),maximum=float(a.max()),
                RMSE=float(np.sqrt(np.mean(a*a))))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--episode',required=True)
    parser.add_argument('--output',required=True);parser.add_argument('--incomplete-development',action='store_true')
    args=parser.parse_args();d=Path(args.episode);out=Path(args.output)
    plan_path=d.parent/'plan.json';plan=json.loads(plan_path.read_text());status=json.loads((d/'status.json').read_text())
    complete=status.get('phase')=='complete_diagnostic_attempt'
    if not complete:
        assert args.incomplete_development and plan['split']=='development','Incomplete final-test results cannot be exported'
    torch.set_num_threads(1)
    calls={}
    for line in (d/'public-policy-calls.jsonl').read_text().splitlines():
        try:r=json.loads(line)
        except json.JSONDecodeError:continue
        calls[int(r['index'])]=r
    raw=d/'native'/str(status['episode_seed'])
    def truth(control):
        p=raw/('private-initial-diagnostic.json' if control==0 else 'private-control-%03d.json'%control)
        return dict(json.loads(p.read_text()),_artifact_sha256=hashlib.sha256(p.read_bytes()).hexdigest()) if p.exists() else None
    rows=[];omitted=[]
    for path in sorted((d/'model-visualization').glob('model-*.pt')):
        control=int(path.stem.split('-')[-1])
        if control not in calls:omitted.append(dict(control=control,reason='No completed learned-action call'));continue
        current,next_state=truth(control),truth(control+1)
        if current is None or next_state is None:omitted.append(dict(control=control,reason='Missing aligned private diagnostic'));continue
        x=torch.load(path,map_location='cpu',weights_only=True)
        assert int(x['control'])==control
        if x.get('error') is not None:omitted.append(dict(control=control,reason='Model capture contains an error'));continue
        action=np.asarray(calls[control]['action'],dtype=float)
        planner=x['planner_record']['planner']
        sequence=np.asarray(planner['returned_sequence'],dtype=float)
        assert np.allclose(action,sequence[0],atol=1e-7,rtol=0),'Recorded action differs from executed MPPI output'
        matches=[]
        for r in x['rollouts']:
            a=r.get('actions')
            if a is None or a.shape[0]!=1 or list(a.shape[1:])!=list(sequence.shape):continue
            if not np.allclose(a[0].numpy(),sequence,atol=1e-7,rtol=0):continue
            if not bool(r['step_validity'][0,0]):continue
            matches.append(r)
        if not matches:omitted.append(dict(control=control,reason='No validated rollout for the actually executed sequence'));continue
        # Re-evaluations of the same selected sequence are retained in the raw
        # capture. The final recorded validation supplies the reported forecast.
        selected=matches[-1];belief=x['belief']['physical'];pred=selected['states'][0]
        observed=belief['object_position_m'][0].numpy();forecast=selected['object_position_m'][0,0].numpy()
        target=np.asarray(current['object_position_m']);next_target=np.asarray(next_state['object_position_m'])
        aerr=(observed-target)*1e6;perr=(forecast-next_target)*1e6
        row=dict(control=control,posterior_position_error_um=float(np.linalg.norm(aerr)),
                 posterior_XY_error_um=float(np.linalg.norm(aerr[:2])),posterior_abs_Z_error_um=float(abs(aerr[2])),
                 one_step_position_error_um=float(np.linalg.norm(perr)),one_step_XY_error_um=float(np.linalg.norm(perr[:2])),
                 one_step_abs_Z_error_um=float(abs(perr[2])),
                 posterior_raw_orientation_error_deg=quaternion_error(belief['object_quaternion_wxyz'][0].numpy(),current['object_quaternion_wxyz']),
                 one_step_raw_orientation_error_deg=quaternion_error(selected['object_quaternion_wxyz'][0,0].numpy(),next_state['object_quaternion_wxyz']),
                 posterior_cube_orientation_error_deg=cube_symmetry_error(belief['object_quaternion_wxyz'][0].numpy(),current['object_quaternion_wxyz']),
                 one_step_cube_orientation_error_deg=cube_symmetry_error(selected['object_quaternion_wxyz'][0,0].numpy(),next_state['object_quaternion_wxyz']),
                 current_diagnostic_sha256=current['_artifact_sha256'],next_diagnostic_sha256=next_state['_artifact_sha256'],
                 geometric_belief_valid=bool(x['belief']['geometry_valid'].all()),
                 planned_horizon=int(selected['requested_horizon']),validated_sequence_matches=len(matches),
                 capture_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        rows.append(row)
    metrics={k:statistics([r[k] for r in rows]) for k in rows[0] if k.endswith(('_um','_deg'))} if rows else {}
    result=dict(schema='qawm-recorded-model-offline-diagnostics-v191',evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),episode=str(d),split=plan['split'],
                complete_episode=complete,observed_controls=status.get('executed_controls'),
                checkpoint=plan['checkpoint'],plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
                compared_learned_controls=len(rows),omitted=omitted,metrics=metrics,
                ground_truth_role='Offline evaluation labels only; never policy input, training target or termination trigger',
                prediction_alignment='Recorded returned MPPI sequence at t, first executed action, private state at t+1',
                orientation_metric='Minimum geodesic angle over all24 proper cube rotations; raw angle retained separately',multi_step_error_claimed=False,reason='Later imagined actions differ from later replanned execution',
                formal_success_rate=None,training_or_policy_modified=False)
    out.mkdir(parents=True,exist_ok=False)
    (out/'metrics.json').write_text(json.dumps(result,indent=2))
    if rows:
        with (out/'per_control.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(result))


if __name__=='__main__':main()
