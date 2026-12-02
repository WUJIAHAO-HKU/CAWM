"""Read actual development captures, without constructing a model or using GPU."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch

def main():
    p=argparse.ArgumentParser();p.add_argument('--episode',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    torch.set_num_threads(1);d=Path(a.episode);out=Path(a.output)
    plan=json.loads((d.parent/'plan.json').read_text());assert plan['split']=='development'
    def lines(path):
        rows=[]
        for line in path.read_text().splitlines():
            try:rows.append(json.loads(line))
            except json.JSONDecodeError:pass
        return rows
    monitors={r['control']:r for r in lines(d/'public-completion-monitor.jsonl')}
    calls={r['index']:r for r in lines(d/'public-policy-calls.jsonl')}
    rows=[]
    for path in sorted((d/'model-visualization').glob('model-*.pt')):
        k=int(path.stem.split('-')[-1])
        if k not in calls or k+1 not in monitors:continue
        x=torch.load(path,map_location='cpu',weights_only=True)
        if x.get('error') is not None:continue
        seq=np.asarray(x['planner_record']['planner']['returned_sequence'])
        assert np.allclose(seq[0],calls[k]['action'],atol=1e-7,rtol=0)
        matches=[r for r in x['rollouts'] if tuple(r['actions'].shape)==(1,*seq.shape) and
                 np.allclose(r['actions'][0].numpy(),seq,atol=1e-7,rtol=0) and bool(r['step_validity'].all())]
        if not matches:continue
        prediction=matches[-1];belief=x['belief'];goal=belief['goal_position_m'][0].numpy()
        pos=belief['physical']['object_position_m'][0].numpy();forecast=prediction['object_position_m'][0].numpy()
        observed=monitors[k+1]
        row=dict(control=k,opening_action=float(seq[0,4]),
                 posterior_XY_to_goal_um=float(np.linalg.norm(pos[:2]-goal[:2])*1e6),
                 predicted_first_XY_to_goal_um=float(np.linalg.norm(forecast[0,:2]-goal[:2])*1e6),
                 predicted_terminal_XY_to_goal_um=float(np.linalg.norm(forecast[-1,:2]-goal[:2])*1e6),
                 posterior_aperture_um=float(belief['physical']['commanded_aperture_m'].reshape(-1)[0])*1e6,
                 next_RGB_XY_to_goal_um=observed.get('estimated_xy_error_m',float('nan'))*1e6,
                 next_RGB_tool_clearance_um=observed.get('conservative_tool_clearance_m',float('nan'))*1e6,
                 next_RGB_estimate_valid=observed.get('valid'),
                 public_completion_trigger=observed.get('trigger'),
                 neural_weights_modified=False)
        rows.append(row)
    result=dict(schema='qawm-development-release-prefix-v195',episode=str(d),checkpoint=plan['checkpoint'],
                completed_learned_controls=len(rows),rows=rows,formal_SR=None,optimizer_updates=0,
                CUDA_initialized=torch.cuda.is_initialized(),private_simulator_truth_used=False,
                scope='Actual returned-sequence predictions and later independent RGB monitor; monitor is an estimate, not ground truth; no unexecuted multi-step accuracy claim')
    assert not result['CUDA_initialized']
    out.mkdir(parents=True,exist_ok=False);(out/'REPORT.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({**{k:v for k,v in result.items() if k!='rows'},'last_rows':rows[-8:]}))

if __name__=='__main__':main()
