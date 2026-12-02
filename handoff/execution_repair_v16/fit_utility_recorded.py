"""Fit U(s,c) only to completed, matched executed configuration trials."""
import argparse
import gzip,time
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from learned_allocator import UtilityRegressor, FEATURE_NAMES, config_features


def train(rows, manifest, destination):
    # Tiny CPU batches run faster without hundreds of competing BLAS workers.
    torch.set_num_threads(1)
    groups = defaultdict(list)
    catalogue = manifest['catalogue']
    wanted = {c['id'] for c in catalogue}
    for r in rows:
        if r['label_source'] != 'matched_simulator_execution_return' or r['split'] != 'development':
            raise ValueError('Only executed development trials are utility labels')
        if r['qat_sha256'] != manifest['qat_sha256'] or r['window_controls'] != manifest['window_controls']:
            raise ValueError('Frozen model/window mismatch')
        if not r['completed']:
            continue
        if not np.isfinite(r['utility']) or not np.isfinite(r['features']).all():
            raise ValueError('Nonfinite training row')
        groups[r['group']].append(r)
    matched = []
    for name, group in groups.items():
        ids = [r['configuration']['id'] for r in group]
        if len(ids) != len(set(ids)):
            raise ValueError('Duplicate trial within a matched group')
        if set(ids) != wanted:
            continue
        initial = np.asarray(group[0]['initial_state'])
        if any(np.max(np.abs(np.asarray(r['initial_state'])-initial))>5e-7 for r in group):
            raise ValueError('Unmatched simulator starting conditions: '+name)
        matched.extend(group)
    train_rows = [r for r in matched if r['seed'] in manifest['fit_seeds']]
    valid_rows = [r for r in matched if r['seed'] in manifest['validation_seeds']]
    if set(manifest['fit_seeds']) & set(manifest['validation_seeds']):
        raise ValueError('Validation seeds overlap fitting')
    if len({r['group'] for r in train_rows}) < 2 or not valid_rows:
        raise ValueError('Need at least two complete fit groups and a separate validation seed')
    torch.manual_seed(manifest['utility_fit_seed'])
    model = UtilityRegressor()
    def batch(rs):
        return (torch.tensor([r['features'] for r in rs],dtype=torch.float32),
                torch.stack([config_features(r['configuration']) for r in rs]),
                torch.tensor([r['utility'] for r in rs],dtype=torch.float32))
    x,c,y = batch(train_rows)
    vx,vc,vy = batch(valid_rows)
    # Probability/state features and wall-clock features have different units.
    # Fixed physical-unit floors prevent constant pilot fields dividing by .01 s.
    floors=torch.tensor([.05]*9+[.05,.05,.05,.1,.05,60.,manifest['trial_deadline_seconds'],1.])
    model.mean.copy_(x.mean(0)); model.scale.copy_(torch.maximum(x.std(0),floors))
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3)
    trace_dir=Path(destination).parent/'allocator_training'
    resume_from=0;losses=[]
    if trace_dir.exists():
        request=json.loads((trace_dir/'RESUME_REQUEST.json').read_text())
        binding=hashlib.sha256(json.dumps(dict(rows=rows,manifest=manifest),sort_keys=True).encode()).hexdigest()
        if request['training_binding_sha256']!=binding:raise ValueError('Resume data/manifest changed')
        snapshots=sorted(trace_dir.glob('step-*.pt.gz'))
        for path in snapshots:
            with gzip.open(path,'rb') as stream:snapshot=torch.load(stream,map_location='cpu',weights_only=False)
            if snapshot['step']!=len(losses)+1:raise ValueError('Nonconsecutive optimizer snapshots')
            losses.append(snapshot['metrics'])
        if snapshots:
            model.load_state_dict(snapshot['model']);optimizer.load_state_dict(snapshot['optimizer']);torch.set_rng_state(snapshot['rng'])
            resume_from=snapshot['step']
            (trace_dir/'RESUME_RECEIPT.json').write_text(json.dumps(dict(resumed_step=resume_from,source_snapshot=str(snapshots[-1]),source_sha256=hashlib.sha256(snapshots[-1].read_bytes()).hexdigest(),cpu_threads=1,training_binding_sha256=binding),indent=2))
    else:
        trace_dir.mkdir()
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),seed=manifest['utility_fit_seed']),trace_dir/'initial.pt')
    for step in range(resume_from,600):
        optimizer.zero_grad()
        loss=torch.nn.functional.smooth_l1_loss(model(x,c),y)
        loss.backward();optimizer.step()
        row=dict(step=step+1,loss=float(loss.detach()),gradient_norm=float(torch.stack([p.grad.square().sum() for p in model.parameters() if p.grad is not None]).sum().sqrt()))
        losses.append(row)
        snapshot_path=trace_dir/f'step-{step+1:04d}.pt.gz'
        temporary=snapshot_path.with_suffix('.tmp')
        with gzip.open(temporary,'wb',compresslevel=1) as stream:
            torch.save(dict(step=step+1,model=model.state_dict(),optimizer=optimizer.state_dict(),rng=torch.get_rng_state(),metrics=row),stream)
        temporary.replace(snapshot_path)
    (trace_dir/'losses.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in losses))
    torch.save(dict(features=x,config_features=c,utility=y,validation_features=vx,validation_config_features=vc,validation_utility=vy,source_groups=[r['group'] for r in train_rows]),trace_dir/'training_tensors.pt')
    with torch.no_grad():
        validation_mse=float((model(vx,vc)-vy).square().mean())
        fit_mse=float((model(x,c)-y).square().mean())
    costs=[]
    # Validation trials never fit utility weights or measured feasibility costs.
    for cfg in catalogue:
        rs=[r for r in train_rows if r['configuration']['id']==cfg['id']]
        timings=[t for r in rs for t in r['planning_seconds']]
        p95=float(np.quantile(timings,.95))
        costs.append(dict(cfg,measurements=len(timings),remaining_p95_seconds=p95,
                          reserve_seconds=max(1.,p95*.2),
                          peak_resident_bytes=max(r['peak_resident_bytes'] for r in rs),
                          memory_reserve_bytes=512*2**20,
                          memory_measurement='sampled process resident GPU memory, 0.5 s, plus 512 MiB reserve'))
    payload=dict(schema='qawm-learned-utility-v215',label_source='matched_simulator_execution_return',
        feature_names=list(FEATURE_NAMES),qat_sha256=manifest['qat_sha256'],
        state_dict=model.state_dict(),optimizer_updates=600,catalogue=costs,
        fit_groups=sorted({r['group'] for r in train_rows}),
        validation_groups=sorted({r['group'] for r in valid_rows}),
        fit_mse=fit_mse,validation_mse=validation_mse,formal_results_eligible=False,
        manifest=manifest,training_rows=len(train_rows),validation_rows=len(valid_rows),training_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target=Path(destination)
    torch.save(payload,target.with_suffix('.tmp'))
    target.with_suffix('.tmp').replace(target)
    report={k:v for k,v in payload.items() if k not in ('state_dict','manifest')}
    report['checkpoint_sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
    target.with_suffix('.json').write_text(json.dumps(report,indent=2))
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('manifest',type=Path);parser.add_argument('rows',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    print(train([json.loads(s) for s in args.rows.read_text().splitlines()],
                json.loads(args.manifest.read_text()),args.output))
