"""Collect matched real utilities, then fit automatically. Independent development GPU."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from prepare import D


def main():
    binding=json.loads((D/'QAT_BINDING.json').read_text())
    receipt=json.loads((D/'EXPORT_RECEIPT.json').read_text())
    if not receipt['full_physics_rollout_qualified']:
        raise ValueError('QAT export rollout is not qualified')
    catalogue=[dict(id=f'{p}-H{h}-K{k}',profile=p,horizon=h,candidates=k,iterations=1)
               for p,h,k in itertools.product(('FP16','W8A8','FP32'),(3,5),(8,16))]
    manifest=dict(schema='matched-utility-pilot-v215',qat_sha256=binding['checkpoint_sha256'],
        catalogue=catalogue,fit_seeds=[2026112101],validation_seeds=[2026112102],
        prefixes=[0,20],window_controls=3,utility_fit_seed=215,
        trial_deadline_seconds=1800.,memory_budget_bytes=23*2**30,
        utility='discounted actual simulator potential differences; XY target progress, transport lift, final support',
        nominal_adhesion=True,persistent_stress_bond=False,formal_results_eligible=False)
    file=D/'TRIAL_MANIFEST.json'
    if file.exists() and json.loads(file.read_text())!=manifest:
        raise ValueError('Existing trial manifest differs')
    file.write_text(json.dumps(manifest,indent=2))
    rows=[]
    env=dict(os.environ,OMNI_KIT_ACCEPT_EULA='YES',ACCEPT_EULA='Y',CUDA_VISIBLE_DEVICES='0',
             OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    for seed in manifest['fit_seeds']+manifest['validation_seeds']:
        for prefix in manifest['prefixes']:
            for config in catalogue:
                out=D/'trials'/f'{seed}-p{prefix}-{config["id"]}'
                if (out/'result.json').exists():
                    row=json.loads((out/'result.json').read_text())
                    if not row['completed']:raise RuntimeError('Previous incomplete trial needs correction: '+str(out))
                else:
                    out.parent.mkdir(exist_ok=True)
                    log=out.with_suffix('.log')
                    with log.open('w') as stream:
                        process=subprocess.run([sys.executable,'-u',str(D/'collect_trial.py'),
                            '--seed',str(seed),'--prefix',str(prefix),'--config',config['id'],'--output',str(out)],
                            stdout=stream,stderr=subprocess.STDOUT,env=env)
                    if process.returncode:
                        raise RuntimeError(f'Collection failed ({process.returncode}); inspect {log}')
                    row=json.loads((out/'result.json').read_text())
                rows.append(row)
                (D/'utility_trials.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
                (D/'PROGRESS.json').write_text(json.dumps(dict(completed_trials=len(rows),total_trials=48,
                     latest_group=row['group'],latest_config=config['id'],updated_unix=time.time()),indent=2))
                print(json.dumps(dict(completed_trials=len(rows),utility=row['utility'],config=config['id'])),flush=True)
    from fit_utility import train
    report=train(rows,manifest,D/'utility.pt')
    (D/'READY.json').write_text(json.dumps(dict(stage='learned_allocator_fitted',report=report,
                                               next='independent adaptive closed-loop validation'),indent=2))
    print('LEARNED ALLOCATOR FITTED',flush=True)
    with (D/'adaptive-replay.log').open('w') as stream:
        subprocess.run([sys.executable,'-u',str(D/'replay_adaptive.py')],
                       stdout=stream,stderr=subprocess.STDOUT,check=True,env=env)

if __name__=='__main__':main()
