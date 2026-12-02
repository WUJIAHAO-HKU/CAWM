"""Two fresh exclusive processes for full-chain candidate/reference qualification."""
from pathlib import Path
import fcntl, json, os, signal, subprocess, time
import numpy as np
D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact')
def stop(*_):raise TimeoutError('Bounded H10 GPU comparison stopped')
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGALRM,stop)
signal.alarm(1250)
lease=(B/'leases/gpu1.lock').open('a+')
fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
uuid=subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
assert not any(r.split(',')[0].strip()==uuid for r in apps.splitlines()),'GPU1 occupied'
cfg=json.loads((D.parent/'rigid-position600-v182/PROTOCOL.json').read_text())
outputs={};child=None
try:
    for label,entry in [('reference',D.parent/'support-qp-speed-v183/replay_instance_entry.py'),
                        ('candidate',D/'replay_entry.py')]:
        out=D/('H10-GPU-r3-'+label)
        assert not out.exists(), 'Preserve previous complete or partial proof: '+str(out)
        command=[str(B/'envs/train/bin/python'),'-u',str(D.parent/'rigid-position600-v182/launch.py'),
                 'float',str(D/'qualification_bootstrap.py'),'--model-source',cfg['model_source']['path'],
                 '--runtime',cfg['runtime']['path'],'--output',str(out),'--device','cuda','--gpu','1',
                 '--microtrace','--rotational-position','--all-support-fallback','--rollout-horizon','10']
        with (D/('H10-GPU-r3-'+label+'.log')).open('ab') as log:
            child=subprocess.Popen(command,stdout=log,stderr=log,
                env=dict(os.environ,QAWM_POSITION_COMPARE_ENTRY=str(entry),CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            (D/'H10_GPU_R3_STATUS.json').write_text(json.dumps(dict(phase='running',label=label,pid=child.pid,epoch=time.time(),command=command)))
            child.wait(timeout=600)
        assert child.returncode==0, str(out)
        child=None
        assert json.loads((out/'status.json').read_text())['phase']=='complete'
        outputs[label]=json.loads((out/'replay.json').read_text())[0]
    ref,out=outputs['reference'],outputs['candidate']
    validity=ref['trace']['validity']==out['trace']['validity']
    fields={}
    for key in ref['trace']['output'][0]:
        a=np.asarray([r[key] for r in ref['trace']['output']]);b=np.asarray([r[key] for r in out['trace']['output']])
        atol=1e-10 if key.endswith('_m') else 1e-8 if key.endswith('_m_s') else 1e-5
        fields[key]=dict(maximum_absolute_error=float(np.max(np.abs(a-b))),atol=atol,rtol=1e-5,
                         passed=bool(np.allclose(a,b,atol=atol,rtol=1e-5)),bitwise_equal=bool(np.array_equal(a,b)))
    loss_close=bool(np.isclose(ref['loss'],out['loss'],rtol=1e-5,atol=1e-4))
    result=dict(schema='qawm-position-graph-full-H10-GPU-v190-r3',validity_identical=validity,
                loss_close=loss_close,reference_loss=ref['loss'],candidate_loss=out['loss'],
                reference_seconds=ref['elapsed_s'],candidate_seconds=out['elapsed_s'],
                fields=fields,all_passed=validity and loss_close and all(v['passed'] for v in fields.values()),
                native_admitted=False,optimizer_updates=0,device_uuid=uuid,
                scope='Fixed training B4 H10 window; contains cold graph construction and capture; not full MPPI latency')
    (D/'H10_GPU_R3_COMPARISON.json').write_text(json.dumps(result,indent=2))
    (D/'H10_GPU_R3_STATUS.json').write_text(json.dumps(dict(phase='complete',all_passed=result['all_passed'],epoch=time.time())))
    print(json.dumps(result))
    assert result['all_passed']
finally:
    if child and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:child.kill();child.wait()
