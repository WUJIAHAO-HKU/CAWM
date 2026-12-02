"""Epoch-based original ACT training; independent run, deterministic epoch resume."""
import argparse, fcntl, hashlib, json, os, random, time
from pathlib import Path
import sys
sys.path.insert(0,"/private/workspace/qawm/baseline/adapters/mini_new_noisy_20261021")
import numpy as np
import torch
from torch.utils.data import DataLoader
from act_task import MiniACTPolicy, load_run, seed_all
from act_cached_data import CachedEpisodes as Episodes
from mini_data import digest

def atomic_json(value, path):
    path=Path(path); tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); os.replace(tmp,path)

def atomic_save(value,path):
    path=Path(path);tmp=path.with_suffix('.pt.tmp');torch.save(value,tmp);os.replace(tmp,path)

class EpochEpisodes(Episodes):
    def __init__(self,cfg,stats):
        super().__init__(cfg,stats,'train',fixed=True)
        self.seed=cfg['seed']
    def set_epoch(self,epoch):
        rng=np.random.RandomState(np.random.SeedSequence([self.seed,epoch,21015]).generate_state(1)[0])
        order=rng.permutation(len(self.names))
        self.fixed_samples=[(int(i),int(rng.randint(100))) for i in order]

def validate(policy,loader):
    cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
    torch.manual_seed(8841);torch.cuda.manual_seed(8841);policy.eval();total={};batches=0
    with torch.inference_mode():
        for batch in loader:
            result=policy(*[x.cuda() for x in batch])
            for k,v in result.items():total[k]=total.get(k,0)+float(v)
            batches+=1
    torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu)
    return {k:v/batches for k,v in total.items()}

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-after-epoch',type=int);a=p.parse_args();run=Path(a.run)
    lock=(run/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cfg,stats=load_run(run)
    source_pins_file=Path(__file__).resolve().parents[1]/'source-pins.json'
    source_pins=json.loads(source_pins_file.read_text());source_pins_sha256=digest(source_pins_file)
    for filename,expected in source_pins['sha256'].items():
        assert digest(Path(filename))==expected,filename
    cache_check=json.loads((Path(__file__).resolve().parents[1]/'cached-reader-cpu-result.json').read_text())
    assert cache_check['status']=='passed_exact_native_cached_ACT_samples'
    assert cache_check['reader_sha256']==digest(Path(__file__).with_name('act_cached_data.py'))
    if cfg['num_epochs']==2000:
        readiness=json.loads((Path(__file__).resolve().parents[1]/'resume-test.json').read_text())
        assert readiness['status']=='passed' and readiness['model_weights_bitwise_equal'] and readiness['optimizer_state_bitwise_equal']
        assert readiness['cpu_cuda_rng_equal'] and readiness['overwrite_refused']
    phash=hashlib.sha256((run/'protocol.json').read_bytes()).hexdigest()
    nhash=hashlib.sha256((run/'normalization.json').read_bytes()).hexdigest()
    ck=run/'checkpoints';ck.mkdir(exist_ok=True)
    if not a.resume and (ck/'initial.pt').exists():raise RuntimeError('Existing run: explicit --resume required')
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.2,0);seed_all(cfg['seed']);torch.backends.cudnn.deterministic=True
    policy=MiniACTPolicy(cfg['policy']);optim=policy.configure_optimizers()
    train=EpochEpisodes(cfg,stats);val=Episodes(cfg,stats,'validation',fixed=True)
    rng=np.random.RandomState(77);val.fixed_samples=[(i,int(rng.randint(100))) for i in range(len(val.names))]
    # Explicit generator prevents loader creation from consuming model RNG.
    loader=lambda ds:DataLoader(ds,batch_size=cfg['batch_size'],num_workers=0,pin_memory=False,
        generator=torch.Generator().manual_seed(11015),shuffle=False)
    vloader=loader(val);epoch=step=0;best=float('inf');best_epoch=0;elapsed=0.
    def checkpoint(full):
        d=dict(policy=policy.state_dict(),step=step,epoch=epoch,protocol_sha256=phash,
            normalization_sha256=nhash,source_pins_sha256=source_pins_sha256,best_loss=best,best_epoch=best_epoch,elapsed_seconds=elapsed)
        if full:d.update(optimizer=optim.state_dict(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
        return d
    if a.resume:
        saved=torch.load(ck/'latest.pt',map_location='cpu')
        assert saved['protocol_sha256']==phash and saved['normalization_sha256']==nhash
        assert saved['source_pins_sha256']==source_pins_sha256
        policy.load_state_dict(saved['policy'],strict=True);optim.load_state_dict(saved['optimizer'])
        epoch=saved['epoch'];step=saved['step'];best=saved['best_loss'];best_epoch=saved['best_epoch'];elapsed=saved['elapsed_seconds']
        torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
        np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng']);del saved
    else:
        initial=validate(policy,vloader);best=initial['loss']
        atomic_save(checkpoint(False),ck/'initial.pt');atomic_save(checkpoint(False),ck/'best.pt')
        atomic_save(checkpoint(True),ck/'latest.pt')
        atomic_json(dict(validation=initial,parameters=sum(p.numel() for p in policy.parameters())),run/'initialization.json')
    log=(run/'train.jsonl').open('a');start=time.monotonic();prior_elapsed=elapsed
    try:
        while epoch<cfg['num_epochs']:
            train.set_epoch(epoch);policy.train();total={};batches=0
            for batch in loader(train):
                q,img,actions,pad=[x.cuda(non_blocking=True) for x in batch]
                optim.zero_grad(set_to_none=True);losses=policy(q,img,actions,pad)
                if not all(torch.isfinite(v).all() for v in losses.values()):raise FloatingPointError('Nonfinite objective')
                losses['loss'].backward()
                if not all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters()):raise FloatingPointError('Nonfinite gradients')
                optim.step();step+=1;batches+=1
                for k,v in losses.items():total[k]=total.get(k,0)+float(v)
            epoch+=1;result=validate(policy,vloader);elapsed=prior_elapsed+time.monotonic()-start
            if result['loss']<best:
                best=result['loss'];best_epoch=epoch;atomic_save(checkpoint(False),ck/'best.pt')
            row=dict(epoch=epoch,step=step,training={k:v/batches for k,v in total.items()},validation=result,
                best_epoch=best_epoch,best_loss=best,elapsed_seconds=elapsed,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            log.write(json.dumps(row)+'\n');log.flush();print(json.dumps(row),flush=True)
            atomic_json(dict(phase='training',pid=os.getpid(),seed=cfg['seed'],target_epochs=cfg['num_epochs'],**row),run/'status.json')
            if epoch%cfg['checkpoint_every_epochs']==0 or epoch==cfg['num_epochs'] or epoch==a.stop_after_epoch:
                atomic_save(checkpoint(True),ck/'latest.pt')
            if epoch==a.stop_after_epoch:break
        if epoch==cfg['num_epochs']:
            q,img,_,_=next(iter(vloader));policy.eval()
            with torch.inference_mode():before=policy(q.cuda(),img.cuda()).cpu()
            saved=torch.load(ck/'latest.pt',map_location='cpu');policy.load_state_dict(saved['policy'],strict=True);del saved
            with torch.inference_mode():after=policy(q.cuda(),img.cuda()).cpu()
            assert torch.equal(before,after)
            for name in ['initial','best','latest']:
                saved=torch.load(ck/(name+'.pt'),map_location='cpu');policy.load_state_dict(saved['policy'],strict=True);del saved
            atomic_json(dict(status='passed',seed=cfg['seed'],epochs=epoch,steps=step,best_epoch=best_epoch,
                best_validation_loss=best,elapsed_seconds=elapsed,reload_max_abs_difference=float((before-after).abs().max()),
                selection='Validation objective only; final test unused during training',gpu=torch.cuda.get_device_name(),
                checkpoint_sha256={n:hashlib.sha256((ck/(n+'.pt')).read_bytes()).hexdigest() for n in ['initial','best','latest']}),run/'training-result.json')
            atomic_json(dict(phase='training_complete_evaluation_pending',epochs=epoch,steps=step,seed=cfg['seed']),run/'status.json')
    except BaseException as exc:
        atomic_json(dict(phase='failed',error=repr(exc),epoch=epoch,step=step,pid=os.getpid()),run/'status.json');raise
    finally:log.close()

if __name__=='__main__':main()
