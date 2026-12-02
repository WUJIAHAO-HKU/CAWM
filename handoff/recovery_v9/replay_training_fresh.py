"""Fresh interpreter replays every saved training transition without rewriting snapshots."""
import gc,json,random
import numpy as np
import torch
from train_snapshots import D,factory,update,set_rng,digest,native

def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);report=json.loads((D/'TRAINING_RECOVERY.json').read_text());checks=[]
    for name,branch in report['branches'].items():
        for step in range(2):
            snapshot=branch['snapshots'][step];nextrow=branch['snapshots'][step+1]
            p=torch.load(D/snapshot['path'],map_location='cpu',weights_only=False);assert native.sha(D/snapshot['path'])==snapshot['sha256']
            m,o,s,_=factory(name);m.load_state_dict(p['state_dict'],strict=True);o.load_state_dict(p['resume']['optimizer']);s.load_state_dict(p['recovery_state']['grad_scaler']);set_rng(p['recovery_state']['rng'])
            if hasattr(m,'_precision_state'):
                m._precision_state.profile=p['recovery_state']['precision_profile'];m._precision_state.phase=p['recovery_state']['precision_phase'];m._precision_state.calibrating=False
            loss=update(m,o,s,name)
            assert loss==branch['losses'][step] and digest(m.state_dict())==nextrow['model_digest'] and digest(o.state_dict())==nextrow['optimizer_digest'] and digest(s.state_dict())==nextrow['scaler_digest']
            from train_snapshots import rng_state
            assert digest(rng_state())==nextrow['rng_digest']
            checks.append(dict(branch=name,from_step=step,to_step=step+1,exact=True,precision_runtime_restored=hasattr(m,'_precision_state')));del m,o,s,p;gc.collect();torch.cuda.empty_cache()
    ar=json.loads((D/'ALLOCATOR_RECOVERY.json').read_text());batch=torch.load(D/'allocator/batch.pt',weights_only=False)
    for step in range(2):
        p=torch.load(D/ar['snapshots'][step]['path'],weights_only=False);m=native.UtilityRegressor();m.load_state_dict(p['state_dict'],strict=True);o=torch.optim.AdamW(m.parameters(),lr=1e-4);o.load_state_dict(p['resume']['optimizer'])
        r=p['resume']['rng'];torch.set_rng_state(r['torch']);np.random.set_state(r['numpy']);random.setstate(r['python']);ix=torch.randperm(len(batch['x']))[:16]
        o.zero_grad();loss=(m(batch['x'][ix],batch['configuration_features'][ix])-batch['target'][ix]).square().mean();loss.backward();o.step();o.zero_grad(set_to_none=True)
        assert float(loss.detach())==ar['losses'][step] and digest(m.state_dict())==ar['snapshots'][step+1]['model_digest'] and digest(o.state_dict())==ar['snapshots'][step+1]['optimizer_digest']
        assert digest(dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate()))==ar['snapshots'][step+1]['rng_digest']
        checks.append(dict(branch='allocator',from_step=step,to_step=step+1,exact=True))
    result=dict(status='PASS',data_origin='synthetic_training_execution',fresh_interpreter=True,updates_replayed=len(checks),checks=checks)
    (D.parent/'FRESH_TRAINING_REPLAY.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
