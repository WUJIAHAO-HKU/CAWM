"""CPU-only optimizer snapshots for a new synthetic learned-allocator segment."""
from pathlib import Path
import copy,json,random
import numpy as np
import torch
from train_snapshots import native,V7,D,cpu,digest

def main():
    torch.set_num_threads(1);random.seed(901);np.random.seed(901);torch.manual_seed(901)
    out=D/'allocator';out.mkdir(exist_ok=True);base=torch.load(V7/'allocator/utility.pt',map_location='cpu',weights_only=False)
    model=native.UtilityRegressor();model.load_state_dict(base['state_dict'],strict=True);optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4)
    x=torch.rand(32,len(native.FEATURE_NAMES));configs=torch.stack([native.config_features(c) for c in base['catalogue']]);cc=configs[torch.arange(32)%len(configs)];y=.5*x[:,0]-.1*cc[:,3]
    torch.save(dict(data_origin='synthetic_training_execution',x=x,configuration_features=cc,target=y),out/'batch.pt')
    def rng():return dict(torch=torch.get_rng_state(),numpy=np.random.get_state(),python=random.getstate())
    def restore_rng(r):torch.set_rng_state(r['torch']);np.random.set_state(r['numpy']);random.setstate(r['python'])
    def update(m,o):
        ix=torch.randperm(len(x))[:16];o.zero_grad();loss=(m(x[ix],cc[ix])-y[ix]).square().mean();loss.backward();o.step();o.zero_grad(set_to_none=True);return float(loss.detach()),ix
    rows=[];losses=[];indices=[]
    for step in range(3):
        if step:loss,ix=update(model,optimizer);losses.append(loss);indices.append(ix)
        payload=copy.deepcopy(base);payload.update(state_dict=cpu(model.state_dict()),data_origin='synthetic_training_execution',formal=False,
          synthetic_segment=dict(id='v9',updates=step,optimizer_initialized_for_new_segment=True),resume=dict(optimizer=cpu(optimizer.state_dict()),rng=rng(),cursor=step,pending_gradients={},scaler=None,scheduler=None))
        path=out/f'step-{step:04d}.pt';torch.save(payload,path)
        rows.append(dict(step=step,path=str(path.relative_to(D)),sha256=native.sha(path),model_digest=digest(model.state_dict()),optimizer_digest=digest(optimizer.state_dict()),rng_digest=digest(rng())))
    for step in range(2):
        p=torch.load(D/rows[step]['path'],weights_only=False);m=native.UtilityRegressor();m.load_state_dict(p['state_dict'],strict=True);o=torch.optim.AdamW(m.parameters(),lr=1e-4);o.load_state_dict(p['resume']['optimizer']);restore_rng(p['resume']['rng']);loss,ix=update(m,o)
        assert loss==losses[step] and torch.equal(ix,indices[step])
        assert digest(m.state_dict())==rows[step+1]['model_digest'] and digest(o.state_dict())==rows[step+1]['optimizer_digest'] and digest(rng())==rows[step+1]['rng_digest']
    result=dict(status='PASS',data_origin='synthetic_training_execution',branch='allocator',snapshots=rows,actual_updates=2,resumed_updates=2,losses=losses,device='cpu',scaler_used=False,objective='synthetic utility regression; not task outcome labels')
    (D/'ALLOCATOR_RECOVERY.json').write_text(json.dumps(result,indent=2));print('ALLOCATOR PASS')
if __name__=='__main__':main()
