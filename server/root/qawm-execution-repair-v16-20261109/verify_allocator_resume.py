"""Re-execute the final optimizer update from its preceding saved state."""
from pathlib import Path
import gzip,json,sys
import torch
from runtime import D,LD,sha
sys.path.insert(0,str(LD))
from learned_allocator import UtilityRegressor

def main():
    torch.set_num_threads(1)
    d=D/'allocator_training'
    with gzip.open(d/'step-0599.pt.gz','rb') as f:before=torch.load(f,map_location='cpu',weights_only=False)
    with gzip.open(d/'step-0600.pt.gz','rb') as f:after=torch.load(f,map_location='cpu',weights_only=False)
    t=torch.load(d/'training_tensors.pt',map_location='cpu',weights_only=False)
    model=UtilityRegressor();model.load_state_dict(before['model']);torch.set_rng_state(before['rng'])
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-3);optimizer.load_state_dict(before['optimizer'])
    optimizer.zero_grad();loss=torch.nn.functional.smooth_l1_loss(model(t['features'],t['config_features']),t['utility']);loss.backward();optimizer.step()
    exact=all(torch.equal(v,after['model'][k]) for k,v in model.state_dict().items())
    def equal(a,b):
        if torch.is_tensor(a):return torch.equal(a,b)
        if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        return a==b
    opt=equal(optimizer.state_dict(),after['optimizer'])
    artifact=torch.load(D/'utility.pt',map_location='cpu',weights_only=False)
    binding=all(torch.equal(v,artifact['state_dict'][k]) for k,v in model.state_dict().items())
    report=dict(schema='actual-optimizer-resume-v16',passed=exact and opt and binding,
      model_bitwise_equal=exact,optimizer_bitwise_equal=opt,deployed_weights_equal=binding,
      snapshots=len(list(d.glob('step-*.pt.gz'))),checkpoint_sha256=sha(D/'utility.pt'),loss=float(loss.detach()))
    (D/'ALLOCATOR_RESUME.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))
    if not report['passed']:raise RuntimeError('Optimizer restoration mismatch')

if __name__=='__main__':main()
