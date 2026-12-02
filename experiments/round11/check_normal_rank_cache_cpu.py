"""Check exact rank reuse, invalidation and retained detached semantics on CPU."""
from pathlib import Path
import json
import sys
import time

import torch
from normal_rank_cache_candidate import RankCache


def main():
    torch.set_num_threads(2)
    source=Path('/opt/qawm-contact/round11/integrated-release-v7-margin2')
    sys.path.insert(0,str(source))
    cache=RankCache()
    generator=torch.Generator().manual_seed(2026110201)
    checks=[]
    for dtype in [torch.float32,torch.float64]:
        for batch in [1,4,16]:
            n=torch.randn(batch,10,3,dtype=dtype,generator=generator,requires_grad=True)
            r=torch.randn(batch,10,3,dtype=dtype,generator=generator,requires_grad=True)*25e-6
            metric=torch.tensor([1.,1.,1.,6.,6.,6.],dtype=dtype)
            first=cache.values(n,r,50e-6,metric,10)
            same=cache.values(n.clone(),r.clone(),50e-6,metric,10)
            assert all(torch.equal(a,b) and not b.requires_grad for a,b in zip(first,same))
            misses=cache.stats['misses']
            changed=n.detach().clone();changed[0,0,0]+=1
            different=cache.values(changed,r,50e-6,metric,10)
            assert cache.stats['misses']==misses+1
            recomputed=cache.values(changed,r,50e-6,metric,10,enabled=False)
            assert all(torch.equal(a,b) for a,b in zip(different,recomputed))
            # Reusing the same storage after mutation must not reuse stale ranks.
            changed[0,1,0]+=1;misses=cache.stats['misses']
            mutated=cache.values(changed,r,50e-6,metric,10)
            assert cache.stats['misses']==misses+1
            assert all(torch.equal(a,b) for a,b in zip(mutated,cache.values(changed,r,50e-6,metric,10,enabled=False)))
            checks.append(dict(dtype=str(dtype),batch=batch,exact_values=True,mutated_storage_invalidated=True,
                original_rank_stopgradient_preserved=True))
    result=dict(phase='complete',checks=checks,statistics=cache.stats,
                native_GPU_or_full_MPPI_admitted=False,epoch=time.time())
    Path(__file__).with_name('CPU_PROOF.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__=='__main__':
    main()
