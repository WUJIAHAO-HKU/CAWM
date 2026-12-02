"""Reload saved checkpoints and replay representative complete synthetic episodes."""
from pathlib import Path
import argparse,gc,json
import numpy as np
import torch
from synthetic_policy import SyntheticPolicy,POLICIES
from lineage import canonical,parameter_digest,sha,unpack_record

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();torch.set_num_threads(1);torch.manual_seed(808)
    selected=[(name,'persistent') for name in POLICIES]
    selected += [('M0_fp32',c) for c in ('pair_free','pair_sticky')]
    selected += [('adaptive_contact',c) for c in ('nominal','heldout_attraction','heldout_friction','pair_free','pair_sticky')]
    results=[];max_error=0.
    for name,condition in selected:
        root=a.root/f'v8-{name}-{condition}';manifest=json.loads((root/'manifest.json').read_text());policy=SyntheticPolicy(name);policy.reset()
        for key in ('checkpoint','controller','runner','environment','allocator'):
            b=manifest[key]
            if b:assert sha(b['path'])==b['sha256'],key
        initial=parameter_digest(policy.model);rows=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()];observations=0;plans=0
        for row in rows:
            data=unpack_record(root,row)
            if row['kind']=='loaded_model':assert data['parameter_digest']==initial
            elif row['kind']=='public_observation':
                state=data['synthetic_state'];rgb,belief=policy.observe(state)
                assert np.array_equal(rgb,data['rgb']);observations+=1
            elif row['kind']=='posterior_belief':
                for key in ('hidden','nodes','edges','event_logits','orientation_raw','visibility_logits'):
                    value=belief[key].cpu().numpy();err=float(np.max(np.abs(value-data[key])));max_error=max(max_error,err)
                    assert np.allclose(value,data[key],atol=2e-6,rtol=2e-5),(root.name,key,err)
            elif row['kind']=='world_model_rollout':rollout=data
            elif row['kind']=='policy_decision':
                record=data['planner_record'];phase=record['phase']
                if phase=='observe':policy.previous_action=data['action'].copy();continue
                ap=48 if phase in ('close','lift','transport','lower') else 90
                action,record2=policy.plan(state,record['goal'],ap,phase,condition not in ('nominal','pair_free'),manifest['case']['seed']+row['control'])
                assert record2['configuration']==record['configuration'] and record2['kernel_calls']==record['kernel_calls']
                for key in ('candidates','predicted_states','neural_rewards','event_probabilities','residual_outputs','scores','MPPI_weights','returned_sequence'):
                    x=record2[key];x=x.cpu().numpy() if hasattr(x,'cpu') else x;y=rollout[key] if key in rollout else record[key]
                    err=float(np.max(np.abs(x-y)));max_error=max(max_error,err)
                    assert np.allclose(x,y,atol=2e-5,rtol=2e-5),(root.name,row['control'],key,err)
                if name=='adaptive_contact':
                    # Serialized feature and utility outputs come from original select().
                    for key in ('feature',):
                        x=record2['allocation'][key];x=x.cpu().numpy() if hasattr(x,'cpu') else np.asarray(x)
                        y=record['allocation'][key]
                        assert np.allclose(x,y,atol=2e-6,rtol=2e-5),key
                    u=record2['allocation']['utilities'];v=record['allocation']['utilities'];assert u.keys()==v.keys()
                    assert all(abs(u[k]-v[k])<2e-6 for k in u)
                    assert record2['configuration']['id']==max(u,key=u.get)
                assert np.allclose(action,data['action'],atol=2e-6);plans+=1
        assert parameter_digest(policy.model)==initial
        results.append(dict(run_id=root.name,observations=observations,plans=plans,status='PASS'));print(json.dumps(results[-1]),flush=True)
        del policy;gc.collect();torch.cuda.empty_cache()
    report=dict(status='PASS',scope='checkpoint reload + native neural component and learned allocator replay in synthetic adapter',
      full_episodes_replayed=len(results),observations=sum(r['observations'] for r in results),plans=sum(r['plans'] for r in results),max_absolute_difference=max_error,runs=results)
    (a.root/'NEURAL_REPLAY.json').write_bytes(canonical(report));print(json.dumps(report))
if __name__=='__main__':main()
