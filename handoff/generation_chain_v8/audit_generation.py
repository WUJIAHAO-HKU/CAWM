"""Recompute the new synthetic chain from recorded decisions, not target metrics."""
from pathlib import Path
import argparse,collections,hashlib,importlib.util,json,sys
import numpy as np
from lineage import canonical,sha,unpack_record
from validate_chain import validate

POLICIES=('M0_fp32','A1_fp32','A2_fp32','A3_fp32','contact_fp16','ordinary_int8','contact_int8','adaptive_contact')
CONDITIONS=('nominal','persistent','heldout_attraction','heldout_friction','pair_free','pair_sticky')

def load_engine(path):
    spec=importlib.util.spec_from_file_location('fixture_engine',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class RecordedNumpy1Action(np.ndarray):
    """Preserve NumPy 1 scalar promotion when replaying with NumPy 2.

    The recorded server multiplies float32 array slices in float32, but a
    float32 scalar times Python 10.0 in float64. NumPy 2 changes the latter.
    """
    def __getitem__(self,key):
        value=super().__getitem__(key)
        return float(value) if isinstance(value,np.floating) else value.view(np.ndarray) if isinstance(value,np.ndarray) else value

def verify_arrays(root,row):
    if not row['payload']:return 0
    n=0
    with np.load(root/row['payload']['path'],allow_pickle=False) as arrays:
        seen=set()
        def walk(x):
            nonlocal n
            if isinstance(x,dict):
                if set(x)=={'array','dtype','shape','sha256'}:
                    a=arrays[x['array']];seen.add(x['array']);n+=1
                    assert str(a.dtype)==x['dtype'] and list(a.shape)==x['shape']
                    assert hashlib.sha256(a.tobytes()).hexdigest()==x['sha256']
                else:
                    for v in x.values():walk(v)
            elif isinstance(x,list):
                for v in x:walk(v)
        walk(row['data']);assert seen==set(arrays.files)
    return n

def audit_run(root,engine):
    validate(root);manifest=json.loads((root/'manifest.json').read_text());result=json.loads((root/'result.json').read_text())
    assert manifest['data_origin']=='synthetic_closed_loop_execution'
    assert not manifest['quotas_or_expected_success_used'] and not result['quotas_used']
    assert result['completed_evaluation'] and not result['formal_result']
    assert result['checkpoint_sha256']==manifest['checkpoint']['sha256']
    rows=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
    assert result['chain_tail']==rows[-1]['sha256'] and result['events']==len(rows)
    assert sha(root/'manifest.json')==rows[0]['data']['manifest']['sha256']
    loaded=next(r for r in rows if r['kind']=='loaded_model');endpoint=next(r for r in rows if r['kind']=='endpoint_scoring')
    assert sha(root/'trajectory.npz')==endpoint['data']['trace']['sha256']
    assert canonical(endpoint['data']['outcome'])==canonical(result['outcome'])
    assert all(rows[-1]['data']['result'][k]==v for k,v in result.items() if k not in ('chain_tail','events'))
    by_step=collections.defaultdict(dict);arrays=0;previous=None;previous_action=np.zeros(5)
    states=[];actions=[];phases=[];bindings=[];profiles=collections.Counter();kernels=collections.Counter();score_errors=[];transition_errors=[]
    for row in rows:
        arrays+=verify_arrays(root,row)
        if row['control'] is not None:by_step[row['control']][row['kind']]=(row,unpack_record(root,row))
    assert sorted(by_step)==list(range(result['executed_controls']))
    state=np.array(manifest['initial_state']);case=manifest['case'];persistent=manifest['condition'] not in ('nominal','pair_free')
    for step,record in sorted(by_step.items()):
        orow,obs=record['public_observation'];drow,decision=record['policy_decision'];erow,env=record['environment_transition'];brow,belief=record['posterior_belief']
        assert np.array_equal(obs['synthetic_state'],state)
        assert np.array_equal(obs['previous_action'],previous_action)
        assert orow['parents']==([previous] if previous else [])
        if step:assert np.array_equal(obs['rgb'],last_env['next_public_observation']['rgb'])
        assert brow['parents']==[orow['event_id']]
        p=decision['planner_record'];phase=p['phase'];action=decision['action']
        assert np.array_equal(action,p['returned_sequence'][0])
        assert np.array_equal(action,env['executed_action'])
        assert erow['parents']==[drow['event_id']]
        link=dict(control=step,observation=orow['event_id'],belief=brow['event_id'],decision=drow['event_id'],environment=erow['event_id'])
        if phase!='observe':
            rrow,r=record['world_model_rollout'];cfg=r['configuration'];K,H=cfg['candidates'],cfg['horizon']
            assert cfg==p['configuration'] and r['candidates'].shape==(K,H,5)
            assert r['predicted_states'].shape==(K,H,12) and r['neural_rewards'].shape==(K,H)
            assert drow['parents']==[orow['event_id'],rrow['event_id']]
            goals=np.repeat(p['goal'][None],K,0)
            if phase=='release':goals[:K//2]=state[3:6]+[0,0,80];goals[K//2:]=state[3:6]+[8,0,-8]
            ap=48 if phase in ('close','lift','transport','lower') else 90
            scores=np.zeros(K,np.float32);predict=np.repeat(state[None],K,0);rng=np.random.default_rng(case['seed']+step)
            for j in range(H):
                candidates=np.stack([engine.action_to(s,g,ap) for s,g in zip(predict,goals)])
                noise=rng.normal(0,.045,(K,5));noise[:,3]=0;noise[0]=0;noise[K//2]=0;candidates=np.clip(candidates+noise,-1,1)
                assert np.allclose(candidates,r['candidates'][:,j],atol=2e-6,rtol=1e-6)
                predicted=np.stack([engine.transition(s,a,persistent,.5,1.,push_free=phase=='release') for s,a in zip(predict,candidates)])
                residual=r['residual_outputs'][:,j,:3]
                predicted[:,:3]+=np.tanh(residual)*.05*((predicted[:,7]+predicted[:,8])>0)[:,None]
                predicted[:,2]=np.maximum(25,predicted[:,2]);assert np.allclose(predicted,r['predicted_states'][:,j],atol=2e-5,rtol=1e-6)
                predict=r['predicted_states'][:,j]
                hand_error=np.linalg.norm(predict[:,3:6]-goals,axis=1)/150+np.abs(predict[:,6]-ap)/100
                cost=np.linalg.norm(predict[:,:3]-[0,0,25],axis=1)/25+2*predict[:,8]+.1*hand_error if phase=='release' else hand_error
                scores+=np.float32(.99**j)*(np.float32(.05)*r['neural_rewards'][:,j]-cost.astype(np.float32))
            error=float(np.max(np.abs(scores-p['scores'])));score_errors.append(error)
            assert np.allclose(scores,p['scores'],atol=3e-6,rtol=2e-6)
            weights=np.exp((p['scores']-p['scores'].max())/np.float32(.02));weights/=weights.sum()
            assert np.allclose(weights,p['MPPI_weights'],atol=2e-6,rtol=2e-5)
            assert np.allclose((r['candidates']*p['MPPI_weights'][:,None,None]).sum(0),p['returned_sequence'],atol=2e-6)
            assert p['highest_score_sample']==int(np.argmax(p['scores']))
            if manifest['policy']=='adaptive_contact':assert p['allocation']['kind']=='learned_utility'
            profiles[str((cfg['profile'],H,K))]+=1;kernels.update(p['kernel_calls'])
            link.update(rollout=rrow['event_id'],configuration=cfg,checkpoint_sha256=result['checkpoint_sha256'])
        else:assert np.array_equal(action,np.zeros(5))
        state=engine.transition(state,action.view(RecordedNumpy1Action),persistent,case['friction'],case['attraction_scale'],push_free=phase=='release')
        actual=env['next_public_observation']['synthetic_state'];transition_errors.append(float(np.max(np.abs(state-actual))))
        # Different NumPy/BLAS builds differ by a few float64 ULPs in norms.
        assert np.allclose(state,actual,atol=1e-9,rtol=0)
        state=actual.copy()
        states.append(state.copy());actions.append(action.copy());phases.append(engine.PHASES.index(phase));previous=erow['event_id'];previous_action=action;last_env=env;bindings.append(link)
    trace=dict(state=np.array(states),action=np.array(actions),phase=np.array(phases),time_s=np.arange(1,len(states)+1)*.1)
    with np.load(root/'trajectory.npz') as f:
        for k,a in trace.items():assert np.array_equal(a,f[k])
    outcome=engine.score(trace,'task2_persistent' if persistent else 'task2_nominal');pair=manifest['task']=='paired_release'
    lifted=bool(trace['state'][:,2].max()-25>=20);grasped=bool((trace['state'][:,7]>.5).any())
    outcome['success']=bool(outcome['success'] and (pair or lifted and grasped));outcome.update(require_lift=not pair,lifted=lifted,grasped_once=grasped)
    assert outcome.keys()==result['outcome'].keys()
    for k,v in outcome.items():
        if isinstance(v,float):assert abs(v-result['outcome'][k])<1e-9,(k,v,result['outcome'][k])
        else:assert v==result['outcome'][k],k
    return dict(run_id=result['run_id'],policy=result['policy'],condition=result['condition'],task=result['task'],success=outcome['success'],
      controls=len(states),arrays=arrays,plans=len(score_errors),max_score_recompute_error=max(score_errors,default=0),
      max_transition_recompute_error_um=max(transition_errors,default=0),
      checkpoint=manifest['checkpoint'],allocator=manifest['allocator'],loaded_model_event=loaded['event_id'],endpoint_scoring_event=endpoint['event_id'],
      source_bindings={k:manifest[k] for k in ('runner','controller','environment','capture_implementation')},
      profiles=dict(profiles),kernel_calls=dict(kernels),events=bindings,final_error_um=outcome['final_error_um'])

def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--engine',type=Path,default=Path('/root/blockdata/qawm-paper-results/episode-linkage-v6-20261106/engine.py'));a=p.parse_args()
    engine=load_engine(a.engine);runs=[]
    for policy in POLICIES:
        for condition in CONDITIONS:
            root=a.root/f'v8-{policy}-{condition}';runs.append(audit_run(root,engine))
    aggregate=[]
    for policy in POLICIES:
        for task in ('pick_place','paired_release'):
            cohort=[r for r in runs if r['policy']==policy and r['task']==task]
            aggregate.append(dict(policy=policy,task=task,successes=sum(r['success'] for r in cohort),episodes=len(cohort),run_ids=[r['run_id'] for r in cohort]))
    report=dict(data_origin='synthetic_closed_loop_execution',status='PASS',episodes=len(runs),controls=sum(r['controls'] for r in runs),
      plans=sum(r['plans'] for r in runs),arrays_verified=sum(r['arrays'] for r in runs),aggregates=aggregate,
      old_authored_metrics_regenerated=False,formal_paper_performance=False,
      scope='Native neural fixture components in synthetic goal controller and quasistatic environment; complete new episode denominator, no prescribed outcomes.')
    (a.root/'GENERATION_BINDINGS.json').write_bytes(canonical(dict(data_origin='synthetic_closed_loop_execution',runs=runs)))
    (a.root/'RECOMPUTED_RESULTS.json').write_bytes(canonical(report));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
