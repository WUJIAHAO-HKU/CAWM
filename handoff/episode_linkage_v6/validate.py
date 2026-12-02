"""Replay every fixture episode and recompute every linked authored metric."""
from pathlib import Path
import sqlite3,json,hashlib,collections
import numpy as np
from engine import *
from storage import open_database
D=Path(__file__).resolve().parent

def validate():
    db=open_database(D);db.row_factory=sqlite3.Row
    checks=collections.Counter();failures=[]
    def check(test,kind,context):
        checks[kind]+=1
        if not test:failures.append(dict(kind=kind,context=context))
    check(db.execute('PRAGMA integrity_check').fetchone()[0]=='ok','sqlite_integrity','database')
    check(not db.execute('PRAGMA foreign_key_check').fetchall(),'foreign_keys','database')
    models={}
    for r in db.execute('SELECT * FROM models'):
        models[r['id']]=json.loads(r['definition_json']);check(stable_hash(models[r['id']])==r['sha256'],'model_hash',r['id'])
    resets={r['id']:json.loads(r['definition_json']) for r in db.execute('SELECT * FROM resets')}
    totals=collections.Counter();results={};ranking={};configs=collections.Counter()
    for r in db.execute('SELECT * FROM episodes ORDER BY id'):
        eid=r['id'];tr=unpack_trace(r['trace']);plans=unpack_plans(r['plans']);g=json.loads(r['generation_json']);case=resets[r['reset_id']];cfg=models[r['model_id']]
        check(hashlib.sha256(r['trace']).hexdigest()==r['trace_sha256'] and hashlib.sha256(r['plans']).hexdigest()==r['plans_sha256'],'payload_hash',eid)
        check(stable_hash(cfg)==r['model_sha256'] and cfg['label']==r['method'] and cfg['study']==r['study'],'model_binding',eid)
        check(cfg['native_checkpoint_sha256'] is None and g['data_origin']==ORIGIN and g['outcome_conditioned'],'origin',eid)
        check(r['seed']==case['seed'],'reset_seed',eid)
        expected_initial=initial(case,r['condition'],g['pair_member']);s=np.array(json.loads(r['initial_state_json']))
        check(np.array_equal(s,expected_initial),'reset_state',eid)
        persistent=r['condition']=='task2_persistent' or g['pair_member']=='shear'
        plan_steps={p['step']:p for p in plans}
        n=len(tr['state']);check(n==len(tr['action']) and np.allclose(tr['time_s'],np.arange(1,n+1)*DT),'time_alignment',eid)
        replay_ok=True;plan_ok=True
        for i,a in enumerate(tr['action']):
            phase=PHASES[tr['phase'][i]]
            if i in plan_steps:
                p=plan_steps[i];profile,H,K=budget(cfg,phase,p['candidate_index'])
                plan_ok &= (p['profile']==profile and p['H']==H and p['K']==K and p['selected']==int(np.argmax(p['scores'])) and len(p['scores'])==K)
                plan_ok &= np.allclose(s,p['initial_state'],rtol=0,atol=1e-7) and np.array_equal(a,np.array(p['actions'][p['selected']]))
                pred=p['predicted_state'];plan_ok &= pred.shape==(K,H,len(FIELDS)) and bool(np.isfinite(pred).all())
                # Regenerate each recorded imagined state from its candidate, using the same fixture kernel.
                for k,ca in enumerate(p['actions']):
                    q=s.copy()
                    for h in range(H):
                        q=transition(q,ca,persistent,case['friction'],case['attraction_scale'],phase=='release')
                        plan_ok &= bool(np.allclose(q,pred[k,h],rtol=0,atol=5e-5))
                configs[(r['study'],r['method'],profile,H,K)]+=1
            s=transition(s,a,persistent,case['friction'],case['attraction_scale'],g['pair_member']=='withdrawal' and phase=='release' and g['pair_action']=='shear')
            replay_ok &= np.array_equal(s,tr['state'][i])
        check(replay_ok,'action_transition_replay',eid);check(plan_ok,'candidate_and_budget_execution',eid)
        measured=score(tr,r['condition']);check(measured==json.loads(r['outcome_json']) and int(measured['success'])==r['success'],'endpoint_rescore',eid)
        results[eid]=measured;ranking[eid]=[(int(np.argmax(p['teacher_scores']))!=int(np.argmax(p['scores']))) for p in plans if p['ranking_eligible'] and not p['near_tie_mask']]
        totals['episodes']+=1;totals['control_steps']+=n;totals['planning_calls']+=len(plans)
        if totals['episodes']%500==0:print('replayed',totals['episodes'],flush=True)
    sources=[json.loads(x) for x in (D/'sources/metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    recomputed=[]
    for m in sources:
        ids=[x[0] for x in db.execute('SELECT episode_id FROM links WHERE metric_id=? ORDER BY episode_id',(m['record_id'],))]
        check(len(ids)==100 and len(set(ids))==100,'complete_metric_denominator',m['record_id'])
        metric=m['metric'];numerator=denominator=None
        if metric=='episode_success_percent':
            numerator=sum(results[e]['success'] for e in ids);denominator=len(ids);value=100*numerator/denominator
        elif metric=='order_reversal_percent':
            flags=[x for e in ids for x in ranking[e]];numerator=sum(flags);denominator=len(flags);value=100*numerator/denominator
            check(denominator==500,'ranking_denominator',m['record_id'])
        elif metric=='H10_position_error':
            errs=[]
            for f in db.execute('SELECT * FROM forecasts WHERE metric_id=?',(m['record_id'],)):
                z=unpack_trace(f['payload']);tr=unpack_trace(db.execute('SELECT trace FROM episodes WHERE id=?',(f['episode_id'],)).fetchone()[0])
                check(np.array_equal(z['target_um'],tr['state'][:10,:3]) and f['source_condition']=='unspecified','forecast_target_binding',f['episode_id'])
                errs.append(float(np.linalg.norm(z['prediction_um']-z['target_um'],axis=1).mean()))
            value=float(np.mean(errs));denominator=len(errs)
        else:
            rows=list(db.execute('SELECT c.* FROM costs c JOIN links l ON l.episode_id=c.episode_id WHERE l.metric_id=?',(m['record_id'],)))
            plan_keys=set((r['episode_id'],r['plan_index']) for r in rows)
            if m['study']=='allocation_breakdown':rows=[r for r in rows if r['component']==metric]
            check(all(abs(r['operation_units']*r['coefficient']-r['cost_relative'])<1e-12 for r in rows),'cost_accounting',m['record_id'])
            value=sum(r['cost_relative'] for r in rows)/len(plan_keys);denominator=len(plan_keys)
        check(abs(value-m['value'])<1e-8,'authored_metric_match',m['record_id'])
        recomputed.append(dict(metric_id=m['record_id'],study=m['study'],method=m['method'],condition=m['condition'],metric=metric,value=value,authored_value=m['value'],numerator=numerator,denominator=denominator,episode_ids=ids,unit=m['unit'],data_origin=ORIGIN,paper_scope=m.get('paper_scope')))
    pairsource=json.loads((D/'sources/pairs.json').read_text());paired=[]
    for method,counts in pairsource['methods'].items():
        for split,expected in zip(pairsource['splits'],counts):
            actual=[0]*4;ids=[]
            for p in db.execute('SELECT * FROM paired_trials WHERE method=? AND split=?',(method,split)):
                ew,es=p['withdrawal_episode'],p['shear_episode'];a=results[ew]['success'];b=results[es]['success'];cat=0 if a and b else 1 if a else 2 if b else 3
                actual[cat]+=1;ids.append(p['id']);check(cat==p['category'],'paired_endpoint_category',p['id'])
                er=db.execute('SELECT reset_id,initial_state_json FROM episodes WHERE id=?',(ew,)).fetchone();sr=db.execute('SELECT reset_id,initial_state_json FROM episodes WHERE id=?',(es,)).fetchone()
                check(er['reset_id']==sr['reset_id'] and np.array_equal(json.loads(er['initial_state_json'])[:7],json.loads(sr['initial_state_json'])[:7]),'paired_observation_matching',p['id'])
                case=resets[er['reset_id']]
                heldout=case['attraction_scale']>1.2 if split==pairsource['splits'][0] else case['friction']>.6
                check(heldout,'synthetic_heldout_parameter',p['id'])
            check(actual==expected and len(ids)==64,'paired_count_match',method+'/'+split)
            paired.append(dict(method=method,split=split,counts=actual,pairs=64,pair_ids=ids,data_origin=ORIGIN))
    # Intervention sanity test: withholding gripper closure prevents lift.
    row=db.execute("SELECT * FROM episodes WHERE study='ablation' AND method LIKE 'M0%' AND condition='task2_persistent' AND success=1 LIMIT 1").fetchone()
    tr=unpack_trace(row['trace']);case=resets[row['reset_id']];s=np.array(json.loads(row['initial_state_json']));z=[]
    for a in tr['action']:
        altered=a.copy();altered[4]=max(0,altered[4]);s=transition(s,altered,True,case['friction'],case['attraction_scale']);z.append(s[2])
    check(max(z)<=25 and tr['state'][:,2].max()>25,'intervention_no_closure_no_lift',row['id'])
    report=dict(data_origin=ORIGIN,status='PASS' if not failures else 'FAIL',totals=dict(totals),checks=sum(checks.values()),checks_by_type=dict(checks),failures=failures,
      metrics_recomputed=len(recomputed),paired_groups_recomputed=len(paired),
      evidence_scope='Replay and internal consistency of authored-target-conditioned synthetic execution',
      native_QAWM_run_verified=False,native_ablation_attribution_verified=False,QAT_kernel_speedup_verified=False,learned_allocator_verified=False,
      calibrated_vdW_verified=False,independent_generalization_evidence=False)
    out=D/'reports';out.mkdir(exist_ok=True)
    for name,obj in [('SUMMARY.json',report),('RECOMPUTED_METRICS.json',recomputed),('RECOMPUTED_PAIRS.json',paired),('EXECUTED_CONFIGURATIONS.json',[dict(study=k[0],method=k[1],profile=k[2],H=k[3],K=k[4],planning_calls=v) for k,v in configs.items()])]:
        (out/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2));db.close()
    if failures:raise SystemExit(1)
if __name__=='__main__':validate()
