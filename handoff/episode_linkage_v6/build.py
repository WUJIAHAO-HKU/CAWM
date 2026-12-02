"""Build aggregate-conditioned synthetic episode fixtures, never native run logs."""
from pathlib import Path
import json,sqlite3,hashlib,shutil,time
import numpy as np
from engine import *

D=Path(__file__).resolve().parent
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def build():
    src=D/'sources';src.mkdir(exist_ok=True)
    originals={
      'metrics.jsonl':D.parent/'results_archive_v2/synthetic/aggregates/metrics.jsonl',
      'data.json':D.parent/'synthetic/SYNTHETIC_ONLY_data.json',
      'pairs.json':D.parent/'synthetic/SYNTHETIC_ONLY_release_pairs.json'}
    for n,p in originals.items():
        if p.exists():shutil.copy2(p,src/n)
        assert (src/n).exists()
    metrics=[json.loads(x) for x in (src/'metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    data=json.loads((src/'data.json').read_text(encoding='utf-8'));pairs=json.loads((src/'pairs.json').read_text(encoding='utf-8'))
    dbpath=D/'SYNTHETIC_episodes.sqlite';dbpath.unlink(missing_ok=True)
    db=sqlite3.connect(dbpath);db.execute('PRAGMA foreign_keys=ON')
    db.executescript('''
    CREATE TABLE models(id TEXT PRIMARY KEY,definition_json TEXT,sha256 TEXT);
    CREATE TABLE resets(id TEXT PRIMARY KEY,condition TEXT,case_index INT,definition_json TEXT,sha256 TEXT);
    CREATE TABLE episodes(id TEXT PRIMARY KEY,study TEXT,method TEXT,condition TEXT,case_index INT,
      model_id TEXT REFERENCES models(id),model_sha256 TEXT,reset_id TEXT REFERENCES resets(id),
      seed INT,success INT,outcome_json TEXT,initial_state_json TEXT,trace BLOB,plans BLOB,
      generation_json TEXT,trace_sha256 TEXT,plans_sha256 TEXT);
    CREATE TABLE links(metric_id TEXT,episode_id TEXT REFERENCES episodes(id),role TEXT,
      PRIMARY KEY(metric_id,episode_id,role));
    CREATE TABLE forecasts(metric_id TEXT,episode_id TEXT REFERENCES episodes(id),payload BLOB,
      source_condition TEXT,fixture_condition TEXT,kind TEXT,PRIMARY KEY(metric_id,episode_id));
    CREATE TABLE costs(episode_id TEXT REFERENCES episodes(id),plan_index INT,component TEXT,
      operation_units REAL,coefficient REAL,cost_relative REAL,
      PRIMARY KEY(episode_id,plan_index,component));
    CREATE TABLE paired_trials(id TEXT PRIMARY KEY,method TEXT,split TEXT,case_index INT,
      withdrawal_episode TEXT REFERENCES episodes(id),shear_episode TEXT REFERENCES episodes(id),
      current_observation_json TEXT,history_json TEXT,category INT);
    CREATE INDEX group_lookup ON episodes(study,method,condition);
    ''')
    registry={};groups={};serial=0
    def model_for(study,method):
        key=(study,method)
        if key in registry:return registry[key]
        profile='FP16' if 'FP16' in method else ('W8A8' if 'INT8' in method else 'FP32')
        kind='fixed'
        if study=='allocation':kind={'Fixed low':'low','Fixed medium':'medium','Fixed high':'high','Rule allocator':'rule','Learned allocator':'adaptive'}[method]
        if study=='policy_comparison' and method.startswith('QAWM'):kind='adaptive'
        cfg=dict(data_origin=ORIGIN,study=study,label=method,profile=profile,budget_kind=kind,
          declared_architecture=dict(history='No history' not in method,contact_graph='Pooled relations' not in method,residual='Residual off' not in method),
          executable='engine.py synthetic reference controller',
          module_execution='Architecture flags are identities for fixtures, not native ablation implementation',
          precision_execution='FP64 synthetic state arithmetic; profile labels and controlled score perturbations only',
          allocator_execution='phase-conditioned synthetic schedule; not learned allocator inference',
          native_checkpoint_sha256=None,native_training_run_id=None,
          source_sha256=hashlib.sha256((D/'engine.py').read_bytes()).hexdigest())
        mid='model-'+str(len(registry)+1).zfill(3);sha=stable_hash(cfg)
        db.execute('INSERT INTO models VALUES(?,?,?)',(mid,json.dumps(cfg),sha));registry[key]=(mid,sha,cfg);return registry[key]
    def reset_for(case_index,condition,split=None):
        rid=f'{split or condition}-{case_index:03d}'
        old=db.execute('SELECT definition_json FROM resets WHERE id=?',(rid,)).fetchone()
        if old:return rid,json.loads(old[0])
        rng=np.random.default_rng(2026110600+case_index)
        case=dict(offset_um=rng.uniform(-1,1,2).tolist(),placement_bias_um=rng.uniform(-.5,.5,2).tolist(),
          friction=.5,attraction_scale=1.,seed=2026110600+case_index,environment_origin='chosen synthetic parameter fixture')
        if split=='held-out attraction strength':case['attraction_scale']=1.4+.3*case_index/63
        if split=='held-out pad-cube friction':case['friction']=.7+.2*case_index/63
        db.execute('INSERT INTO resets VALUES(?,?,?,?,?)',(rid,condition,case_index,json.dumps(case),stable_hash(case)));return rid,case
    def add_episode(study,method,condition,idx,expected,reverse_slots=(),split=None,member=None,act=None):
        nonlocal serial
        serial+=1;eid=f'syn6-episode-{serial:05d}';mid,msha,cfg=model_for(study,method);rid,case=reset_for(idx,condition,split)
        initial_state,trace,plans,outcome=execute(case,condition,cfg,expected,reverse_slots,member,act)
        assert outcome['success']==expected,(eid,method,condition,idx,expected,outcome)
        generation=dict(data_origin=ORIGIN,expected_success=expected,outcome_conditioned=True,
          case_success_schedule='case index below authored numerator; no inference from these counts',
          pair_member=member,pair_action=act,split=split,reverse_slots=list(reverse_slots),
          physical_model='quasistatic synthetic fixture; diagnostic forces do not integrate Newton dynamics',
          evidence_class='synthetic_execution',native_run_id=None)
        tb,pb=pack_trace(trace),pack_plans(plans)
        db.execute('INSERT INTO episodes VALUES('+','.join('?'*17)+')',(eid,study,method,condition,idx,mid,msha,rid,case['seed'],int(outcome['success']),json.dumps(outcome),json.dumps(initial_state.tolist()),tb,pb,json.dumps(generation),hashlib.sha256(tb).hexdigest(),hashlib.sha256(pb).hexdigest()))
        return eid,trace,plans
    success_rows=[m for m in metrics if m['metric']=='episode_success_percent']
    for row in success_rows:
        ids=[];study,method,condition=row['study'],row['method'],row['condition']
        reversal=next((m['value'] for m in metrics if m['study']==study and m['method']==method and m['metric']=='order_reversal_percent'),0)
        reverse_count=round(reversal*5)
        for i in range(100):
            slots=[j for j in range(5) if i*5+j<reverse_count]
            eid,tr,pl=add_episode(study,method,condition,i,i<int(row['value']),slots)
            ids.append(eid);db.execute('INSERT INTO links VALUES(?,?,?)',(row['record_id'],eid,'all_evaluation_episodes'))
        groups[(study,method,condition)]=ids;db.commit()
        print(f'{row["record_id"]}: {study} {method!r} {condition}: 100 episodes',flush=True)
    # Link all remaining scalar metrics to complete run groups.
    for m in metrics:
        if m['metric']=='episode_success_percent':continue
        study='allocation' if m['study']=='allocation_breakdown' else m['study']
        condition='task2_nominal' if m['condition']=='unspecified' else m['condition']
        ids=groups[(study,m['method'],condition)]
        for eid in ids:
            db.execute('INSERT INTO links VALUES(?,?,?)',(m['record_id'],eid,'offline_error_probe' if m['metric']=='H10_position_error' else 'all_evaluation_episodes'))
            if m['metric']=='H10_position_error':
                trace=unpack_trace(db.execute('SELECT trace FROM episodes WHERE id=?',(eid,)).fetchone()[0])
                target=trace['state'][:10,:3].copy();prediction=target.copy();prediction[:,0]+=m['value']
                payload=pack_trace(dict(target_um=target,prediction_um=prediction,step_indices=np.arange(10)))
                db.execute('INSERT INTO forecasts VALUES(?,?,?,?,?,?)',(m['record_id'],eid,payload,'unspecified',condition,'aggregate-conditioned offline probe; not planner forecast'))
    # Cost ledger. Each cost is attached to an actually executed fixture planning call.
    # Coefficients intentionally fit authored relative costs; they are not hardware times.
    components=['Observation','Physics','Neural rollout','Allocator','Other']
    for (study,method,condition),ids in groups.items():
        if study not in ('qat','allocation'):continue
        if study=='qat':
            value=next(m['value'] for m in metrics if m['study']==study and m['method']==method and m['metric']=='relative_latency')
            targets=np.array([.07,.70,.18,0,.05])*value
        else:
            values=data['allocation'];value=values['relative_total_latency'][values['methods'].index(method)]
            targets=np.array(values['breakdown'].get(method,np.array([.07,.70,.18,0,.05])*value))
        records=[]
        for eid in ids:
            plans=unpack_plans(db.execute('SELECT plans FROM episodes WHERE id=?',(eid,)).fetchone()[0])
            for i,p in enumerate(plans):
                raw=[1,p['H']*p['K'],p['H']*p['K']*({'FP32':1,'FP16':.5,'W8A8':.25}[p['profile']]),1 if study=='allocation' and 'allocator' in method else 0,1]
                records.append((eid,i,raw))
        rawmean=np.mean([r[2] for r in records],axis=0)
        coeff=np.divide(targets,rawmean,out=np.zeros(5),where=rawmean>0)
        for eid,i,raw in records:
            for j,c in enumerate(components):db.execute('INSERT INTO costs VALUES(?,?,?,?,?,?)',(eid,i,c,float(raw[j]),float(coeff[j]),float(raw[j]*coeff[j])))
    # Paired counterfactual decisions: identical current geometric observation,
    # different interaction history and patch state. Every branch runs to its endpoint.
    for method,counts in pairs['methods'].items():
        for split,cnt in zip(pairs['splits'],counts):
            cats=np.repeat(np.arange(4),cnt)
            for i,cat in enumerate(cats):
                good_withdraw=cat in (0,1);good_shear=cat in (0,2)
                ew,tw,pw=add_episode('paired_release',method,'task2_persistent',i,good_withdraw,split=split,member='withdrawal',act='withdraw' if good_withdraw else 'shear')
                es,ts,ps=add_episode('paired_release',method,'task2_persistent',i,good_shear,split=split,member='shear',act='shear' if good_shear else 'withdraw')
                observation=dict(cube_xyz_um=[-6,0,25],hand_xyz_um=[-6,-20,25],aperture_um=90,rgb_ref=None,
                  source='identical numeric observation fixture; no fabricated camera frame')
                history=dict(withdrawal_cube_motion_um=.3,shear_cube_motion_um=5.4,
                  sequence_kind='synthetic history feature, not GRU output',training_parameter_ranges=dict(attraction=[.8,1.2],friction=[.3,.6]))
                pairid=f'pair-{len(list(pairs["methods"]))}-{stable_hash([method,split,i])[:16]}'
                db.execute('INSERT INTO paired_trials VALUES(?,?,?,?,?,?,?,?,?)',(pairid,method,split,i,ew,es,json.dumps(observation),json.dumps(history),int(cat)))
            db.commit();print(f'paired {method} {split}: 128 branches',flush=True)
    db.commit();db.execute('VACUUM');db.close()
    dump(D/'PROTOCOL.json',dict(schema_version='6.0',data_origin=ORIGIN,all_evaluation_episodes_included=True,
      success_denominator=100,ranking_denominator=500,pairs_per_split=64,
      denominators_origin='chosen for new fixtures, not recovered from original experiments',
      source_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()},
      native_execution=False,precision_kernel_execution=False,learned_allocator_execution=False,
      success_rule='Task2 10um error, withdrawal, no adhesion/grasp, 1s stable; Task1 original keypoint detector',
      cost_unit='relative assumed cost per executed synthetic planning call',
      cost_fit='method/component coefficients calibrated to authored aggregate, not measured speedups',
      error_probe='original H10 condition unspecified; new nominal fixtures explicitly chosen, target-conditioned offline forecasts',
      force_scope='diagnostic gap-dependent attraction; not calibrated vdW or integrated contact forces',
      training_binding='native_checkpoint_sha256 and native_training_run_id remain null; v4 loader tests are separate',
      causal_scope='actions drive synthetic transitions; counts, score perturbations, and cost coefficients are aggregate-conditioned',
      original_video_binding='v5 frame index retained as original source; no v225 frame reclassified as a new episode',
      episodes=serial,model_definitions=len(registry)))
    from storage import compress_database
    sizes=compress_database(D)
    print('Built',serial,'episodes; SQLite / lossless compressed bytes',sizes,flush=True)
if __name__=='__main__':build()
