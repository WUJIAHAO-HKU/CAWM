from pathlib import Path
import json,sqlite3,hashlib
from engine import FIELDS,PHASES,ORIGIN
from storage import open_database
D=Path(__file__).resolve().parent
def write(n,obj):(D/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
def finalize():
    db=open_database(D);db.row_factory=sqlite3.Row
    models=[dict(r) for r in db.execute('SELECT * FROM models')]
    for r in models:r['definition']=json.loads(r.pop('definition_json'))
    write('MODEL_REGISTRY.json',models)
    with (D/'EPISODE_INDEX.jsonl').open('w',encoding='utf-8') as f:
        for r in db.execute('SELECT id,study,method,condition,case_index,model_id,model_sha256,reset_id,seed,success,outcome_json FROM episodes ORDER BY id'):
            x=dict(r);x['outcome']=json.loads(x.pop('outcome_json'));x['data_origin']=ORIGIN
            f.write(json.dumps(x,ensure_ascii=False)+'\n')
    write('NATIVE_EXECUTION_BINDINGS.json',dict(scope='Fields needed to replace synthetic fixtures with native experiment evidence',
      entries=[dict(model_id=r['id'],method=r['definition']['label'],native_checkpoint_sha256=None,native_training_run_id=None,
          missing=['model-specific checkpoint and training manifest','native evaluation episode IDs with raw observation/action traces'],
          extra_missing=['actual precision kernel/export binding and measured timings','learned allocator checkpoint and selected/executed configuration log'] if r['definition']['study'] in ('qat','allocation') else []) for r in models],
      resolution='Do not assign later component-probe checkpoint hashes as the historical generator of these episodes',
      available_component_fixtures=dict(local_manifest='../executable_bindings_v7/V6_COMPONENT_LINKS.json',
        remote_manifest='/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106/V6_COMPONENT_LINKS.json',
        role='later executable synthetic component probes; original episode generator unchanged')))
    write('SCHEMA.json',dict(storage='SQLite3; blobs are numpy NPZ, not pickle; metadata UTF8 JSON',
      data_origin=ORIGIN,episode_key='episodes.id',model_join='episodes.model_id -> models.id',
      reset_join='episodes.reset_id -> resets.id',metric_join='links.metric_id -> sources/metrics.jsonl record_id',
      paired_join='paired_trials withdrawal_episode and shear_episode -> episodes.id',
      time_alignment='trace.state[t] is post-action; initial_state_json is pre-action state[0]; time_s starts at 0.1',
      trace=dict(state=dict(shape='T x 12',fields=FIELDS),action=dict(shape='T x 5',fields=['dx_normalized','dy_normalized','dz_normalized','unused_yaw','aperture_delta_normalized'],translation_um_per_unit=20,aperture_um_per_unit=10),
        phase=dict(shape='T',values=PHASES),plan_index='last planning call index; repeated between decisions',
        force_diagnostic=dict(shape='T x 3',fields=['gap_nm','assumed_pull_nN','assumed_support_nN'],role='diagnostic only, not integrated force')), 
      plans=dict(actions='K x 5',predicted_state='K x H x 12; float32',scores='K',teacher_scores='K',selected='index in scores; action used at plan.step',profile='requested synthetic label, not native arithmetic dtype'),
      costs='component cost_relative = operation_units * fitted coefficient; no ms or measured hardware speedup',
      native_format_compatibility='Existing v4/v5 native loader fixtures retained separately. This SQLite layer adds relational provenance; it is not a fabricated native logger output.'))
    covpath=D.parent/'unified_compat_v5/PAPER_COVERAGE.json'
    if covpath.exists():
        cov=json.loads(covpath.read_text(encoding='utf-8'))
        mapping={'tab:syn_task2_main':['policy_comparison','ablation','qat','allocation'],
          'fig:task2_controls':['policy_comparison','ablation','qat','allocation','allocation_breakdown'],
          'tab:syn_abl':['ablation'],'tab:syn_qat':['qat'],'tab:syn_alloc':['allocation','allocation_breakdown']}
        metrics=[json.loads(x) for x in (D/'sources/metrics.jsonl').read_text(encoding='utf8').splitlines()]
        for r in cov:
            r['v6_metric_ids']=[m['record_id'] for m in metrics if m['study'] in mapping.get(r['id'],[]) and (r['id']!='tab:syn_task2_main' or m['metric']=='episode_success_percent')]
            r['v6_paired_query']='SELECT * FROM paired_trials' if r['id'] in ('fig:synthetic_release','tab:synthetic_release_pairs') else None
            r['retained_original_evidence']=not bool(r['v6_metric_ids'] or r['v6_paired_query'])
            r['link_scope']='synthetic quantitative panels only; figures/videos keep their original frame provenance'
        write('PAPER_EPISODE_LINKS.json',cov)
    write('VIDEO_BINDING.json',dict(original_frame_index='../unified_compat_v5/video/frame_data_index.jsonl',
      relation='v225 actual RGB and offline visualization traces retain original timestamps and hashes',
      new_synthetic_episodes_in_original_videos=False,video_to_new_episode_ids=[],
      reason='New quota-conditioned fixtures do not depict the original recorded camera frames',
      paired_illustrative_values='sources/pairs.json illustrative_pair is an authored example, not one of the 640 new scored pairs'))
    db.close()
    files=[p for p in D.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name not in ('FILES.json','REMOTE_VALIDATION.json')]
    write('FILES.json',dict(data_origin=ORIGIN,files=[dict(path=p.relative_to(D).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(files)]))
    print('indexed',len(files),'files')
if __name__=='__main__':finalize()
