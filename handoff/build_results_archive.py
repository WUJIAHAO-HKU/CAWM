"""Package authored examples without manufacturing experimental observations."""
from pathlib import Path
import json, shutil, hashlib, datetime

D = Path(__file__).resolve().parent
P = D.parent/'qawm-contact-paper-cvpr2026'
R = D/'results_archive_v1'

def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')

def build():
    for name in ['synthetic/aggregates','synthetic/pairs','specifications','reports','scripts','templates','measured']:
        (R/name).mkdir(parents=True,exist_ok=True)
    raw=json.loads((D/'synthetic/SYNTHETIC_ONLY_data.json').read_text())
    pairs=json.loads((P/'data/SYNTHETIC_ONLY_release_pairs.json').read_text())
    snapshot=R/'source_snapshot'
    copy_list=[]
    for name in ['SYNTHETIC_ONLY_data.json','SYNTHETIC_ONLY_release_pairs.json','SYNTHETIC_ONLY_manifest.json','render_synthetic.py']:
        copy_list.append(D/'synthetic'/name)
    copy_list += list((D/'synthetic').glob('SYNTHETIC_ONLY_*.png'))+list((D/'synthetic').glob('SYNTHETIC_ONLY_*.svg'))
    for rel in ['main.pdf','supplementary.pdf','main.tex','supplementary.tex',
                'sec/4_experiments.tex','sec/paired_release_protocol.tex',
                'sec/results_tables/synthetic_task2_main.tex','sec/results_tables/synthetic_task2_controls.tex',
                'scripts/plot_synthetic_task2_controls.py','scripts/plot_synthetic_pairs.py',
                'data/SYNTHETIC_ONLY_release_pairs.json',
                'figures/SYNTHETIC_ONLY_task2_controls.pdf','figures/SYNTHETIC_ONLY_release_pairs.pdf',
                'data/task2_current_scene_protocol.json','data/task1_geometry_success.json']:
        copy_list.append(P/rel)
    for p in copy_list:
        target=snapshot/p.relative_to(D.parent)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
    rows=[]
    source='source_snapshot/qawm-project-handoff-20261104/synthetic/SYNTHETIC_ONLY_data.json'
    def add(study,method,condition,metric,value,unit,pointer,**extra):
        rows.append(dict(schema_version='1.0',record_id=f'syn-{len(rows)+1:04}',data_origin='synthetic',
            execution_source='authored_aggregate',study=study,method=method,condition=condition,
            metric=metric,value=value,unit=unit,numerator=None,denominator=None,seed=None,
            checkpoint_sha256=None,source_file=source,source_pointer=pointer,**extra))
    for method,values in raw['main']['methods'].items():
        for j,val in enumerate(values):
            add('policy_comparison',method,['task1_insertion','task2_nominal','task2_persistent'][j],
                'episode_success_percent',val,'percent',['main','methods',method,j],
                paper_scope='handoff_only' if j==0 else 'main_fig5a_table2',H=None,K=None,I=None)
    for i,method in enumerate(raw['ablation']['methods']):
        for key,condition,metric,unit in [('nominal_success','task2_nominal','episode_success_percent','percent'),
                ('persistent_success','task2_persistent','episode_success_percent','percent'),
                ('H10_position_error_um','unspecified','H10_position_error','um')]:
            add('ablation',method,condition,metric,raw['ablation'][key][i],unit,['ablation',key,i],
                H=10 if key.startswith('H10') else None,K=None,I=None,precision='FP32',paper_scope='main_table2_supp_controls')
    for i,method in enumerate(raw['qat']['methods']):
        for key,metric,unit in [('success','episode_success_percent','percent'),('ranking_reversals_percent','order_reversal_percent','percent'),('relative_latency','relative_latency','ratio')]:
            add('qat',method,'task2_nominal',metric,raw['qat'][key][i],unit,['qat',key,i],H=5,K=16,I=1,
                reference='FP32 same search',near_tie_threshold=None,paper_scope='main_fig5c_supp_qat')
    for i,method in enumerate(raw['allocation']['methods']):
        for key,metric,unit in [('success','episode_success_percent','percent'),('relative_total_latency','relative_total_latency','ratio')]:
            add('allocation',method,'task2_nominal',metric,raw['allocation'][key][i],unit,['allocation',key,i],
                H=None,K=None,I=None,reference='Fixed high total latency',paper_scope='main_fig5d_supp_allocation')
    for method in ['Fixed high','Learned allocator']:
        for i,component in enumerate(raw['allocation']['breakdown']['components']):
            add('allocation_breakdown',method,'task2_nominal',component,raw['allocation']['breakdown'][method][i],
                'ratio',['allocation','breakdown',method,i],reference='Fixed high total latency',paper_scope='supp_text')
    with (R/'synthetic/aggregates/metrics.jsonl').open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    counts=[]
    for method,split_values in pairs['methods'].items():
        for split,values in zip(pairs['splits'],split_values):
            counts.append(dict(schema_version='1.0',data_origin='synthetic',execution_source='authored_counts',
                method=method,split=split,n_pairs=sum(values),counts=dict(zip(pairs['counts_order'],values)),
                pair_ids=None,snapshot_ids=None,source_file='source_snapshot/qawm-contact-paper-cvpr2026/data/SYNTHETIC_ONLY_release_pairs.json'))
    write(R/'synthetic/pairs/counts.json',counts)
    write(R/'synthetic/pairs/illustrative_branch_outcomes.json',dict(data_origin='synthetic',execution_source='authored_example',
        states=pairs['illustrative_pair'],observations=None,trajectories=None,note='Narrative endpoints only; no recorded branch execution.'))
    protocols=dict(data_origin='synthetic',protocol_status='paper_design_not_completed_evaluation',
        task1=dict(shaft_length_um=250,effective_shaft_diameter_um=23.149,effective_hole_diameter_um=24.602,
                   diameter_clearance_um=1.453,radial_clearance_um=.727,adhesion='neighboring surface attraction',
                   timeout_controls=100,timeout_s=10,success='AutoMate event: 0 < root dz < 59.661 um and four-keypoint mean distance < 49.718 um'),
        task2=dict(cube_edge_um=50,support_edge_um=350,source_target_displacement_um=150,
                   nominal_physics_Hz=600,control_Hz=10,timeout_controls=300,stable_observation_s=1,
                   primary_target_tolerance_um=10,secondary_tolerance_um=5,
                   nominal_adhesion='finite-range attraction',persistent_adhesion='v226 near-field gap-decaying vdW-inspired solver; effective parameters uncalibrated',
                   success='public dual-RGB/robot trigger then 1 s stable placement after withdrawal; independent scoring',
                   criteria_status='intended protocol; no aggregate raw episodes provided'),
        comparison=dict(shared_within_condition=['observations','training/adaptation access','reset distribution','success rule','hardware'],status='assumptions, not audited trial metadata'),
        missing=dict(aggregate_sample_sizes=None,paired_test_parameter_intervals=None,qat_tie_mask_threshold=None,
            allocation_configuration_catalogue=None,ablation_search_budget=None,position_error_condition=None,
            measured_absolute_latency_ms=None,trained_checkpoints=None))
    write(R/'specifications/paper_protocol.json',protocols)
    gaps=[]
    for study in ['policy_comparison','ablation','qat','allocation','paired_release']:
        missing=['frozen checkpoint and code hashes','independent test split and reset seeds','dual RGB and synchronized calibration/robot telemetry',
                 'commanded and executed actions','GRU states and contact beliefs','candidate actions, predicted states, scores and MPPI weights',
                 'per-physics-step poses, velocities, angular velocities and contact forces','per-episode termination and 1-second stability trace']
        if study!='paired_release':missing+=['episode sample count and success numerator']
        if study=='qat':missing+=['training updates and optimizer states','quantizer calibration and exported backend','same-input FP32/FP16/INT8 outputs and rank masks']
        if study=='allocation':missing+=['learned allocator checkpoint and logits','actual precision/H/K/I choices','per-module device timings and peak memory']
        if study=='paired_release':missing+=['actual pair identities and matching residuals','complete simulator contact-memory snapshots','four executed action forks per pair','screening yields and held-out parameter ranges']
        for item in missing:
            gaps.append(dict(study=study,required_artifact=item,status='not_provided_for_synthetic_claim',
                resolution='Capture actual runs; do not infer from aggregate values',blocks_empirical_claim=True))
    write(R/'reports/missing_real_records.json',gaps)
    (R/'reports/MISSING_REAL_RECORDS.txt').write_text('Missing for the synthetic claims, not a claim of global nonexistence.\n\n'+'\n'.join(f"{r['study']}: {r['required_artifact']}" for r in gaps)+'\n',encoding='utf-8')
    write(R/'measured/EXTERNAL_RECORD_INDEX.json',dict(imported_as_measured_results=False,server='ssh-cn-huabei1.ebcloud.com:32914',
        records=[dict(path='/root/blockdata/qawm-video-v225',kind='scripted RGB with offline frozen-model diagnostics',
            linked_to_synthetic_metrics=False,limitation='not end-to-end learned success; 28.76 um final center error exceeds 10 um criterion'),
            dict(path='/root/blockdata/qawm-task2-vdw-eval-v226',kind='evaluation scenario and mechanics qualification',
                 linked_to_synthetic_metrics=False,limitation='qualification is not model SR')],
        archival_task1='Existing historical measured Task1 CSVs remain in paper/data; not relabeled synthetic or current QAWM results.'))
    # Include prior authored budget schedule as context, never as a learned allocator output.
    old=D/'video_materials/new_illustrative_videos/ILLUSTRATIVE_BUDGET_SCHEDULE.json'
    if old.exists():
        dst=R/'synthetic/video_context'/old.name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old,dst)
        write(dst.parent/'PROVENANCE.json',dict(data_origin='synthetic',execution_source='scripted_schedule',
            paper_metric_source=False,note='Historical illustrative schedule only, not trained allocator inference.'))
    write(R/'specifications/figure_sources.json',dict(
        main_fig5=dict(source='synthetic/aggregates/metrics.jsonl',studies=['policy_comparison','ablation','qat','allocation']),
        main_table2=dict(source='synthetic/aggregates/metrics.jsonl',studies=['policy_comparison','ablation']),
        main_fig7_supp_pair_table=dict(source='synthetic/pairs/counts.json'),
        supplemental_controls=dict(source='synthetic/aggregates/metrics.jsonl',studies=['ablation','qat','allocation','allocation_breakdown']),
        handoff_four_original_charts=dict(source='source_snapshot/qawm-project-handoff-20261104/synthetic/SYNTHETIC_ONLY_data.json'),
        main_fig8=dict(source='external measured index',excluded_from_synthetic_archive_metrics=True),
        historical_task1=dict(source='original paper/data CSVs',excluded_from_synthetic_archive_metrics=True)))
    write(R/'PACKAGE.json',dict(schema_version='1.0',package_id='qawm-synthetic-paper-results-v1-20261106',
        data_origin='synthetic',status='SYNTHETIC_ONLY_NOT_EXPERIMENTAL_RESULTS',
        contains_measured_episode_data=False,source_records=len(rows),paired_count_rows=len(counts),
        complete_for='recomputing supplied authored aggregate examples and paper table numbers',
        incomplete_for='empirical trajectories, training histories, model SR, calibrated physical claims',
        server_root='/root/blockdata/qawm-paper-results/synthetic-v1-20261106',
        unknown_values='null means not supplied; zero is never used as a missing-value substitute'))
    print(json.dumps(dict(root=str(R),metrics=len(rows),paired_count_rows=len(counts),missing_records=len(gaps))))

def seal():
    files=[]
    for p in sorted(R.rglob('*')):
        rel=p.relative_to(R).as_posix()
        if p.is_file() and rel!='MANIFEST.json' and not rel.startswith(('reports/validation','reports/remote','reproduced/')) and '__pycache__' not in rel:
            files.append(dict(path=rel,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    write(R/'MANIFEST.json',dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),files=files,
        excluded_mutable=['reports/validation*','reports/remote*','reproduced/','__pycache__/']))

if __name__=='__main__':
    import sys
    if '--seal' in sys.argv:seal()
    else:build()
