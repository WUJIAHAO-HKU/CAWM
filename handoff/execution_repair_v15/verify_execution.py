"""Independent audit: structural validity never implies completed model control."""
from pathlib import Path
import argparse,gzip,hashlib,json,sys
import numpy as np
import torch
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main(allow):
    report={'data_origin':'v15_execution_audit','checks':{},'gates':{}}
    checks=report['checks'];gates=report['gates']
    force=read(D/'FORCE_LAW_VALIDATION.json');a=np.loadtxt(D/'vdw_force_samples.csv',delimiter=',',skiprows=1)
    checks['shared_force_law_equal']=bool(np.allclose(a[:,2],a[:,3],rtol=1e-13,atol=1e-24))
    checks['force_sample_count']=len(a)
    q=read(D/'NATIVE_QAT_PROBE.json');n=np.load(D/'native_qat_operands.npz')
    checks['qat_raw_hash_matches']=sha(D/'native_qat_operands.npz')==q['arrays_sha256']
    checks['qat_native_products_exact']=all(np.array_equal(n[f'mm_{i}_x'].astype(np.int32)@n[f'mm_{i}_y'].astype(np.int32),n[f'mm_{i}_z']) for i in range(q['native_calls']))
    checks['qat_calls']=q['native_calls']
    checks['qat_calls_nonzero']=q['native_calls']>0
    run=D/'task2-r5';b=read(run/'bindings.json');result=read(run/'result.json')
    p=torch.load(gzip.open(run/'policy-000-failed.pt.gz','rb'),weights_only=False)
    checks['task2_runner_source_matches']=sha(run/'runner.py')==b['source_hashes'][str(D/'native_chain.py')]
    checks['recorded_policy_input']=len(p['inputs'])>0
    checks['recorded_posterior']=bool({'hidden','graph_nodes','graph_edges','physical','geometry_valid'}<=set(p['posterior']))
    V7=Path('/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106')
    sys.path[:0]=[str(V7),str(V7/'sources')]
    from synthetic_allocator_loader import SyntheticExecutionAllocator
    alloc=SyntheticExecutionAllocator(V7/'allocator/utility.pt',qat_sha256=b['qat']['checkpoint_sha256'])
    x=p['allocation'];chosen,scores=alloc.select(torch.from_numpy(x['features']),**x['constraints'])
    checks['allocator_checkpoint_matches']=alloc.sha256==b['allocator_sha256']
    checks['allocator_choice_recomputed']=chosen['id']==x['selected']['id']
    checks['allocator_scores_cpu_cuda_close']=all(abs(scores[k]-v)<.01 for k,v in x['scores'].items())
    checks['model_checkpoint_matches']=sha(V7/'qat/contact.pt')==b['qat']['checkpoint_sha256']
    checks['input_geometric_rejection_preserved']=not np.asarray(p['posterior']['geometry_valid']).any() and result['endpoint']['executed_controls']==0
    from task1_native_replay import score
    t1=[]
    for name in ('task1-r1','task1-r2'):
        r=read(D/name/'result.json');m=read(D/name/'manifest.json');trace=np.load(D/name/'native_trace.npz')['state']
        recalc=score(trace,m['dt_s']);checks[name+'_endpoint_recomputed']=recalc==r['endpoint']
        checks[name+'_source_matches']=sha(D/name/'runner.py')==m['source_sha256']
        t1.append(trace)
    delta=np.max(np.abs(t1[0]-t1[1]),axis=0)
    checks['native_fresh_process_position_agreement']=bool(np.max(delta[1:4])<=.1e-6)
    checks['native_fresh_process_force_agreement']=bool(np.max(delta[14:16])<=1e-14)
    gates.update(task1_new_fixture_native_replay=checks['native_fresh_process_position_agreement'] and checks['native_fresh_process_force_agreement'],
        task1_original_paper_episodes_replayed=False,task1_new_fixture_release_success=score(t1[1],1/3000)['success'],
        task2_learned_action_executed=result['endpoint']['executed_controls']>0,
        task2_native_int8_inside_planning=result['kernel_calls']['int8_mm_calls']>0,
        task2_complete_grasp_release_success=bool(result['endpoint']['success']),
        old_synthetic_aggregates_causally_reexecuted=False,real_material_force_calibration=False)
    report['structural_checks_pass']=all(v for v in checks.values() if isinstance(v,bool))
    report['requested_full_chain_complete']=all(gates[k] for k in ['task1_new_fixture_native_replay','task2_learned_action_executed','task2_native_int8_inside_planning','task2_complete_grasp_release_success','old_synthetic_aggregates_causally_reexecuted'])
    report['scope']='Task1 new native fixture and Task2 attempted full model execution; no retrospective success assignment'
    (D/'EXECUTION_VALIDATION.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
    if not report['structural_checks_pass']:raise SystemExit(2)
    if not report['requested_full_chain_complete'] and not allow:raise SystemExit(1)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--allow-incomplete',action='store_true');main(ap.parse_args().allow_incomplete)
