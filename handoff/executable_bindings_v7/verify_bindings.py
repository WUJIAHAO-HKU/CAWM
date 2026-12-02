"""Read-only replay of saved synthetic component checkpoints and executions."""
from run_bindings import *
def verify():
    torch.set_num_threads(1);checks=[]
    def check(name,ok):
        checks.append(dict(name=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    base=torch.load(V4/'float/checkpoint.pt',map_location='cpu',weights_only=False)
    for row in json.loads((D/'ABLATION_BINDINGS.json').read_text()):
        p=D/row['checkpoint'];check(row['variant']+'_checkpoint_hash',sha(p)==row['sha256'])
        payload=torch.load(p,map_location='cpu',weights_only=False)
        m=restore_variant(payload,runtime_path=B['runtime']['path'],runtime_sha256=B['runtime']['sha256'])
        check(row['variant']+'_strict_load',all(torch.equal(v,m.state_dict()[k]) for k,v in payload['state_dict'].items()))
        check(row['variant']+'_update_ledger',int(m.optimizer_steps)==row['total_optimizer_steps']==int(base['state_dict']['optimizer_steps'])+2)
        del m
    for recipe in ('ordinary','contact'):
        model=restore(base,device='cuda');policy=SimpleNamespace(model=model,planner=SimpleNamespace(),_static_residual_cache={})
        exe,_=load_qat(policy,D/f'qat/{recipe}.pt',D/f'qat/{recipe}-binding.json')
        p=torch.load(D/f'qat/{recipe}-probe-tensors.pt',map_location='cpu',weights_only=False)
        check(recipe+'_probe_checkpoint_binding',p['checkpoint_sha256']==sha(D/f'qat/{recipe}.pt'))
        native=torch._int_mm;calls=[]
        def observe(a,b):
            y=native(a,b);calls.append(dict(a_sha256=tensor_sha(a),b_sha256=tensor_sha(b),out_sha256=tensor_sha(y)));return y
        torch._int_mm=observe
        try:
            with torch.no_grad(),precision_phase(model,'imagination'):
                for name,row in p['records'].items():
                    layer=exe.layers[name]['layer'];x=row['input'].cuda()
                    with exe.profile('W8A8'):actual=layer(x).cpu()
                    with exe.profile('FP16'):half=layer(x).cpu()
                    check(recipe+'_'+name+'_INT8_replay',torch.equal(actual,row['integer_output']))
                    check(recipe+'_'+name+'_FP16_replay',torch.equal(half,row['FP16_output']))
        finally:torch._int_mm=native
        old=json.loads((D/f'qat/{recipe}-kernel-calls.json').read_text())
        check(recipe+'_raw_integer_tensor_hashes',len(calls)==len(old) and all(all(a[k]==b[k] for k in a) for a,b in zip(calls,old)))
        if recipe=='ordinary':del exe,model,policy;gc.collect();torch.cuda.empty_cache()
    from synthetic_allocator_loader import SyntheticExecutionAllocator
    allocator=SyntheticExecutionAllocator(D/'allocator/utility.pt',qat_sha256=sha(D/'qat/contact.pt'))
    trials=json.loads((D/'allocator/executed_trials.json').read_text());decisions=json.loads((D/'allocator/decisions.json').read_text())
    features={r['case_id']:r['feature'] for r in trials}
    for d in decisions:
        chosen,scores=allocator.select(torch.tensor(features[d['case_id']]),remaining_seconds=10,memory_bytes=2**30)
        check(d['case_id']+'_learned_selection_replay',chosen==d['chosen'] and all(abs(scores[k]-d['utility_scores'][k])<1e-7 for k in scores))
        check(d['case_id']+'_actual_kernel_binding',d['execution']['executed_config']==chosen and d['execution']['kernel_calls'][chosen['profile']]>0)
    # Check selected action -> saved transition, not just metadata.
    db=open_database(V6)
    for i,d in enumerate(decisions,48):
        row=db.execute('SELECT plans FROM episodes WHERE id=?',(d['case_id'],)).fetchone()
        plan=unpack_plans(row[0])[(i%3)*3+1];s=np.array(plan['initial_state'])
        nxt=transition(s,np.array(d['execution']['action']),False)
        check(d['case_id']+'_transition_replay',np.array_equal(nxt,np.array(d['execution']['next_state'])))
    db.close()
    result=dict(status='PASS',data_origin=ORIGIN,checks_passed=len(checks),checks=checks,native_kernel_replayed=True,old_v6_performance_reattributed=False)
    write('REPLAY_VALIDATION.json',result);print('REPLAY PASS',len(checks),flush=True)
if __name__=='__main__':verify()
