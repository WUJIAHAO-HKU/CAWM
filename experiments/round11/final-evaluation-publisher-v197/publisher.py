"""Publish the registered common-condition final cohort after all actual600 exports.

CPU/file orchestration only. No policy construction, training, actions, outcome
selection or GPU work. Existing native owner acquires the shared GPU lease.
"""
from pathlib import Path
import argparse,contextlib,fcntl,hashlib,importlib.util,io,json,os,shutil,signal,sys,time,traceback

S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
D=S/'rigid-position-v182';P=S/'package-rigid-position-v186';ROOT=Path(__file__).resolve().parent
VARIANTS=['M0','A1','A2','A3'];COUNTS=dict(grounding=0,H1=200,H5=200,H10=200)
PACKAGE_SHA='7f4e5d038dab94c4b77264bda22e9ce95ed083a33af429aa810013c14a4feeea'
CONTRACT_SHA='6bcebfe6f8d05214bf69da12466803d632318176f62db60b0fe62348e315ba31'
TRAINING_SHA='b338ec7d7b5b11beb440942b08793ded9bd07d3c7db09578bbe2096cc60b8316'

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def binding(p):return dict(path=str(p),sha256=sha(p/'source-manifest.json') if p.is_dir() else sha(p))
def write(p,v):
    q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def immutable(p,v):
    if p.exists():
        assert read(p)==v,'Immutable publication differs: '+str(p)
    else:write(p,v)
def save(**v):
    write(ROOT/'STATUS.json',dict(pid=os.getpid(),epoch=time.time(),formal_SR=None,**v))

def inspect():
    assert sha(P/'source-manifest.json')==PACKAGE_SHA,'Runtime selection changed; inspect before changing this frozen publication'
    assert sha(D/'EVALUATION_CONTRACT.json')==CONTRACT_SHA
    assert sha(D/'TRAINING_PROTOCOL.json')==TRAINING_SHA
    contract=read(D/'EVALUATION_CONTRACT.json')
    assert contract['final_checkpoint_required']=={k:v for k,v in COUNTS.items() if k!='grounding'}
    assert len(contract['test_seeds'])==32 and len(set(contract['test_seeds']))==32
    assert not set(contract['test_seeds'])&set(contract['development_seeds'])
    assert read(S/'REQUIRED_PHYSICS_PROFILE.json')['package']==binding(P),'Another runtime is selected; no silent version reversion'
    exports={};waiting=[]
    for variant in VARIANTS:
        job=S/'jobs'/('%s-rigid-position-v186-development-H10'%variant)
        paths={n:job/n for n in ['training-receipt.json','checkpoint.pt','plan.json']}
        if not all(p.exists() for p in paths.values()):waiting.append(variant);continue
        receipt=read(paths['training-receipt.json']);plan=read(paths['plan.json'])
        assert receipt['variant_id']==variant and receipt['trained_horizon']==10
        assert receipt['actual_phase_updates']==COUNTS and receipt['final_all600'] is True
        assert receipt['training_episodes']==10 and receipt['snapshot_sha256']==contract['snapshot_sha256']
        assert receipt['training_protocol_sha256']==TRAINING_SHA
        assert sha(paths['checkpoint.pt'])==receipt['checkpoint_sha256']==plan['checkpoint']['sha256']
        assert plan['package']==binding(P) and plan['split']=='development'
        assert plan['repaired_training_provenance']==receipt['repaired_training_provenance']
        exports[variant]=dict(job=job,receipt=receipt,plan=plan)
    return contract,exports,waiting

def clone_verified(src,dst):
    if dst.exists():assert sha(dst)==sha(src);return
    tmp=dst.with_suffix(dst.suffix+'.copy.pending')
    try:os.link(src,tmp)
    except OSError:shutil.copy2(src,tmp)
    assert sha(tmp)==sha(src)
    tmp.replace(dst)

def publish(contract,exports):
    assert set(exports)==set(VARIANTS)
    # The same official binder validates every trained receipt and all source
    # files. Suppress its dispatch writes until all four plans are prepared.
    spec=importlib.util.spec_from_file_location('actual_v186_binder',D/'bind_native_v186.py')
    binder=importlib.util.module_from_spec(spec);spec.loader.exec_module(binder)
    assert binder.P==P and binder.D==D and binder.S==S
    jobs={v:S/'jobs'/('%s-rigid-position-v186-final_test-H10'%v) for v in VARIANTS}
    freeze_path=D/'FINAL_RUNTIME_FROZEN.json'
    if not freeze_path.exists():
        assigned=set(contract['test_seeds'])
        for path in (S/'jobs').glob('*/seed*'):
            suffix=path.name.removeprefix('seed')
            if suffix.isdigit() and int(suffix) in assigned:
                raise RuntimeError('Final reset already used before freeze: '+str(path))
    freeze=dict(schema='qawm-actual600-common-runtime-freeze-v197',source=binding(P),
                checkpoint_by_variant={v:exports[v]['receipt']['checkpoint_sha256'] for v in VARIANTS},
                training_protocol=binding(D/'TRAINING_PROTOCOL.json'),evaluation_contract=binding(D/'EVALUATION_CONTRACT.json'),
                test_seeds=contract['test_seeds'],all_methods_same_conditions=True,
                actual_phase_updates=COUNTS,selection='All registered600 checkpoints; no outcome-based selection',
                publisher_source_sha256=sha(__file__))
    immutable(freeze_path,freeze)
    original_save=binder.save;original_argv=sys.argv
    def deferred_save(path,value):
        path=Path(path)
        if path.name=='plan.json' and path.parent in jobs.values():
            immutable(path.with_name('plan.prepared.json'),value)
        elif path in [S/'REQUIRED_PHYSICS_PROFILE.json',D/'NATIVE_QUEUE_READY.json']:
            return
        else:original_save(path,value)
    binder.save=deferred_save
    plans={}
    try:
        for variant,job in jobs.items():
            job.mkdir(exist_ok=True)
            for name in ['checkpoint.pt','training-receipt.json']:
                clone_verified(exports[variant]['job']/name,job/name)
            sys.argv=[str(D/'bind_native_v186.py'),'--variant',variant,'--horizon','10','--split','final_test']
            with contextlib.redirect_stdout(io.StringIO()):binder.main()
            pp=job/'plan.json' if (job/'plan.json').exists() else job/'plan.prepared.json'
            plan=read(pp)
            assert plan['episode_seeds']==contract['test_seeds'] and plan['split']=='final_test'
            assert plan['checkpoint']['sha256']==freeze['checkpoint_by_variant'][variant]
            assert plan['package']==binding(P) and not plan['interim_training_progress']
            assert plan['full_training_curriculum_completed'] and plan['full_training_stage_complete']
            assert plan['repaired_training_provenance']['actual_phase_updates']==COUNTS
            plans[variant]=plan
    finally:binder.save=original_save;sys.argv=original_argv
    # Comparison conditions are frozen before the first plan becomes visible.
    per_variant={'variant','checkpoint','frozen_training_receipt','diagnostic_execution_receipt',
                 'repaired_training_provenance','executor_agreement_receipt','deployment_id'}
    common={k:v for k,v in plans['M0'].items() if k not in per_variant}
    for variant,plan in plans.items():
        assert set(plan)==set(plans['M0']),variant
        differences=[k for k,v in common.items() if plan[k]!=v]
        assert not differences,(variant,differences)
    ready=dict(schema='qawm-actual600-final32-paired-publication-v197',runtime_freeze=binding(freeze_path),
               common_conditions=common,checkpoint_by_variant=freeze['checkpoint_by_variant'],
               formal_job_names={v:p.name for v,p in jobs.items()},test_seeds=contract['test_seeds'],
               assigned_episodes_per_variant=32,required_success_rule='300 cap; same public completion trigger; fixed1s stability; XY10um',
               formal_SR=None,all_failures_retained=True,source_scope='Registered fixed10 single-fitting-seed matched experiment')
    immutable(ROOT/'PUBLICATION.json',ready)
    for job in jobs.values():
        if not (job/'plan.json').exists():(job/'plan.prepared.json').replace(job/'plan.json')
    previous=S/'ACTIVE_EVALUATION_FAMILY.json'
    if previous.exists() and not (ROOT/'PREVIOUS_EVALUATION_FAMILY.json').exists():
        shutil.copy2(previous,ROOT/'PREVIOUS_EVALUATION_FAMILY.json')
    write(previous,ready)
    write(D/'NATIVE_QUEUE_READY.json',dict(phase='all_four_final600_plans_published',publication=binding(ROOT/'PUBLICATION.json'),epoch=time.time(),SDK_started_by_publisher=False))
    save(phase='final32_main_and_ablations_published',publication=ready)
    return ready

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--serve',action='store_true');a=parser.parse_args()
    for name,digest in read(ROOT/'SOURCE_FILES.json').items():assert sha(ROOT/name)==digest
    lock=(ROOT/'publisher.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=time.monotonic()+7*86400
    while time.monotonic()<deadline:
        contract,exports,waiting=inspect()
        if not a.serve:
            print(json.dumps(dict(ready=not waiting,waiting_variants=waiting,found_final600_variants=list(exports),published=False)));return
        if not waiting:
            publish(contract,exports);return
        save(phase='waiting_all_four_actual600_native_exports',waiting_variants=waiting,found_final600_variants=list(exports))
        time.sleep(45)
    raise TimeoutError('Bounded final publication wait expired; scientific jobs unchanged')

if __name__=='__main__':
    try:main()
    except BaseException as error:
        save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc());raise
