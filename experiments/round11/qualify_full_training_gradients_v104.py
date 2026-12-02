"""Compare actual paired-QAT task/ranking gradients; no optimizer commits.

Executed through the frozen canonical numerical wrapper, on GPU0 under its
lease. The live GPU1 QAT fit and registered training source remain untouched.
"""
from pathlib import Path
import fcntl, hashlib, json, os, signal, subprocess, sys, time, traceback

D = Path(__file__).resolve().parent
Q = Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
state = dict(pid=os.getpid(), formal_SR=None, actual_optimizer_updates=0,
             training_admitted=False, engineering_only=True, rows=[])


def save(**values):
    state.update(values, epoch=time.time())
    p = D/'STATUS.pending'
    p.write_text(json.dumps(state, indent=2)+'\n')
    p.replace(D/'STATUS.json')


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def timeout(signum, frame):
    raise TimeoutError('Full neural-gradient qualification exceeded5400seconds')


def main():
    lease = None
    try:
        lease = Path('/opt/qawm-contact/leases/gpu0.lock').open('a+')
        fcntl.flock(lease, fcntl.LOCK_EX|fcntl.LOCK_NB)
        uuid = subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
        apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
        assert not any(line.split(',')[0].strip()==uuid for line in apps.splitlines()), 'GPU0 occupied'
        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(5400)
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(0)
        from fused_tiny_qp_candidate_v76 import disable_triton_fp_fusion
        from fused_training_executor_v101 import install_for_qualification
        compile_receipt = disable_triton_fp_fusion()
        prepared = json.loads((Q/'PREPARED_CHAIN_CONTRACT_V56.json').read_text())
        sys.path.insert(0, prepared['source'])
        from full_model import restore_full_model, InvalidPhysicalTrainingChain
        from joint_data import PublicJointEpisodes
        from joint_objective import batch_windows
        from profiles import prepare_switchable, calibration_mode, tensor_digest
        from objectives import bind_formal_score, candidate_actions, RankingPolicy
        from matched_contact_observer_install import install as matched_observer
        from training import teacher_bundle, backward_task, backward_ranking

        snapshot = D/'paired-resume-snapshot.pt'
        if snapshot.exists():
            raise RuntimeError('Qualification snapshot already exists')
        # Opening the atomic checkpoint gives one immutable committed/pending
        # generation even if the live trainer later replaces its pathname.
        with (Q/'fit/paired-resume.pt').open('rb') as source, snapshot.open('xb') as target:
            for block in iter(lambda: source.read(1024*1024), b''):
                target.write(block)
        resume = torch.load(snapshot, map_location='cpu', weights_only=True)
        payload = torch.load(prepared['teacher']['path'], map_location='cpu', weights_only=True)
        assert sha(prepared['teacher']['path']) == prepared['teacher']['sha256']
        source = Path(prepared['source'])
        bind_formal_score(source/'planning_score.py', sha(source/'planning_score.py'))
        bindings = prepared['data']
        data = PublicJointEpisodes(bindings['dataset']['path'], bindings['dataset']['sha256'],
            bindings['labels']['path'], bindings['labels']['sha256'],
            bindings['quality']['path'], bindings['quality']['sha256'],
            events=bindings['events']['path'], event_sha=bindings['events']['sha256'])
        train_ids = {str(e['entry']['episode_id']):e for e in data.episodes if e['entry']['split']=='train'}
        ledger = resume['resume']['committed']
        selected = {}
        for row in ledger:
            selected[row['H']] = row
        assert set(selected) == {1,5,10}
        scale = resume['resume']['loss_scale']

        def restore(*, install_observer=False):
            model = restore_full_model(payload, runtime_path=prepared['runtime'],
                runtime_sha256=prepared['runtime_sha256'], device='cuda:0', backend='tensor')
            if install_observer:
                matched_observer(model)
            return model

        teacher = restore(install_observer=True).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher_digest = tensor_digest(teacher.state_dict())
        models = {}
        receipts = {}
        parameter_digests = {}
        for recipe in ['ordinary', 'contact']:
            for mode in ['original', 'fused']:
                model = restore()
                prepare_switchable(model)
                matched_observer(model)
                model.load_state_dict(resume['models'][recipe], strict=True)
                calibration_mode(model, False)
                for p in model.parameters():
                    p.requires_grad_(True)
                key = recipe+'_'+mode
                if mode == 'fused':
                    receipts[key] = install_for_qualification(model)
                models[key] = model
                parameter_digests[key] = tensor_digest(dict(model.named_parameters()))
                assert sum(p.numel() for p in model.parameters()) == 1098888
        save(phase='actual_full_models_restored', GPU=torch.cuda.get_device_name(), torch=str(torch.__version__),
             original_live_QAT_snapshot_sha256=sha(snapshot), actual_QAT_commits_at_snapshot=resume['resume']['actual'],
             selected_train_ledger={str(k):v for k,v in selected.items()}, teacher=prepared['teacher'],
             live_QAT_worker_unchanged=True, parameter_digests=parameter_digests, executor_receipts=receipts)

        def evaluate(model, operation):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(7101)
            torch.cuda.manual_seed_all(7101)
            torch.cuda.synchronize()
            start = time.perf_counter()
            record = operation(model)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            gradients = {n:None if p.grad is None else p.grad.detach().cpu().clone() for n,p in model.named_parameters()}
            handle = model.physics._mathematical_core()
            return record, gradients, elapsed, handle.snapshot()

        def compare(left, right, recipe, profile, horizon, kind):
            a, ga, ta, ba = left
            b, gb, tb, bb = right
            assert ga.keys() == gb.keys()
            checks = []
            for name in ga:
                x, y = ga[name], gb[name]
                both_none = x is None and y is None
                finite = both_none or (x is not None and y is not None and bool(torch.isfinite(x).all() and torch.isfinite(y).all()))
                equal = both_none or (finite and torch.equal(x, y))
                close = both_none or (finite and bool(torch.allclose(x, y, rtol=2e-3, atol=2e-5)))
                checks.append(dict(name=name, both_none=both_none, finite=finite,
                    bitwise_equal=equal, comparison_passed=close,
                    max_absolute_difference=0. if both_none else float((x-y).abs().max()) if finite else None))
            valid_keys = ['physics_valid_windows', 'physics_valid_controls'] if kind=='task' else ['teacher_valid','student_valid','trained_pairs']
            same_validity = all(a[k]==b[k] for k in valid_keys)
            loss_equal = a['loss']==b['loss']
            row = dict(recipe=recipe, profile=profile, H=horizon, kind=kind, batch=4,
                full_loss_identical=loss_equal, validity_identical=same_validity,
                all_neural_gradient_comparisons_passed=all(c['comparison_passed'] for c in checks),
                all_neural_gradients_bitwise_equal=all(c['bitwise_equal'] for c in checks),
                original_engineering_seconds=ta, fused_engineering_seconds=tb,
                neural_gradient_checks=checks, original_record=a, fused_record=b,
                original_backend=ba, fused_backend=bb)
            state['rows'].append(row)
            save(phase='full_neural_gradient_case_compared')
            if not same_validity or not loss_equal or not row['all_neural_gradient_comparisons_passed']:
                raise RuntimeError('Actual full-model loss, validity or neural gradients differ')

        for horizon in [1,5,10]:
            chosen = [(train_ids[str(row['episode_id'])],row['start']) for row in selected[horizon]['samples']]
            assert len(chosen)==4
            window = batch_windows(chosen,3,horizon)
            save(phase='actual_teacher_full_chain', H=horizon)
            bundle = teacher_bundle(teacher,window,3,horizon,'cuda:0',InvalidPhysicalTrainingChain)
            candidates = candidate_actions(bundle['actions'].cpu(),torch.Generator().manual_seed(73001+horizon),RankingPolicy())
            for recipe in ['ordinary','contact']:
                for profile in ['FP16','W8A8']:
                    def task(model):
                        return backward_task(model,recipe,profile,chosen,teacher,bundle['prediction'],3,horizon,'cuda:0',.5,
                            consistency_weight=1.,InvalidChain=InvalidPhysicalTrainingChain,loss_scale=scale)
                    results=[]
                    for mode in ['original','fused']:
                        save(phase='actual_task_forward_backward', H=horizon,recipe=recipe,profile=profile,mode=mode)
                        results.append(evaluate(models[recipe+'_'+mode],task))
                    compare(*results,recipe,profile,horizon,'task')
                    if recipe=='contact':
                        def ranking(model):
                            return backward_ranking(model,recipe,profile,[chosen[0]],teacher,bundle,0,candidates,3,horizon,'cuda:0',1/8,
                                RankingPolicy(),InvalidPhysicalTrainingChain,loss_scale=scale)
                        results=[]
                        for mode in ['original','fused']:
                            save(phase='actual_candidate_ranking_backward', H=horizon,recipe=recipe,profile=profile,mode=mode)
                            results.append(evaluate(models[recipe+'_'+mode],ranking))
                        compare(*results,recipe,profile,horizon,'ranking')
        assert len(state['rows'])==18
        assert tensor_digest(teacher.state_dict())==teacher_digest
        assert all(tensor_digest(dict(m.named_parameters()))==parameter_digests[k] for k,m in models.items())
        save(phase='complete_full_neural_gradient_proof', NN_weights_unchanged=True, frozen_teacher_unchanged=True,
             compile_options=compile_receipt, complete_cases=18,
             full_task_H1_H5_H10_both_profiles_and_recipes_compared=True,
             actual_candidate_ranking_both_profiles_H1_H5_H10_compared=True,
             live_training_admitted=False, clean_bounded_resume_handoff_still_required=True)
    except BaseException as error:
        save(phase='requires_repair',error=repr(error),traceback=traceback.format_exc())
        raise
    finally:
        if lease is not None:
            fcntl.flock(lease,fcntl.LOCK_UN)
            lease.close()


if __name__=='__main__':
    main()
