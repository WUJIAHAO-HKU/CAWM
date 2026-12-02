"""Freeze the new contact-rich cohort without touching any running dataset."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

B = Path('/opt/qawm-contact')
OLD = B/'round11/matched-contact-campaign-v3'
ROOT = B/'round11/matched-contact-campaign-v4-margin2'
INCOMING = B/'round11/contact-data-margin2-v6'
SEEDS = list(range(2026111401, 2026111409))+list(range(2026111411,2026111415))
RUNTIME = B/'round11/integrated-release-v7-margin2'


def read(p):
    return json.loads(p.read_text())


def save(p, value):
    q = p.with_suffix('.tmp')
    q.write_text(json.dumps(value, indent=2))
    q.replace(p)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze():
    if (ROOT/'READY.json').exists():
        return
    if ROOT.exists():
        raise RuntimeError('Interrupted freeze retained; inspect before any overwrite')
    ROOT.mkdir()
    shutil.copytree(OLD/'source', ROOT/'source')
    shutil.copytree(OLD/'campaign', ROOT/'campaign')
    shutil.copytree(OLD/'QAT/source', ROOT/'QAT/source')
    cohort = INCOMING/'_cohort'
    shutil.copytree(cohort, ROOT/'native-condition')
    campaign = ROOT/'campaign'
    save(campaign/'runtime-binding-v7.json',dict(path=str(RUNTIME),sha256=sha(RUNTIME/'source-manifest.json'),
        zero_load_fixture_checks=sha(B/'round11/zero-load-canonicalization-check.json'),
        full_model_GPU_gate=sha(B/'round11/full-v7-GPU-check/status.json'),
        runtime_backend=str(B/'round11/canonical-runtime-v7/run_canonical_backend.py')))
    shutil.copy2(cohort/'sensor-contract.json',campaign/'sensor-contract.json')
    protocol = read(campaign/'training_protocol.json')
    protocol['common_initialization'] = 'Fresh independent native initialization per variant and seed; same frozen 1000-grounding plus100 H1/100 H5/100 H10 recipe'
    protocol['data'].update(training=[str(s) for s in SEEDS],
        validation_reserved=[str(s) for s in range(2026111501,2026111505)],
        prediction_test_reserved=[str(s) for s in range(2026111601,2026111609)],
        final_closed_loop_seeds=list(range(2026111701,2026111829)),
        ready_bindings_path=str(ROOT/'READY.json'),
        expected_ready_bindings_sha256=None,
        source_cohorts=['contact-margin2-train-v6','nominal-margin2-train-v1'],
        old_data_not_merged=True)
    amendment=dict(schema='qawm-contact-rich-margin2-campaign-v4',
        training_ids=SEEDS,geometry=dict(cube_edge_m=50e-6,support_edge_m=350e-6,target_offset_m=150e-6),
        native_condition_sha256=read(cohort/'physical-parent-full-condition.json')['full_condition_sha256'],
        collection=read(cohort/'COLLECTION_PROTOCOL.json'),
        all_comparisons_share_frozen_data_recipe_and_native_condition=True,
        native_nominal_test_must_start_before_pickup=True,
        curriculum_held_initialization_is_not_complete_task_success=True,
        no_results_or_statistical_claims=True,automatic_GPU_launch=False,
        precedence='Current margin2 sensor, data and native-condition bindings supersede historical acquisition bindings; numerical tolerances and task detector retained',
        architecture_changed=False,old_campaign_preserved=str(OLD),
        environment_reward_source=read(campaign/'reward_contract.json')['source_sha256'])
    save(campaign/'contact-rich-margin2-amendment-v8.json',amendment)
    protocol['immutable_campaign_files'] = list(dict.fromkeys(protocol.get('immutable_campaign_files',[])+[
        'training_protocol.json','architecture_contract.json','world_model_matrix.json',
        'protocol-amendment-v2.json','sensor-contract.json','training-recipe-contract.json',
        'reward_contract.json','contact-rich-margin2-amendment-v8.json','runtime-binding-v7.json']))
    save(campaign/'training_protocol.json',protocol)
    # Reuse the established public-only merger, with no historical episodes.
    source=(B/'round11/finalize_matched_data.py').read_text()
    replacements=[
        ("ROOT=BASE/'round11/matched-contact-campaign-v3'", "ROOT=BASE/'round11/matched-contact-campaign-v4-margin2'"),
        ("INCOMING=BASE/'round11/contact-data-v3'", "INCOMING=BASE/'round11/contact-data-margin2-v6'"),
        ('EXPECTED=[2026111105,2026111106]', 'EXPECTED='+repr(SEEDS)),
        ("dm=read(old/'dataset/manifest.json');lm=read(old/'labels-v5-cadclip/manifest.json');rm=read(old/'rewards/manifest.json')",
         "dm=read(INCOMING/str(EXPECTED[0])/'dataset/manifest.json');lm=read(INCOMING/str(EXPECTED[0])/'targets/manifest.json');rm=read(old/'rewards/manifest.json')"),
        ("add(dm,lm,rm,old/'dataset',old/'labels-v5-cadclip',old/'rewards',oldq)",
         '# The new frozen dataset contains only this single-condition TRAIN cohort.'),
        ("p/'targets/visual-attachment.pt'", "p/'targets/visual-co-motion-v2.pt'")]
    for before,after in replacements:
        if before not in source:
            raise RuntimeError('Merger implementation changed: '+before)
        source=source.replace(before,after)
    anchor="eid=str(e['episode_id']);label=label_index[eid];reward=reward_index[eid]"
    assert anchor in source
    source=source.replace(anchor,"e=dict(e,source_episode_manifest_sha256=sha(root_data/'manifest.json'));"+anchor)
    merger=ROOT/'freeze_public_data.py';merger.write_text(source)
    result=subprocess.run([str(B/'envs/train/bin/python'),str(merger)],capture_output=True,text=True,
                          env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
    (ROOT/'freeze.log').write_text(result.stdout+result.stderr)
    if result.returncode:
        raise RuntimeError('Public-only merger failed; partial output retained')
    owner=(B/'round11/matched_experiment_owner.py').read_text()
    owner=owner.replace("ROOT=BASE/'round11/matched-contact-campaign-v3'", "ROOT=BASE/'round11/matched-contact-campaign-v4-margin2'")
    owner=owner.replace("str(BASE/'round5/integrated-release-v6')",repr(str(RUNTIME)))
    owner=owner.replace('71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38',sha(RUNTIME/'source-manifest.json'))
    owner=owner.replace("str(BASE/('round11/canonical-backend-v5/run_canonical_backend.py' if role=='M0' else 'round11/canonical-backend-v4/run_canonical_backend.py'))", "str(BASE/'round11/canonical-runtime-v7/run_canonical_backend.py')")
    owner=owner.replace("str(BASE/'round11/canonical-backend-v4/run_canonical_backend.py')", "str(BASE/'round11/canonical-runtime-v7/run_canonical_backend.py')")
    owner=owner.replace('    supersede_legacy(role)','    # Handoff owner controls only the superseded matched-v3 processes.')
    (ROOT/'matched_experiment_owner.py').write_text(owner)
    contracts={p.name:sha(p) for p in campaign.glob('*.json') if p.name!='contract-manifest.json'}
    save(campaign/'contract-manifest.json',dict(schema='qawm-contact-rich-margin2-campaign-v4',files=contracts))
    save(ROOT/'FREEZE_RECEIPT.json',dict(epoch=time.time(),ready_sha256=sha(ROOT/'READY.json'),
        source_sha256=sha(ROOT/'source/source-manifest.json'),weak_visual_source_sha256=sha(B/'round11/visual-comotion-v2-release/source-manifest.json'),
        old_running_dataset_mutated=False,CUDA_or_GPU_training_started=False,
        all_data_train_only=True,held_out_groups_predeclared=protocol['data']['prediction_test_reserved']))


if __name__=='__main__':
    status=B/'round11/MARGIN2_CAMPAIGN_FREEZE_STATUS.json'
    with (B/'round11/margin2-freeze.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=time.time()+12*3600
        try:
            while time.time()<deadline:
                pending=[s for s in SEEDS if not (INCOMING/str(s)/'targets/visual-co-motion-v2.json').exists()]
                if not pending:
                    gate=B/'round11/full-v7-GPU-check/status.json'
                    state=read(gate) if gate.exists() else {}
                    if state.get('phase')=='failed':
                        raise RuntimeError('Full-model v7 numerical gate failed: '+str(state.get('error')))
                    if state.get('phase')!='complete':
                        save(status,dict(phase='awaiting_full_model_runtime_gate',epoch=time.time()))
                        time.sleep(30)
                        continue
                    if not state.get('objective_accepted') or len(state.get('gradient_groups',{}))!=18 or any(
                            g['nonzero_gradients']==0 for g in state['gradient_groups'].values()):
                        raise RuntimeError('Complete numerical gate lacks a valid full objective/18-group backward')
                    freeze()
                    save(status,dict(phase='complete',root=str(ROOT),GPU_training_started=False,epoch=time.time()))
                    break
                save(status,dict(phase='awaiting_public_targets',pending=pending,epoch=time.time()))
                time.sleep(30)
            else:
                raise RuntimeError('Contact cohort incomplete after12h; inspect source collection and transfer')
        except BaseException as error:
            save(status,dict(phase='failed',error=repr(error),epoch=time.time()))
            raise
