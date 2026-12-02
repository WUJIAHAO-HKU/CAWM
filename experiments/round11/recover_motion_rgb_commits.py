"""Recover verified public controls after I/O failure; never restart a simulator."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
R=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11')
C=R/'contact-motion-excitation-train-v1'
A=C/'attempts/2026112001'
D=C/'io-recovered-public-v2/2026112001'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def main():
    project=Path('/opt/data/private/qawm_assembly')
    sys.path[:0]=[str(project),str(project/'Mini'),str(project/'src')]
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(R/'operations/cohort-io-resume-v2'))
    from retry_cohort_io import install
    install()
    context=read(A/'public-commits/context.json')
    expected={name:sha(C/name) for name in context['source_hashes']}
    if expected!=context['source_hashes']:
        raise RuntimeError('Original atomic capture sources changed')
    spec=importlib.util.spec_from_file_location('qawm_recovery_atomic',C/'atomic_public_commit.py')
    atomic=importlib.util.module_from_spec(spec);sys.modules[spec.name]=atomic;spec.loader.exec_module(atomic)
    recovered=atomic.recover_committed_prefix(A/'public-commits',expected_source_hashes=expected)
    # Scalar feedback is generated only where its original retained diagnostics
    # are complete. No invented reward, image or shortened predicted H is used.
    diagnostic_count=sum(1 for _ in (A/'isolated-collection-diagnostics.jsonl').open())
    usable=min(recovered['committed_transitions'],diagnostic_count)
    if usable<4:
        raise RuntimeError('No usable independently checked public training prefix')
    D.mkdir(parents=True,exist_ok=False)
    frames=recovered['frames'][:usable+1];steps=recovered['steps'][:usable]
    raw=dict(observations={key:torch.cat([f['observation'][key] for f in frames],0) for key in frames[0]['observation']},
        actions=torch.cat([s['actions'] for s in steps],0),rewards=torch.cat([s['rewards'] for s in steps],0),
        labels={key:torch.cat([f['image_labels'][key] for f in frames],0) for key in frames[0]['image_labels']})
    atomic.validate_shard(raw,512)
    shard=D/'episode-2026112001.pt';torch.save(raw,shard)
    source=read(R/'contact-wide-aperture-train-v1/attempts/2026111903/dataset/manifest.json')
    if source['camera_condition_sha256']!=expected['sensor-contract.json']:
        raise RuntimeError('Recovery camera differs from the matched scene')
    entry=dict(episode_id='2026112001',split='train',reset_group=context['reset_group'],
        shard=shard.name,sha256=sha(shard),frame_count=usable+1,raw_action_count=usable,
        first_disallowed_transition_zero_based=None,source_run=str(A),
        recovery='Verified hash-linked per-control receipts; original I/O failure is retained')
    source.update(episodes=[entry],reset_catalogue_sha256=expected['reset-catalogue.json'],
        training_reset_catalogue_sha256=expected['reset-catalogue.json'],training_authorized=False,
        allowed_training_stage='separate explicit admission of verified completed public controls only',
        raw_collection_outcome='error',original_failure_retained=True,successful_action_demonstration=False,
        nominal_task_success=None,atomic_committed_controls=recovered['committed_transitions'],
        scalar_feedback_complete_controls=diagnostic_count,admitted_public_prefix_controls=usable)
    save(D/'manifest.json',source)
    save(D/'transition-quality-mask.json',dict(schema='qawm-transition-quality-mask-v1',
        source_dataset_manifest_sha256=sha(D/'manifest.json'),input_to_model=False,
        episodes=[dict(episode_id='2026112001',source_shard_sha256=entry['sha256'],transition_allowed=[True]*usable)]))
    save(D/'RECOVERY.json',dict(schema='qawm-verified-public-I/O-recovery-v1',original_status=read(A/'STATUS.json'),
        original_status_sha256=sha(A/'STATUS.json'),context_sha256=recovered['context_sha256'],
        admitted_controls=usable,all_frames_and_controls_real=True,simulator_restarted=False,
        original_episode_completion_or_success_inferred=False,source_sha256=sha(__file__)))
    # Invoke the unchanged RGB-fitter/weak-cue/scalar-feedback preparation on
    # this separate derived public manifest. Original attempt files stay intact.
    path=C/'target-source/prepare_contact_targets.py'
    text=path.read_text()
    old="    original_manifest = attempt / 'dataset/manifest.json'"
    new="    original_manifest = Path("+repr(str(D/'manifest.json'))+")"
    assert text.count(old)==1
    text=text.replace(old,new,1)
    old="    quality = json.loads((attempt / 'dataset/transition-quality-mask.json').read_text())"
    new="    quality = json.loads(Path("+repr(str(D/'transition-quality-mask.json'))+").read_text())"
    assert text.count(old)==1
    text=text.replace(old,new,1)
    sys.path.insert(0,str(path.parent))
    namespace={'__name__':'offline_recovery_target_preparation','__file__':str(path)}
    exec(compile(text,str(path),'exec'),namespace)
    namespace['COHORT']=C
    namespace['process'](2026112001)
    save(D/'STATUS.json',dict(phase='public_RGB_targets_ready_from_recovered_receipts',
        admitted_controls=usable,ready=read(C/'targets/2026112001/TARGETS_READY.json'),original_failure_preserved=True))


if __name__=='__main__':
    try:
        main()
    except BaseException as error:
        D.mkdir(parents=True,exist_ok=True)
        save(D/'STATUS.json',dict(phase='failed',error=repr(error),traceback=traceback.format_exc()))
        raise
