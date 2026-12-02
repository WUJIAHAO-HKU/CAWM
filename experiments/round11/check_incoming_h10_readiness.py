"""TRAIN-only new-camera window readiness, concurrent with unchanged training.

No native actions, optimizer updates, future-image conditioning or test data.
The optional H10 forecast is a complete physical chain, never a padded prefix.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
ROOT=Path(__file__).resolve().parent
RUNTIME=B/'round11/integrated-release-v7-margin2'
BACKEND=B/'round11/canonical-runtime-v18-stable-RGB-contact-likelihood'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def main():
    import torch
    torch.set_num_threads(2)
    start=time.time()
    state=dict(phase='snapshot_full_M0',pid=os.getpid(),formal=False,optimizer_updates=0,
               native_actions_executed=0,GPU_jobs_started=0,training_data_only=True,
               numerical_census_is_not_an_additional_H10_training_gate=True)
    def save(**value):
        state.update(value,epoch=time.time(),elapsed_s=time.time()-start)
        p=ROOT/'status.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(ROOT/'status.json')
    save()
    try:
        checkpoint=ROOT/'frozen-H5-M0.pt'
        shutil.copyfile(T/'runs/M0/seed0/H5/checkpoint.pt',checkpoint)
        payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if sha(T/'source/source-manifest.json')!=payload['training_protocol']['model_source_manifest_sha256']:
            raise RuntimeError('Current native neural source differs')
        sys.path[:0]=[str(T/'source'),str(RUNTIME),str(B/'source-v4-kernel5'),str(BACKEND)]
        from full_model import restore_full_model
        from joint_objective import screen_neural_window,frame_context
        from Mini.contact_physics_v1.native_model.data import validate_shard
        from coupled_friction_completion_candidate import install as friction
        from normal_projection_history_candidate import install as history
        from consistent_residual_certificate_candidate import install as cone
        from joint_contact_velocity_candidate import install as jaw
        model=restore_full_model(payload,runtime_path=str(RUNTIME),runtime_sha256=payload['training_protocol']['runtime_manifest_sha256'],
                                 device='cpu',backend='tensor').eval()
        for installer in [friction,history,cone,jaw]:
            installer(model)
        if sum(p.numel() for p in model.parameters())!=1098888:
            raise RuntimeError('The complete M0 model is required')
        sources=[]
        for name in ['contact-motion-rgb-data-v1','release-rgb-data-v1']:
            stage=B/'round11'/name
            for path in sorted(stage.glob('*/TRANSFERRED.json')):
                record=read(path)
                if record['phase']!='public_RGB_TRAIN_shard_transferred':
                    raise RuntimeError('Unexpected staged public data receipt')
                manifest=read(path.parent/'dataset/manifest.json')
                if manifest['information_condition']!='public_rgb_robot_calibrated_geometry' or manifest['truth_and_reset_pose_exported']:
                    raise RuntimeError('Unexpected observation information condition')
                entry=manifest['episodes'][0]
                if entry['split']!='train':
                    raise RuntimeError('Inspected development/test episodes cannot enter this census')
                sources.append((name,path.parent,entry))
        save(phase='causal_neural_H10_window_census',checkpoint_sha256=sha(checkpoint),
             checkpoint_phase_updates=payload['resume']['phase_updates'],episodes=[])
        rows=[];chosen=None
        with torch.no_grad():
            for cohort,path,entry in sources:
                raw_path=path/'dataset'/entry['shard']
                if sha(raw_path)!=entry['sha256']:
                    raise RuntimeError('Staged public shard changed')
                raw=validate_shard(torch.load(raw_path,map_location='cpu',weights_only=True),512)
                episode=dict(raw=raw)
                length=len(raw['actions']);possible=max(0,length-3-10+1)
                starts=list(range(0,possible,4))
                windows=[]
                for offset in starts:
                    ok,report=screen_neural_window(model,episode,offset,3,'cpu')
                    windows.append(dict(start=offset,eligible=ok,**report))
                    if ok and chosen is None:
                        chosen=(cohort,path,entry,offset)
                row=dict(cohort=cohort,episode_id=entry['episode_id'],actual_transitions=length,
                    structural_H10_windows=possible,sampled_starts=starts,neural_valid_windows=sum(v['eligible'] for v in windows),
                    windows=windows,source_shard_sha256=entry['sha256'])
                rows.append(row)
                save(phase='causal_neural_H10_window_census',episodes=rows)
        if chosen is not None:
            cohort,path,entry,offset=chosen
            raw=torch.load(path/'dataset'/entry['shard'],map_location='cpu',weights_only=True)
            episode=dict(raw=raw)
            # frame_context also computes training-target diagnostics. Use the
            # exact observation loop instead, so no image fitter is needed as input.
            from joint_objective import observation_at
            belief=None
            with torch.no_grad():
                for frame in range(offset,offset+4):
                    belief=model.observe(observation_at(episode,frame,'cpu'),belief)
                actions=raw['actions'][offset+3:offset+13][None]
                if actions.shape!=(1,10,5):
                    raise RuntimeError('A complete real ten-control window is required')
                save(phase='complete_image_free_H10_physical_forecast',selected=dict(
                    cohort=cohort,episode_id=entry['episode_id'],start=offset,source_shard_sha256=entry['sha256']),
                    future_RGB_ever_input_to_imagination=False)
                before=time.time()
                prediction=model.imagine(belief,actions)
                save(phase='complete',episodes=rows,full_H10_step_validity=prediction.step_validity.tolist(),
                     all_ten_predicted_steps_valid=bool(prediction.step_validity.all()),
                     offline_CPU_forecast_s=time.time()-before,
                     scope='TRAIN readiness only; no optimizer update, nominal success or deployed latency claim')
        else:
            save(phase='complete',episodes=rows,all_ten_predicted_steps_valid=None,
                 missing='No sampled new-data window passed the actual causal neural geometry/velocity gate')
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc())
        raise


if __name__=='__main__':
    main()
