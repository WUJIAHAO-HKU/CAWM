"""Check the RGB-only event supervision available to the upcoming QAT phase."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path('/opt/qawm-contact')
T=B/'round11/matched-contact-campaign-v5-visual-reference'
ROOT=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import torch
    torch.set_num_threads(1)
    state=dict(phase='setup',pid=os.getpid(),formal=False,optimizer_updates=0,
               simulator_contact_or_pose_labels_used=False,model_inputs_changed=False)
    def save(**values):
        state.update(values,epoch=time.time())
        p=ROOT/'status.pending';p.write_text(json.dumps(state,indent=2)+'\n');p.replace(ROOT/'status.json')
    save()
    try:
        sys.path[:0]=[str(T/'source'),str(B/'source-v4-kernel5'),str(B/'round11/integrated-release-v7-margin2'),
                      str(B/'round7/online-rgb-support-cadclip-v5')]
        path=B/'round9/contact-rich-local-fit-v2/generate_weak_events.py'
        spec=importlib.util.spec_from_file_location('incoming_unchanged_RGB_events',path)
        generator=importlib.util.module_from_spec(spec);sys.modules[spec.name]=generator;spec.loader.exec_module(generator)
        old=read(T/'data/events/manifest.json')
        known=torch.zeros(3,3,dtype=torch.long);positive=torch.zeros_like(known)
        for entry in old['episodes']:
            value=torch.load(T/'data/events'/entry['shard'],map_location='cpu',weights_only=True)
            mask=value['event_mask'].bool();known+=mask.sum(0)
            positive+=((value['event_target']>=.5)&mask).sum(0)
        rows=[]
        for name in ['contact-motion-rgb-data-v1','release-rgb-data-v1']:
            for receipt in sorted((B/'round11'/name).glob('*/TRANSFERRED.json')):
                transfer=read(receipt);directory=receipt.parent
                dm=directory/'dataset/manifest.json';lm=directory/'targets/manifest.json'
                manifest=read(dm);labels=read(lm);entry=manifest['episodes'][0]
                if entry['split']!='train' or labels['ground_truth_used'] or labels['future_frames_used']:
                    raise RuntimeError('Only current/past RGB training labels may enter this census')
                raw=torch.load(directory/'dataset'/entry['shard'],map_location='cpu',weights_only=True)
                length=len(raw['actions'])
                if length!=transfer['safe_transitions'] or sha(directory/'dataset'/entry['shard'])!=entry['sha256']:
                    raise RuntimeError('Verified full-rate-safe public prefix differs from transfer receipt')
                out=ROOT/str(entry['episode_id']);out.mkdir(exist_ok=False)
                quality=out/'quality.json'
                quality.write_text(json.dumps(dict(source_dataset_manifest_sha256=sha(dm),input_to_model=False,
                    episodes=[dict(episode_id=entry['episode_id'],source_shard_sha256=entry['sha256'],transition_allowed=[True]*length)])))
                generator.generate(dm,lm,quality,out/'events',B/'round7/online-rgb-support-cadclip-v5/declared-robot-colliders.json')
                em=read(out/'events/manifest.json');event=em['episodes'][0]
                values=torch.load(out/'events'/event['shard'],map_location='cpu',weights_only=True)
                mask=values['event_mask'].bool();n=mask.sum(0);p=((values['event_target']>=.5)&mask).sum(0)
                known+=n;positive+=p
                bag=torch.load(directory/'targets/visual-attachment.pt',map_location='cpu',weights_only=True)
                rows.append(dict(episode_id=entry['episode_id'],cohort=name,event_known=n.tolist(),
                    event_positive=p.tolist(),weak_any_finger_co_motion_windows=int(bag['attachment_mask'].sum()),
                    source_dataset_manifest_sha256=sha(dm),source_fitter_manifest_sha256=sha(lm)))
                save(phase='RGB_label_observability_census',episodes=rows)
        save(phase='complete',episodes=rows,combined_event_known=known.tolist(),
             combined_event_positive=positive.tolist(),all_nine_event_slots_have_known_labels=bool((known>0).all()),
             all_nine_event_slots_have_positive_labels=bool((positive>0).all()),
             source_generator_sha256=sha(path),unknown_contact_slots_remain_masked=True,
             scope='Available TRAIN supervision only; no event prediction accuracy, test outcome or Task2 success claim')
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
