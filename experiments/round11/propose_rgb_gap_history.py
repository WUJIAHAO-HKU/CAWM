"""Check unlabelled RGB gap emergence without changing any training manifest."""
from pathlib import Path
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
B=Path('/opt/qawm-contact');T=B/'round11/matched-contact-campaign-v5-visual-reference'
ROOT=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    import torch
    torch.set_num_threads(1)
    state=dict(phase='setup',pid=os.getpid(),formal=False,training_manifests_changed=False,
               physical_contact_or_slip_positives_added=False,simulator_labels_used=False)
    def save(**value):
        state.update(value,epoch=time.time());p=ROOT/'status.pending'
        p.write_text(json.dumps(state,indent=2)+'\n');p.replace(ROOT/'status.json')
    save()
    try:
        sys.path[:0]=[str(T/'source'),str(B/'source-v4-kernel5'),str(B/'round11/integrated-release-v7-margin2'),
                      str(B/'round7/online-rgb-support-cadclip-v5')]
        from causal_visible_gap_history import propose,check_contract
        checks=check_contract()
        p=B/'round9/contact-rich-local-fit-v2/generate_weak_events.py'
        spec=importlib.util.spec_from_file_location('original_current_RGB_estimates',p)
        generator=importlib.util.module_from_spec(spec);sys.modules[spec.name]=generator;spec.loader.exec_module(generator)
        from robot_geometry import DeclaredNeedleCAD
        cad_path=B/'round7/online-rgb-support-cadclip-v5/declared-robot-colliders.json'
        cad=DeclaredNeedleCAD(cad_path)
        physics=generator.CADNeedleCubePhysics(generator.NativeCubeModelConfig(),cad_path)
        sources=[]
        old=T/'data'
        dm=read(old/'dataset/manifest.json');lm=read(old/'labels/manifest.json')
        label_index={v['episode_id']:v for v in lm['episodes']}
        ei={v['episode_id']:v for v in read(old/'events/manifest.json')['episodes']}
        qi={v['episode_id']:v for v in read(old/'dataset/transition-quality-mask.json')['episodes']}
        for entry in dm['episodes']:
            sources.append((old/'dataset',entry,old/'labels',label_index[entry['episode_id']],
                old/'events'/ei[entry['episode_id']]['shard'],qi[entry['episode_id']]['transition_allowed']))
        census=B/'round11/incoming-RGB-event-census-v1'
        for name in ['contact-motion-rgb-data-v1','release-rgb-data-v1']:
            for receipt in sorted((B/'round11'/name).glob('*/TRANSFERRED.json')):
                folder=receipt.parent;entry=read(folder/'dataset/manifest.json')['episodes'][0]
                label=read(folder/'targets/manifest.json')['episodes'][0]
                event=census/entry['episode_id']/'events'/('episode-'+entry['episode_id']+'-events.pt')
                if not event.exists():continue
                sources.append((folder/'dataset',entry,folder/'targets',label,event,
                    [True]*read(receipt)['safe_transitions']))
        proposals=[];episodes=[]
        for folder,entry,fitroot,fit,event,allowed in sources:
            rawpath=folder/entry['shard']
            if entry['split']!='train' or sha(rawpath)!=entry['sha256']:
                raise RuntimeError('Unbound or nontraining group in candidate label scan')
            report_path=fitroot/fit['report']
            if sha(report_path)!=fit['report_sha256']:
                raise RuntimeError('RGB report changed')
            raw=torch.load(rawpath,map_location='cpu',weights_only=True)
            reports=read(report_path);obs=raw['observations']
            estimates=[generator.current_estimate({k:v[i] for k,v in obs.items()},r,cad,physics) for i,r in enumerate(reports)]
            values=torch.load(event,map_location='cpu',weights_only=True)
            count=0
            for transition in range(len(raw['actions'])):
                for edge in range(3):
                    if bool(values['event_mask'][transition,edge,2]):continue
                    proposal=propose(estimates,allowed,transition,edge)
                    if proposal is None:continue
                    proposals.append(dict(proposal,episode_id=entry['episode_id'],source_shard=str(rawpath),
                        source_shard_sha256=entry['sha256'],fitter_report_sha256=fit['report_sha256']))
                    count+=1
            episodes.append(dict(episode_id=entry['episode_id'],proposed_visible_gap_positives=count))
            save(phase='causal_RGB_gap_history_scan',episodes=episodes,proposals=proposals,contract_checks=checks)
        save(phase='complete',episodes=episodes,proposals=proposals,contract_checks=checks,
             proposed_visible_gap_positives=len(proposals),source_original_estimator_sha256=sha(p),
             maximum_causal_control_intervals=3,requires_RGB_visual_review_before_any_H10_label_amendment=True)
    except BaseException as error:
        save(phase='failed',error=repr(error),traceback=traceback.format_exc())
        raise


if __name__=='__main__':main()
