"""Freeze corrected RGB-only marker supervision and a matched continuation."""
import os,sys,json,hashlib,shutil,time,subprocess
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from rgb_marker_reference import reference

B=Path('/opt/qawm-contact');old=B/'round11/matched-contact-campaign-v4-margin2'
root=B/'round11/matched-contact-campaign-v5-visual-reference'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(x,indent=2)+'\n');tmp.replace(p)
def replace_text(p,a,b):
    text=p.read_text()
    if a not in text:raise ValueError('Missing source anchor:'+str(p)+' '+a[:80])
    p.write_text(text.replace(a,b))

root.mkdir(exist_ok=False)
for folder in ['source','campaign']:
    shutil.copytree(old/folder,root/folder)
# Public recordings/old target files remain byte-identical until a new sidecar
# is atomically replaced. No shared inode is ever modified in place.
shutil.copytree(old/'data',root/'data',copy_function=os.link)
shutil.copytree(old/'QAT/source',root/'QAT/source')
(root/'operations').mkdir()
save(root/'operations/PREPARING.json',dict(phase='recomputing_current_RGB_marker_reference',epoch=time.time()))
dm=json.loads((root/'data/dataset/manifest.json').read_text())
lm=json.loads((root/'data/labels/manifest.json').read_text())
byid={str(e['episode_id']):e for e in dm['episodes']}
reports=[]
for entry in lm['episodes']:
    eid=str(entry['episode_id']);raw=torch.load(root/'data/dataset'/byid[eid]['shard'],map_location='cpu',weights_only=True)
    o=raw['observations'];pixels=[];masks=[];rows=[]
    for f in range(len(o['rgb'])):
        p,m,r=reference(o['rgb'][f].permute(0,2,3,1).numpy(),o['intrinsic'][f].numpy(),
            o['camera_to_world'][f].numpy(),float(o['support_plane_z_m'][f].reshape(-1)[0]))
        pixels.append(p);masks.append(m);rows.append(r)
    path=root/'data/labels'/entry['shard'];fit=torch.load(path,map_location='cpu',weights_only=True)
    fit['marker_projection_px']=torch.tensor(np.array(pixels),dtype=torch.float32)
    fit['marker_reference_valid']=torch.tensor(np.array(masks),dtype=torch.bool)
    temp=path.with_name(path.name+'.tmp');torch.save(fit,temp);temp.replace(path);entry['sha256']=sha(path)
    report_name='episode-'+eid+'-marker-reference.json';save(root/'data/labels'/report_name,rows)
    entry['marker_reference_report']=report_name;entry['marker_reference_report_sha256']=sha(root/'data/labels'/report_name)
    reports.append(dict(episode_id=eid,frames=len(rows),available_views=int(fit['marker_reference_valid'].sum()),
        stereo_reference_frames=int(fit['marker_reference_valid'].all(-1).sum())))
    print(json.dumps(reports[-1]),flush=True)
lm.update(marker_reference_semantics='RGB square-outline centre fitted on declared support plane; not visible pixel centroid',
    marker_reference_fitter_sha256=sha(Path(__file__).with_name('rgb_marker_reference.py')),
    marker_span_m=66e-6,marker_line_width_m=2e-6,marker_exact_goal_used=False)
save(root/'data/labels/manifest.json',lm)
em=json.loads((root/'data/events/manifest.json').read_text());em['source_fit_manifest_sha256']=sha(root/'data/labels/manifest.json')
save(root/'data/events/manifest.json',em)

source=root/'source'
shutil.copyfile(Path(__file__).with_name('visual_resume_amendment.py'),source/'visual_resume_amendment.py')
replace_text(source/'joint_data.py',"'fit_valid'}","'fit_valid','marker_projection_px','marker_reference_valid'}")
replace_text(source/'joint_data.py',"'fit_valid':(length,)}","'fit_valid':(length,),'marker_projection_px':(length,2,2),'marker_reference_valid':(length,2)}")
replace_text(source/'joint_data.py','Only five image-space target fields allowed','Only declared image-space target fields allowed')
replace_text(source/'joint_data.py',"for key in ('com_projection_visible','object_corners_visible','fit_valid'):","for key in ('com_projection_visible','object_corners_visible','fit_valid','marker_reference_valid'):")
replace_text(source/'joint_losses.py',"    heat=heatmap_loss(","    pixels[:,:,1]=take(fit['marker_projection_px']).to(pixels)\n    visible[:,:,1]=take(fit['marker_reference_valid']).to(visible)\n    heat=heatmap_loss(")
replace_text(source/'joint_losses.py',"    vis=masked_mean(F.binary_cross_entropy_with_logits", "    # Marker visibility means a supported geometric reference, not any cyan pixel.\n    visibility_target[:,:,1]=visible[:,:,1].to(visibility_target.dtype)\n    vis=masked_mean(F.binary_cross_entropy_with_logits")
replace_text(source/'joint_objective.py',"marker=take(episode['raw']['labels']['keypoints_visible'],f)[:,:,1].all(-1).to(device)","marker=take(fit['marker_reference_valid'],f).all(-1).to(device)")
replace_text(source/'train_full_joint.py',"    p.add_argument('--resume');", "    p.add_argument('--resume-amendment');p.add_argument('--resume');")
replace_text(source/'train_full_joint.py',"            for k in stable_keys:\n                if previous[k]!=protocol[k]:raise ValueError('Resume binding changed:'+k)",
    "            if a.resume_amendment:\n                from visual_resume_amendment import validate\n                protocol['resume_amendment']=validate(a.resume_amendment,payload,a.resume,protocol,stable_keys,phase_key)\n            else:\n                for k in stable_keys:\n                    if previous[k]!=protocol[k]:raise ValueError('Resume binding changed:'+k)\n                if 'resume_amendment' in previous:protocol['resume_amendment']=previous['resume_amendment']")
# Coordinate residuals use heatmap-cell units, preventing a one-pixel loss from
# outweighing the distributional heatmap objective by the decoder stride squared.
# The uncertainty measurement floor remains 1px and geometry gates remain3px.
replace_text(source/'joint_objective.py','coordinate=1.,visibility=1.','coordinate=0.00390625,visibility=1.')
recipe=json.loads((source/'training-recipe-contract.json').read_text())
recipe['grounding']['updates']=5000
recipe['coordinate_loss_weight']=1/256
recipe['coordinate_weight_semantics']='Squared16px decoder-cell units; no measurement-NLL or geometric-gate change'
save(source/'training-recipe-contract.json',recipe);save(root/'campaign/training-recipe-contract.json',recipe)
protocol=json.loads((root/'campaign/training_protocol.json').read_text())
protocol['observation_grounding']['optimizer_updates']=5000
protocol['comparison_alignment']['observation_grounding_updates']=5000
protocol['common_initialization']='Own fresh variant/seed initialization; continue own1000-update visual checkpoint after a documented RGB marker-reference correction; total5000 grounding then100H1/100H5/100H10'
protocol['data']['ready_bindings_path']=str(root/'READY.json')
protocol['physical_runtime']['path']=str(B/'round11/integrated-release-v7-margin2')
protocol['physical_runtime']['manifest_sha256']='794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624'
protocol['immutable_campaign_files'].append('visual-reference-curriculum-amendment-v9.json')
save(root/'campaign/training_protocol.json',protocol)
amendment=dict(schema='qawm-rgb-marker-and-balanced-visual-curriculum-v1',parent=str(old),
    trigger='Both independent1000-grounding checkpoints have no complete valid H1 neural window;0 world updates committed',
    marker_fix='Fit declared66um cyan square shape to currentRGB and known plane; train two-view centre and availability; no hidden goal or future image',
    coordinate_balance='Loss weight1/256 equals squared decoder-cell units; retain1px NLL and3px readiness gate',
    grounding_budget=5000,retained_parent_grounding=1000,additional_grounding=4000,
    joint_budget_unchanged={'H1':100,'H5':100,'H10':100},architectural_simplification=False,train_test_split_unchanged=True)
save(root/'campaign/visual-reference-curriculum-amendment-v9.json',amendment)
manifest=json.loads((source/'source-manifest.json').read_text())
manifest['parent_source_manifest_sha256']=sha(old/'source/source-manifest.json')
manifest['schema']='qawm-full-architecture-rgb-marker-reference-source-v5'
manifest['files']={p.name:sha(p) for p in source.iterdir() if p.is_file() and p.name!='source-manifest.json'}
save(source/'source-manifest.json',manifest)
ready=json.loads((old/'READY.json').read_text())
for name,binding in ready['bindings'].items():
    binding['path']=binding['path'].replace(str(old),str(root));binding['sha256']=sha(binding['path'])
ready['source_manifest_sha256']=sha(source/'source-manifest.json');ready['visual_reference_summary']=reports
ready['matched_fresh_main_and_ablation']='Own initialization retained;1000prior+4000correctedvisual, same both variants'
parents={}
for role in ['M0','A2']:
    path=old/f'runs/{role}/seed0/grounding/checkpoint.pt';parents[role]={'path':str(path),'sha256':sha(path)}
newbindings=dict(model_source=str(source),model_source_manifest_sha256=sha(source/'source-manifest.json'),
    full_source_sha256=hashlib.sha256(json.dumps({p.name:sha(p) for p in source.glob('*.py')},sort_keys=True).encode()).hexdigest(),
    weak_image_label_manifest_sha256=ready['bindings']['labels']['sha256'],event_manifest_sha256=ready['bindings']['events']['sha256'],
    training_recipe_sha256=sha(source/'training-recipe-contract.json'),
    campaign_manifest_hashes={n:sha(root/'campaign'/n) for n in protocol['immutable_campaign_files'] if (root/'campaign'/n).is_file()})
save(root/'resume-amendment.json',dict(parents=parents,new_bindings=newbindings,
    allowed_binding_changes=list(newbindings),
    allowed_source_changes=['train_full_joint.py','joint_data.py','joint_losses.py','joint_objective.py','visual_resume_amendment.py']))
owner=(old/'matched_experiment_owner.py').read_text().replace(str(old),str(root)).replace("round11/matched-contact-campaign-v4-margin2","round11/matched-contact-campaign-v5-visual-reference")
owner=owner.replace("    previous=None","    previous=None")
anchor="            if resume:command+=['--resume',str(resume)]"
replacement="""            if key=='grounding' and resume is None:
                resume=Path(read(ROOT/'resume-amendment.json')['parents'][role]['path'])
                command+=['--resume-amendment',str(ROOT/'resume-amendment.json')]
            if resume:command+=['--resume',str(resume)]"""
if anchor not in owner:raise RuntimeError('Owner resume anchor changed')
owner=owner.replace(anchor,replacement)
(root/'matched_experiment_owner.py').write_text(owner)
# Keep QAT calibration and full-task training on the new data/source; their
# parameter definitions and paired recipe remain unchanged.
for p in (root/'QAT/source').glob('*.py'):
    text=p.read_text().replace(str(old),str(root))
    p.write_text(text)
save(root/'READY.json',ready)
save(root/'operations/PREPARING.json',dict(phase='complete',epoch=time.time(),raw_frames=204,
    same_full_model_sha256=sha(source/'full_model.py'),new_labels_sha256=ready['bindings']['labels']['sha256']))
print('READY',root,flush=True)
