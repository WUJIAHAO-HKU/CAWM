"""Causal weak co-motion evidence from public RGB fits and robot telemetry.

Compares a static-object hypothesis with constant hand-relative position using
the two cameras' reprojection Jacobians. It never reads simulator pose/contact
diagnostics. Missing or statistically ambiguous evidence stays unlabelled.
"""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import chi2

os.environ['CUDA_VISIBLE_DEVICES']='';torch.set_num_threads(1)
B=Path('/opt/qawm-contact/round11/contact-data-margin2-v6')


def covariance(position,observation,frame,noise_px):
    information=np.zeros((3,3))
    for k,T in zip(observation['intrinsic'][frame].double().numpy(),observation['camera_to_world'][frame].double().numpy()):
        point=T[:3,:3].T@(position-T[:3,3]);x,y,z=point
        if not np.isfinite(point).all() or z<=0:return None
        projection=np.array([[k[0,0]/z,0.,-k[0,0]*x/z**2],
                             [0.,k[1,1]/z,-k[1,1]*y/z**2]])@T[:3,:3].T
        information+=projection.T@projection/noise_px**2
    eigen=np.linalg.eigvalsh(information)
    if eigen[0]<=0 or eigen[-1]/eigen[0]>1e8:return None
    return np.linalg.inv(information)


def label(raw,reports):
    obs=raw['observations'];n=len(reports)
    target=torch.zeros(n-1);mask=torch.zeros(n-1,dtype=torch.bool);confidence=torch.zeros(n-1)
    estimates={};details=[]
    hands=obs['finger_tip_m'].double().numpy().mean(1)
    yaw=obs['hand_yaw_rad'].double().numpy().reshape(n)
    for frame,row in enumerate(reports):
        if not row.get('accepted'):continue
        point=np.asarray(row['position_m'],dtype=float)
        C=covariance(point,obs,frame,max(1.,float(row['metrics']['boundary_rms_px'])))
        if C is not None and np.sqrt(np.linalg.eigvalsh(C)[-1])<=25e-6:
            estimates[frame]=(point,C)
    for end in range(3,n):
        indices=[f for f in range(max(0,end-15),end+1) if f in estimates]
        if end not in estimates or len(indices)<4:continue
        position=np.asarray([estimates[f][0] for f in indices]);weights=np.asarray([np.linalg.inv(estimates[f][1]) for f in indices])
        theta=yaw[indices];co=np.cos(theta);si=np.sin(theta);R=np.zeros((len(indices),3,3))
        R[:,0,0]=co;R[:,0,1]=-si;R[:,1,0]=si;R[:,1,1]=co;R[:,2,2]=1.
        static=np.linalg.solve(weights.sum(0),np.einsum('nij,nj->i',weights,position))
        local_precision=np.einsum('nji,njk,nkl->nil',R,weights,R)
        local_rhs=np.einsum('nji,njk,nk->i',R,weights,position-hands[indices])
        local=np.linalg.solve(local_precision.sum(0),local_rhs)
        moving=hands[indices]+np.einsum('nij,j->ni',R,local)
        a=position-static;b=position-moving
        chi_static=float(np.einsum('ni,nij,nj->',a,weights,a));chi_hand=float(np.einsum('ni,nij,nj->',b,weights,b))
        df=3*len(indices)-3
        C=estimates[end][1];width=np.linalg.norm(obs['finger_tip_m'][end,1].numpy()-obs['finger_tip_m'][end,0].numpy())
        near=np.linalg.norm(position[-1]-hands[end])<50e-6+3*np.sqrt(np.linalg.eigvalsh(C)[-1]) and width<80e-6
        supported=bool(near and chi_static>chi2.ppf(.999,df) and chi_hand<chi2.ppf(.99,df) and chi_static-chi_hand>9.)
        details.append(dict(end=end,frames=indices,static_chi2=chi_static,hand_chi2=chi_hand,df=df,supported=supported))
        if supported:target[end-1]=.9;mask[end-1]=True;confidence[end-1]=.5
    return dict(attachment_target=target,attachment_mask=mask,attachment_confidence=confidence),details


def process(root):
    manifest=json.loads((root/'dataset/manifest.json').read_text());entry=manifest['episodes'][0]
    raw=torch.load(root/'dataset'/entry['shard'],map_location='cpu',weights_only=True)
    fitted=json.loads((root/'targets/manifest.json').read_text())['episodes'][0]
    reports=json.loads((root/'targets'/fitted['report']).read_text())
    result,details=label(raw,reports)
    output=root/'targets/visual-co-motion-v2.pt';temporary=output.with_suffix('.pt.tmp')
    torch.save(result,temporary);temporary.replace(output)
    report=dict(schema='qawm-public-visual-comotion-v2',episode_id=entry['episode_id'],
        positive_windows=int(result['attachment_mask'].sum()),fitted_frames=sum(bool(r.get('accepted')) for r in reports),
        labels='Weak ANY-finger co-motion evidence; not physical contact truth or an adhesion coefficient',
        data_source='Current/past accepted RGB fits, dual-view calibration and allowed robot telemetry only',
        physical_truth_read=False,negative_contact_labels_invented=False,
        covariance='Inverse sum of dual-view reprojection Jacobian information; >=1px image uncertainty',
        support='At least4 accepted past/current frames in16-frame history; static p<.001, hand-relative p>.01, chi2 gain>9',
        confidence=.5,statistical_model_uncertainty_calibration='Not yet validated on independent test data',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        public_shard_sha256=entry['sha256'],output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),details=details)
    path=root/'targets/visual-co-motion-v2.json';temporary=path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(report,indent=2));temporary.replace(path)
    return report


if __name__=='__main__':
    pending=set(range(2026111401,2026111409));deadline=time.time()+24*3600
    while pending and time.time()<deadline:
        for seed in sorted(pending):
            root=B/str(seed)
            if not (root/'TERMINAL.json').exists():continue
            if (root/'targets/visual-co-motion-v2.json').exists():pending.remove(seed);continue
            report=process(root);print(json.dumps({k:report[k] for k in ('episode_id','positive_windows','fitted_frames')}),flush=True)
            pending.remove(seed)
        if pending:time.sleep(20)
