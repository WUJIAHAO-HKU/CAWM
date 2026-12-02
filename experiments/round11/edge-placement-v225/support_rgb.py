"""Calibrated dual-view silhouette factor for the cube–platform support edge.
Inputs: RGB, camera matrices, plane height, cube size. No force, stage,
simulator object pose or future frame is accessible to the estimator.
"""
import itertools,json,sys
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
DIR=np.column_stack((np.cos(np.arange(16)*np.pi/8),np.sin(np.arange(16)*np.pi/8)))
CORNERS=np.array(list(itertools.product([-25.,25.],repeat=3)))
def outline(im):
    b,g,r=cv2.split(im.astype(np.int16))
    m=((r>22)&(g>13)&(r<202)&(g<185)&(r-b>17)&(g-b>11)&(r>g*.93)).astype('uint8')
    n,lab,stats,_=cv2.connectedComponentsWithStats(m)
    if n<2:return None
    idx=1+np.argmax(stats[1:,4]);area=stats[idx,4]
    if not 70<area<22000:return None
    yy,xx=np.where(lab==idx);h=cv2.convexHull(np.column_stack((xx,yy)).astype('float32')).reshape(-1,2)
    return h,(h@DIR.T).max(axis=0)+.35
class SupportObserver:
    def __init__(self):self.last=None
    def step(self,imgs,K,T,plane):
        forms=[outline(v) for v in imgs]
        if any(v is None for v in forms):return dict(valid=False)
        # A local origin near the camera stabilizes the numerical fit.
        origin=np.array([T[0,0,3],T[0,1,3],plane])
        uv=[np.mean([f[0].min(0),f[0].max(0)],axis=0) for f in forms]
        directions=[]
        for j in range(2):
            ray=T[j,:3,:3]@np.linalg.solve(K[j],np.r_[uv[j],1]);directions.append(ray/np.linalg.norm(ray))
        M=np.array([np.eye(3)-np.outer(u,u) for u in directions]);eyes=(T[:,:3,3]-origin)*1e6
        centre=np.linalg.solve(M.sum(0),np.sum([a@p for a,p in zip(M,eyes)],axis=0))
        def calc(v,supported=False):
            rot=Rotation.from_rotvec(v[-3:]).as_matrix()
            verts=CORNERS@rot.T
            xyz=np.r_[v[:2],-verts[:,2].min()] if supported else v[:3]
            pts=verts+xyz
            dif=[]
            for j,(_,obs) in enumerate(forms):
                cam=(pts-eyes[j])@T[j,:3,:3];q=cam@K[j].T
                pix=q[:,:2]/q[:,2,None]
                dif.extend((pix@DIR.T).max(0)-obs)
            return np.array(dif),pts,xyz
        seeds=[np.r_[centre,np.zeros(3)]]
        if self.last is not None:seeds.insert(0,np.r_[centre,self.last[3:]])
        fits=[least_squares(lambda v:calc(v)[0],seed,loss='soft_l1',f_scale=1.8,max_nfev=45,x_scale=[5,5,5,.3,.3,.3]) for seed in seeds]
        fit=min(fits,key=lambda f:f.cost)
        diff,points,xyz=calc(fit.x);gap=float(points[:,2].min())
        on=least_squares(lambda v:calc(v,True)[0],np.r_[fit.x[:2],fit.x[3:]],loss='soft_l1',f_scale=1.8,
                         max_nfev=40,x_scale=[5,5,.3,.3,.3])
        constrained,_,_=calc(on.x,True)
        rmse=np.sqrt(np.mean(diff.reshape(2,-1)**2,axis=1))
        free_err=float(np.median(np.abs(diff)));ground_err=float(np.median(np.abs(constrained)))
        # Squared reprojection-cost difference and signed clearance are distinct
        # pieces of evidence. This is a declared observation score, not a
        # fitted probability of normal force.
        excess=max(0.,ground_err-free_err)
        odds=3.5-(max(0,gap-1.5)/2.4)**2-(excess/1.6)**2
        per_view_median=np.median(np.abs(diff.reshape(2,-1)),axis=1)
        valid=bool(np.max(rmse)<9. and per_view_median.max()<3. and gap>=-4. and np.isfinite(gap))
        if valid:self.last=fit.x
        return dict(valid=valid,score=float(1/(1+np.exp(-np.clip(odds,-50,50)))) if valid else None,
            gap_um=gap,rms_px=rmse.tolist(),free_error_px=free_err,supported_error_px=ground_err,
            position_m=(xyz*1e-6+origin).tolist(),rotation_vector=fit.x[3:].tolist())
def measure(folder,output):
    rows=[json.loads(l) for l in (folder/'trace.jsonl').read_text().splitlines()]
    plane=json.loads((folder/'binding.json').read_text())['origin_m'][2]
    obs=SupportObserver()
    with output.open('w') as out:
        for row in rows[11::12]:
            i=row['i'];imgs=[cv2.imread(str(folder/'frames'/f'{i:04d}_{v}.jpg')) for v in ['fixed_detail','wrist']]
            result=obs.step(imgs,np.asarray(row['K']),np.asarray(row['T']),plane)
            out.write(json.dumps(dict(t=row['t'],**result))+'\n')
if __name__=='__main__':measure(Path(sys.argv[1]),Path(sys.argv[2]))
