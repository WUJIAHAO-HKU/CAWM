import numpy as np
import pytest
import torch
from qawm_assembly.contact_physics_v1.vision import CameraCalibration, RGBGeometryEstimator

def cameras(size=192):
    K=np.array([[180.,0,size/2],[0,180.,size/2],[0,0,1.]])
    transforms=[]
    for position in (np.array([0.,0.,-500e-6]),np.array([160e-6,40e-6,-500e-6])):
        target=np.array([0.,0.,25e-6]);forward=target-position;forward/=np.linalg.norm(forward)
        right=np.cross(np.array([0.,1.,0.]),forward);right/=np.linalg.norm(right)
        down=np.cross(forward,right);T=np.eye(4);T[:3,:3]=np.stack((right,down,forward),1);T[:3,3]=position;transforms.append(T)
    return np.stack([K,K]),np.stack(transforms)

def render_scene(size=192,bead=True,table=True):
    K,T=cameras(size);images=np.full((2,size,size,3),.06,dtype=np.float32)
    position=np.array([0.,0.,25e-6]);radius=25e-6
    normal=np.array([.08,-.05,1.]);normal/=np.linalg.norm(normal);offset=7e-6
    marker_xy=[(-100e-6,-90e-6),(100e-6,-70e-6),(20e-6,100e-6)]
    marker_colors=[(.05,.1,.95),(.05,.9,.9),(.55,.05,.9)]
    y,x=np.mgrid[:size,:size];uv=np.stack((x,y,np.ones_like(x)),-1)
    for v in range(2):
        rays=uv@np.linalg.inv(K[v]).T@T[v,:3,:3].T;rays/=np.linalg.norm(rays,axis=-1,keepdims=True)
        origin=T[v,:3,3];relative=position-origin;distance2=np.sum(relative**2)-np.sum(rays*relative,axis=-1)**2
        if bead:images[v][distance2<radius**2]=[1.,.25,.02]
        if table:
            for (mx,my),color in zip(marker_xy,marker_colors):
                mz=(offset-normal[0]*mx-normal[1]*my)/normal[2]
                point=np.array([mx,my,mz]);local=T[v,:3,:3].T@(point-origin);q=K[v]@local;q=q[:2]/q[2]
                images[v][(x-q[0])**2+(y-q[1])**2<3.2**2]=color
        goal=np.array([85e-6,20e-6,(offset-normal[0]*85e-6-normal[1]*20e-6)/normal[2]])
        local=T[v,:3,:3].T@(goal-origin);q=K[v]@local;q=q[:2]/q[2]
        images[v][(x-q[0])**2+(y-q[1])**2<4**2]=[.1,1.,.1]
    return torch.from_numpy(images).permute(0,3,1,2)[None],CameraCalibration(torch.tensor(K)[None].float(),torch.tensor(T)[None].float()),position,radius,normal,offset

def test_metric_sphere_radius_and_tilted_nonzero_table():
    images,camera,p,r,n,d=render_scene();g=RGBGeometryEstimator()(images,camera)
    assert torch.linalg.vector_norm(g.position[0]-torch.tensor(p))<3e-6
    assert abs(g.radius.item()-r)<3e-6
    assert g.confidence.item()>.4
    assert g.table_confidence.item()>.4
    assert abs(g.table_offset.item()-d)<2e-6
    assert torch.dot(g.table_normal[0],torch.tensor(n).float())>.99
    assert g.goal_confidence.item()>.3

def test_occlusion_degrades_and_never_injects_state():
    images,camera,*_=render_scene();estimator=RGBGeometryEstimator();previous=estimator(images,camera)
    blocked=images.clone();blocked[:,1]=0
    g=estimator(blocked,camera,previous)
    assert not g.visible[0,1]
    assert g.confidence.item()<previous.confidence.item()
    assert torch.trace(g.covariance[0])>torch.trace(previous.covariance[0])
    missing=estimator(torch.zeros_like(images),camera)
    assert missing.confidence.item()==0 and missing.radius.item()==0

def test_calibration_and_image_contract():
    images,camera,*_=render_scene()
    with pytest.raises(ValueError):RGBGeometryEstimator()(images[:,0],camera)
    with pytest.raises(ValueError):RGBGeometryEstimator()(images+1,camera)
