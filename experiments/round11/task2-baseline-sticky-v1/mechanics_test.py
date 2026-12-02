"""Deterministic SI point-mass fixture at the actual Task2 mass, timestep and speed."""
from bond import SurfaceBond,PARAMETERS
import numpy as np,json

def run():
    dt=1/600;mass=7800*(50e-6)**3
    cube=np.zeros(3);finger=np.array([25e-6,0.,0.]);I=np.eye(3)
    bond=SurfaceBond()
    F,_=bond.step(cube,I,finger,I,None,dt,mass)
    assert not bond.formed and not np.any(F)
    bond.step(cube,I,finger,I,finger.copy(),dt,mass)
    v=np.zeros(3);start=finger.copy()
    for _ in range(200):
        finger[2]+=2e-4*dt
        F,_=bond.step(cube,I,finger,I,None,dt,mass)
        v+=dt*(F/mass-[0.,0.,9.81])
        cube+=v*dt
    follow_um=cube[2]*1e6
    assert bond.anchors is not None and follow_um>40
    # Mechanical shear against a support, prescribed held cube for fixture.
    for _ in range(150):
        finger[1]+=2e-4*dt
        F,_=bond.step(cube,I,finger,I,None,dt,mass)
        if bond.broken:break
    assert bond.broken==1 and not np.any(F)
    b=SurfaceBond();assert b.anchors is None and not b.formed
    return dict(scope='isolated_point_mass_fixture',follow_um=follow_um,
                finger_travel_um=(finger[2]-start[2])*1e6,ruptured=True,parameters=PARAMETERS)
if __name__=='__main__':print(json.dumps(run()))

