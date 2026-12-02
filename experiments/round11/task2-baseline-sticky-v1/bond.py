"""SI units. Contact-formed reversible elastic bridges between rigid surfaces."""
import numpy as np

PARAMETERS = dict(stiffness_N_m=0.00055, damping_Ns_m=3e-7, force_limit_N=3e-8,
                  opening_break_m=48e-6, shear_break_m=38e-6,
                  rearm_clearance_m=4e-6, rearm_clear_time_s=0.15)

def rotation(q):
    w,x,y,z=np.asarray(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

class SurfaceBond:
    def __init__(self):
        self.anchors=None
        self.blocked=False
        self.clear_time=0.
        self.rupture_anchors=None
        self.formed=self.broken=0

    def step(self,obj,Ro,finger,Rf,contact,dt,mass):
        if self.blocked:
            a,b=self.rupture_anchors
            separation=np.linalg.norm((finger+Rf@b)-(obj+Ro@a))
            clear=contact is None and separation>=PARAMETERS['rearm_clearance_m']
            self.clear_time=self.clear_time+dt if clear else 0.
            if self.clear_time>=PARAMETERS['rearm_clear_time_s']:
                self.blocked=False
        if self.anchors is None and contact is not None and not self.blocked:
            n=contact-obj
            length=np.linalg.norm(n)
            if length>1e-12:
                self.anchors=(Ro.T@(contact-obj),Rf.T@(contact-finger),Rf.T@(n/length))
                self.previous=np.zeros(3)
                self.formed+=1
        if self.anchors is None:
            return np.zeros(3),obj
        a,b,n=self.anchors
        target=finger+Rf@b
        surface=obj+Ro@a
        delta=target-surface
        axial=np.dot(delta,Rf@n)
        shear=np.linalg.norm(delta-axial*(Rf@n))
        p=PARAMETERS
        if axial>=p['opening_break_m'] or shear>=p['shear_break_m']:
            self.anchors=None
            self.blocked=True
            self.clear_time=0.
            self.rupture_anchors=(a,b)
            self.broken+=1
            return np.zeros(3),surface
        velocity=(delta-self.previous)/dt
        self.previous=delta.copy()
        # Limit discrete stiffness and damping for the actual mass and tick.
        # Use a common application point for equal/opposite wrenches.
        k,c=p['stiffness_N_m'],p['damping_Ns_m']
        k=min(k,1.6*mass/dt**2)
        c=min(c,0.55*mass/dt)
        force=k*delta+c*velocity
        magnitude=np.linalg.norm(force)
        if magnitude>p['force_limit_N']:
            force*=p['force_limit_N']/magnitude
        return force,(target+surface)*0.5

