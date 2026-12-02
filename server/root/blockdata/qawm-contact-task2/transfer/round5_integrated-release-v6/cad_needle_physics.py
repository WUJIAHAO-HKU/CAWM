"""Independent CAD contact predictor. No simulator object/contact inputs.

Original nonconvex tapered-groove geometry is a union of adjacent convex slabs,
not its overall convex hull. SAT is a differentiable piecewise contact proxy;
one contact per finger and vertex support are retained from the existing solver.
"""
from dataclasses import dataclass,replace,fields
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
import torch
import torch.nn.functional as F
from Mini.contact_physics_v1.native_model.physics import CubePhysics,PhysicalState,quaternion_matrix
from robot_geometry import DeclaredNeedleCAD


@dataclass
class NeedlePhysicalState(PhysicalState):
    finger_rotation_m: torch.Tensor|None=None
    hand_position_m: torch.Tensor|None=None
    finger_angular_velocity_rad_s: torch.Tensor|None=None

    def repeat_interleave(self,n):
        return type(self)(**{f.name:None if getattr(self,f.name) is None else getattr(self,f.name).repeat_interleave(n,0) for f in fields(self)})

    def detach(self):
        return type(self)(**{f.name:None if getattr(self,f.name) is None else getattr(self,f.name).detach() for f in fields(self)})


def _directions(rows):
    out=[]
    for row in rows:
        length=np.linalg.norm(row)
        if length<1e-12:continue
        row=row/length
        if not any(abs(row@old)>1-1e-8 for old in out):out.append(row)
    return np.asarray(out)


def decompose_cad(cad):
    pieces=[[],[]];report=[]
    for mesh in cad.colliders:
        i=cad.bodies.index(mesh['body_path'])
        vertices=np.asarray(mesh['local_vertices_m'],float)
        triangles=np.asarray(mesh['triangles'],int)
        # Micrometre scale is used only for static CAD convex-hull arithmetic.
        v=vertices*1e6
        meshvolume=abs(np.einsum('ij,ij->i',v[triangles[:,0]],np.cross(v[triangles[:,1]],v[triangles[:,2]])).sum()/6)
        if mesh['collider_path'].endswith('/MiniNeedleTip'):
            if len(v)!=100:raise ValueError('Unknown CAD tip topology')
            # Asset has25 cross-section stations, each 4 vertices: proximal
            # lower/upper and distal lower/upper. Never fill across the groove.
            slabs=[v[4*j:4*j+8] for j in range(24)]
        elif mesh['collider_path'].endswith('/MiniNeedle') and len(v)==48:
            slabs=[v]
        else:raise ValueError('Only the audited four CAD colliders are supported')
        volume=0.;surface_bound=0.
        for slab in slabs:
            if len(slab)==8:
                # A convex quadrilateral's two triangulations differ by a
                # piecewise-linear height function. Its maximum is attained at
                # the intersection of their projected diagonals. Equal 2D
                # coordinates give an explicit Euclidean correspondence, so
                # this height difference bounds surface/depth displacement.
                for order in ((0,1,5,4),(2,3,7,6),(0,2,6,4),(1,3,7,5),(0,1,3,2),(4,5,7,6)):
                    quad=slab[list(order)];choices=[]
                    for axes in ((0,1),(0,2),(1,2)):
                        a=quad[2,list(axes)]-quad[0,list(axes)]
                        b=quad[3,list(axes)]-quad[1,list(axes)]
                        matrix=np.stack((a,-b),1)
                        choices.append((abs(np.linalg.det(matrix)),axes,matrix))
                    determinant,axes,matrix=max(choices,key=lambda row:row[0])
                    if determinant<1e-12:raise ValueError('Degenerate declared slab face')
                    alpha,beta=np.linalg.solve(matrix,quad[1,list(axes)]-quad[0,list(axes)])
                    if not (-1e-8<=alpha<=1+1e-8 and -1e-8<=beta<=1+1e-8):
                        raise ValueError('Declared slab face projection must be convex')
                    other=next(i for i in range(3) if i not in axes)
                    delta=abs((quad[0]+alpha*(quad[2]-quad[0]))[other]-(quad[1]+beta*(quad[3]-quad[1]))[other])
                    surface_bound=max(surface_bound,float(delta))
            hull=ConvexHull(slab);volume+=hull.volume
            normals=_directions(hull.equations[:,:3])
            edges=_directions([slab[a]-slab[b] for tri in hull.simplices for a,b in [(tri[0],tri[1]),(tri[1],tri[2]),(tri[2],tri[0])]])
            pieces[i].append(dict(vertices=slab*1e-6-cad.datums[i],normals=normals,edges=edges))
        relative=abs(volume-meshvolume)/meshvolume
        report.append(dict(path=mesh['collider_path'],mesh_volume_um3=meshvolume,pieces_volume_um3=volume,
                           relative_volume_error=relative,pieces=len(slabs),overall_hull_volume_um3=ConvexHull(v).volume,
                           maximum_surface_displacement_bound_um=surface_bound))
        if surface_bound>0.1 or relative>.001:
            raise ValueError(f'CAD surrogate exceeds preregistered0.1um surface bound: {report[-1]}')
    return pieces,report


class CADNeedleCubePhysics(CubePhysics):
    def __init__(self,cfg,cad_path):
        self.cad=DeclaredNeedleCAD(cad_path)
        self.pieces,self.geometry_report=decompose_cad(self.cad)
        q=np.zeros(7);f=np.zeros(2);poses=self.cad.forward(q,f)
        points=np.stack([poses[name][:3,:3]@self.cad.datums[i]+poses[name][:3,3] for i,name in enumerate(self.cad.bodies)])
        offset=float(np.linalg.norm(points[1]-points[0]))
        # Declared scene servo:50um/s per finger,7.5N/m,3uN force cap.
        super().__init__(replace(cfg,finger_command_tip_offset_m=offset,
            finger_closure_stiffness_n_m=7.5,finger_max_force_n=3e-6))
        self.maximum_actual_aperture_speed_m_s=100e-6
        self._constant_cache={}
        self.maximum_cad_radius_m=max(float(np.linalg.norm(piece["vertices"],axis=-1).max()) for rows in self.pieces for piece in rows)

    def _complete(self,state):
        if not isinstance(state,NeedlePhysicalState) or state.finger_rotation_m is None or state.hand_position_m is None:
            raise ValueError('CAD physics requires current-public-telemetry finger rotations and hand position')
        return super()._complete(state)

    def _finger_contact(self,state):
        cube,lever=self._vertices(state)
        cube_axes=quaternion_matrix(state.object_quaternion_wxyz).transpose(-1,-2)
        gaps=[];normals=[];levers=[]
        for finger in range(2):
            rotation=state.finger_rotation_m[:,finger]
            candidates=[]
            # Two vectorized groups: convex body and24small tapered slabs.
            # Constants are cached; physical state/action tensors stay in AD.
            for size in (48,8):
                key=(finger,size,str(cube.device),str(cube.dtype))
                if key not in self._constant_cache:
                    rows=[p for p in self.pieces[finger] if len(p['vertices'])==size]
                    def packed(name):
                        n=max(len(p[name]) for p in rows)
                        a=np.zeros((len(rows),n,3))
                        for j,p in enumerate(rows):a[j,:len(p[name])]=p[name]
                        return cube.new_tensor(a)
                    self._constant_cache[key]=(packed('vertices'),packed('normals'),packed('edges'))
                local,face_local,edge_local=self._constant_cache[key]
                world=torch.einsum('bij,knj->bkni',rotation,local)+state.finger_tip_m[:,finger,None,None]
                face=torch.einsum('bij,knj->bkni',rotation,face_local)
                edges=torch.einsum('bij,knj->bkni',rotation,edge_local)
                cross=torch.cross(cube_axes[:,None,:,None,:],edges[:,:,None,:,:],dim=-1).flatten(2,3)
                axes=torch.cat((cube_axes[:,None].expand(-1,len(local),-1,-1),face,cross),2)
                length=axes.norm(dim=-1,keepdim=True)
                axes=axes/length.clamp_min(1e-12)
                # Relative coordinates avoid cancellation at millimetre offsets.
                a=torch.einsum('bkai,bni->bkan',axes,cube-state.object_position_m[:,None])
                b=torch.einsum('bkai,bkni->bkan',axes,world-state.object_position_m[:,None,None])
                positive=a.amin(-1)-b.amax(-1)
                negative=b.amin(-1)-a.amax(-1)
                separation=torch.maximum(positive,negative)
                separation=separation.masked_fill(length.squeeze(-1)<1e-8,-float('inf'))
                gap,index=separation.max(-1)
                axis=axes.gather(2,index[:,:,None,None].expand(-1,-1,1,3)).squeeze(2)
                sign=torch.where(positive.gather(2,index[:,:,None])>=negative.gather(2,index[:,:,None]),1.,-1.)
                normal=axis*sign
                support=(lever[:,None]*normal[:,:,None]).sum(-1)
                # Face/edge support centroid avoids arbitrary single-corner torque.
                weight=(support<=support.amin(-1,keepdim=True)+1e-10).to(cube.dtype)
                contact=(lever[:,None]*weight[...,None]).sum(2)/weight.sum(-1,keepdim=True).clamp_min(1)
                candidates.append((gap,normal,contact))
            all_gap=torch.cat([v[0] for v in candidates],1)
            gap,index=all_gap.min(1)
            normal=torch.cat([v[1] for v in candidates],1).gather(1,index[:,None,None].expand(-1,1,3)).squeeze(1)
            contact=torch.cat([v[2] for v in candidates],1).gather(1,index[:,None,None].expand(-1,1,3)).squeeze(1)
            gaps.append(gap);normals.append(normal);levers.append(contact)
        return torch.stack(gaps,1),torch.stack(normals,1),torch.stack(levers,1)

    def _gaps_complete(self,state):
        gap,normal,_=self._finger_contact(state)
        vertices,_=self._vertices(state);surfaces=self._surface(vertices,state)
        support,index=(vertices[...,2]-surfaces).min(-1,keepdim=True)
        return torch.cat((gap,support),-1),-normal,surfaces.gather(-1,index)

    def _contacts(self,state):
        gap,normal,lever=self._finger_contact(state)
        vertices,vertex_lever=self._vertices(state)
        boundary=state.finger_velocity_m_s
        angular=state.finger_angular_velocity_rad_s
        if angular is not None:
            boundary=boundary+torch.cross(angular,state.object_position_m[:,None]+lever-state.finger_tip_m,dim=-1)
        return (torch.cat((gap,vertices[...,2]-self._surface(vertices,state)),-1),
            torch.cat((normal,state.object_position_m.new_tensor([0.,0.,1.]).expand(len(gap),8,3)),1),
            torch.cat((lever,vertex_lever),1),torch.cat((boundary,torch.zeros_like(vertex_lever)),1))

    def _actuator_step(self,state,action,dt):
        c=self.cfg
        aperture=(state.commanded_aperture_m+action[:,4:5]*c.max_aperture_speed_m_s*dt).clamp(0,c.max_aperture_m)
        old_axis=state.finger_tip_m[:,1]-state.finger_tip_m[:,0]
        spacing=old_axis.norm(dim=-1,keepdim=True)
        axis=old_axis/spacing.clamp_min(1e-12)
        angle=action[:,3]*c.max_yaw_speed_rad_s*dt
        co,si=angle.cos(),angle.sin();zero=torch.zeros_like(co);one=torch.ones_like(co)
        r=torch.stack((co,-si,zero,si,co,zero,zero,zero,one),-1).reshape(-1,3,3)
        target=aperture+c.finger_command_tip_offset_m
        delta=(target-spacing).clamp(-self.maximum_actual_aperture_speed_m_s*dt,self.maximum_actual_aperture_speed_m_s*dt)
        # World-yaw rotation is about the current measured/predicted hand origin.
        # Translation moves that origin. CAD rotations turn with the hand.
        translation=action[:,:3]*c.max_translation_speed_m_s*dt
        before=state.finger_tip_m-state.hand_position_m[:,None]
        fingers=torch.einsum('bij,bnj->bni',r,before)+state.hand_position_m[:,None]+translation[:,None]
        rotated_axis=torch.einsum('bij,bj->bi',r,axis)
        fingers=fingers+torch.stack((-rotated_axis,rotated_axis),1)*delta[:,None]/2
        rotations=torch.einsum('bij,bnjk->bnik',r,state.finger_rotation_m)
        angular=torch.stack((zero,zero,action[:,3]*c.max_yaw_speed_rad_s),-1)[:,None].expand(-1,2,-1)
        return replace(state,finger_tip_m=fingers,finger_velocity_m_s=(fingers-state.finger_tip_m)/dt,
            finger_rotation_m=rotations,hand_position_m=state.hand_position_m+translation,
            finger_angular_velocity_rad_s=angular,commanded_position_m=state.commanded_position_m+translation,
            commanded_yaw_rad=state.commanded_yaw_rad+angle[:,None],commanded_aperture_m=aperture)
