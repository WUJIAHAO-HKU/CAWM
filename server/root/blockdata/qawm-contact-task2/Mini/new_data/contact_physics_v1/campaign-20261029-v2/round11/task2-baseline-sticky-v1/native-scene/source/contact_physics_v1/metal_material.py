"""Deterministic brushed-steel appearance, with no collider or mass modification."""
from pathlib import Path
import numpy as np

FINISH_PROFILES={
    'brushed':dict(name='cool satin stainless steel',color=(.78,.84,.91),roughness=.31),
    'polished':dict(name='polished stainless steel',color=(.88,.91,.94),roughness=.19),
    'gold-pvd':dict(name='satin gold PVD-coated steel',color=(1.0,.66,.28),roughness=.24),
}

def finish_profile(finish):
    try:return FINISH_PROFILES[finish]
    except KeyError as exc:raise ValueError('Unknown metal finish: '+str(finish)) from exc

def make_textures(directory,finish='brushed'):
    from PIL import Image, ImageFilter
    profile=finish_profile(finish)
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(271026);size=512
    grain=rng.normal(0,1,(size,size))
    brushed=np.asarray(Image.fromarray(np.uint8(np.clip(128+grain*24,0,255))).filter(ImageFilter.GaussianBlur(.5)),dtype=float)/255.-.5
    # Fine directional machining lines and sparse shallow scratches: optical
    # texture only, never displacement or simulated contact roughness.
    bands=rng.normal(0,.012,(size,1))
    scratches=np.zeros((size,size))
    for _ in range(95):
        row=int(rng.integers(size));start=int(rng.integers(size-40))
        stop=min(size,start+int(rng.integers(20,170)))
        scratches[row,start:stop]=rng.uniform(-.035,.035)
    level=np.clip(.76+brushed*.09+bands+scratches,.64,.86)
    color=np.stack([level*channel for channel in profile['color']],axis=-1)
    rough=np.clip(profile['roughness']+brushed*.08+bands*1.6+scratches,.12,.42)
    stem=finish.replace('-','_')
    files={'basecolor':directory/(stem+'_basecolor.png'),'roughness':directory/(stem+'_roughness.png')}
    for key,array in [('basecolor',color),('roughness',rough)]:
        if not files[key].exists():Image.fromarray(np.uint8(array*255)).save(files[key])
    return files

def make_studio_environment(directory):
    from PIL import Image
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    path=directory/'studio-reflections-v1.png'
    y,x=np.mgrid[0:512,0:1024];u=x/1024.;v=y/512.
    value=.48+.10*np.cos((v-.45)*np.pi)
    for center,width in ((.08,.055),(.35,.10),(.68,.065),(.89,.035)):
        dx=np.minimum(abs(u-center),1-abs(u-center))
        value+=.33*np.exp(-(dx/width)**8)*np.exp(-((v-.48)/.32)**8)
    rgb=np.stack([value*.97,value*.985,value],axis=-1)
    if not path.exists():Image.fromarray(np.uint8(np.clip(rgb,0,1)*255)).save(path)
    return path

def apply_brushed_metal(stage,ball_prim_path,radius_stage_units,texture_dir,shape='sphere',finish='brushed'):
    from pxr import UsdGeom, UsdShade, Sdf, Gf
    textures=make_textures(Path(texture_dir)/finish,finish=finish)
    # A UV-mapped appearance shell follows the existing rigid ball. Its radius
    # differs by 0.05 percent only; it has no collision or rigid-body API.
    mesh=UsdGeom.Mesh.Define(stage,ball_prim_path+'/BrushedSteelSurface')
    points=[];normals=[];uv=[];indices=[];counts=[];ny,nx=48,96
    for j in range(ny+1):
        theta=np.pi*j/ny
        for i in range(nx+1):
            phi=2*np.pi*i/nx;n=(np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta))
            normals.append(n);points.append(tuple(float(v*radius_stage_units*1.0005) for v in n));uv.append((i/nx,j/ny))
    for j in range(ny):
        for i in range(nx):
            a=j*(nx+1)+i;indices.extend([a,a+nx+1,a+nx+2,a+1]);counts.append(4)
    if shape=='cube':
        points=[];normals=[];uv=[];indices=[];counts=[]
        for axis in range(3):
            a=(axis+1)%3;b=(axis+2)%3
            for sign in (-1,1):
                face=[]
                corners=[(-1,-1),(1,-1),(1,1),(-1,1)]
                if sign<0:corners.reverse()
                for x,y in corners:
                    p=[0.,0.,0.];p[axis]=sign;p[a]=x;p[b]=y
                    n=[0.,0.,0.];n[axis]=sign
                    face.append(len(points));points.append(tuple(v*radius_stage_units*1.0005 for v in p))
                    normals.append(tuple(n));uv.append(((x+1)/2,(y+1)/2))
                indices.extend(face);counts.append(4)
    elif shape!='sphere':raise ValueError('Unknown appearance shape')
    mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateNormalsAttr(normals);mesh.SetNormalsInterpolation('vertex');mesh.CreateSubdivisionSchemeAttr('none')
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st',Sdf.ValueTypeNames.TexCoord2fArray,UsdGeom.Tokens.vertex).Set(uv)
    profile=finish_profile(finish)
    material=UsdShade.Material.Define(stage,ball_prim_path+'/SteelMaterial')
    shader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('Surface'));shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('metallic',Sdf.ValueTypeNames.Float).Set(.9)
    shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(profile['roughness'])
    reader=UsdShade.Shader.Define(stage,material.GetPath().AppendChild('UV'));reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');reader.CreateOutput('result',Sdf.ValueTypeNames.Float2)
    for key,input_name in [('basecolor','diffuseColor'),('roughness','roughness')]:
        tex=UsdShade.Shader.Define(stage,material.GetPath().AppendChild(key));tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(str(textures[key].resolve()))
        tex.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('sRGB' if key=='basecolor' else 'raw')
        tex.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(),'result')
        output='rgb' if key=='basecolor' else 'r';kind=Sdf.ValueTypeNames.Float3 if key=='basecolor' else Sdf.ValueTypeNames.Float
        tex.CreateOutput(output,kind);shader.CreateInput(input_name,kind).ConnectToSource(tex.ConnectableAPI(),output)
    shader.CreateOutput('surface',Sdf.ValueTypeNames.Token);material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    return {'style':'Machined steel v4','finish':finish,'finish_name':profile['name'],'shape':shape,'base_color_multiplier':profile['color'],'roughness_base':profile['roughness'],'textures':{k:str(v) for k,v in textures.items()},'collision_modified':False,'shell_radius_ratio':1.0005,
            'roughness_scope':'Visual only; no contact or geometry displacement','texture_seed':271026}
