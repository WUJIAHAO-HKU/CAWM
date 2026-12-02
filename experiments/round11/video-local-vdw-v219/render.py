"""Render the integrated rigid states and tracked material point, in micrometres."""
from pathlib import Path
import itertools, subprocess, json
import cv2, numpy as np, imageio_ffmpeg
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D=Path(__file__).resolve().parent
data=np.genfromtxt(D/'witness-3200.csv',delimiter=',',names=True)
control=np.genfromtxt(D/'matchedlift.csv',delimiter=',',names=True)
horizontal=np.genfromtxt(D/'matchedslide.csv',delimiter=',',names=True)
assert len(data)==31080 and np.allclose(np.diff(data['t']),1/1200)
events=np.genfromtxt(D/'witness-3200.part.events',delimiter=',',names=True)
detach=events['t'][events['strong']==0][-1]
fig,axes=plt.subplots(3,1,figsize=(8.8,7.1),sharex=True,layout='constrained')
t=data['t']; ix=t>16.70
for ax in axes:
    ax.axvspan(16.70,18.7,color='#e1edf6');ax.axvspan(19.0,20.9,color='#f7ecd8')
    ax.axvline(detach,color='#38434a',ls=':',lw=1);ax.grid(axis='y',alpha=.2)
at_open=np.argmin(abs(t-16.70))
for key,label,color in [('tip_y','Right asperity','#007771'),('patch_y','Original material point','#ba6916')]:
    axes[0].plot(t[ix],data[key][ix]-data[key][at_open],label=label,color=color)
axes[0].set_ylabel('Lateral travel (µm)');axes[0].legend(loc='lower right')
for key,label,color in [('original_gap_um','Original point to sphere','#ba6916'),('gap_um','Nearest surface to sphere','#007771')]:
    axes[1].plot(t[ix],np.maximum(data[key][ix]*1000,0),label=label,color=color)
axes[1].set_yscale('symlog',linthresh=1);axes[1].set_ylabel('Surface gap (nm)');axes[1].legend(loc='upper left')
for seq,label,color,style in [(data,'Forward–downward cut + retreat','#007771','-'),(control,'Direct retreat','#b65a48','--'),(horizontal,'Horizontal pass + retreat','#6076a4',':')]:
    axes[2].plot(t[ix],seq['force_nN'][ix],label=label,color=color,linewidth=1.5,ls=style)
axes[2].legend(loc='center right',fontsize=8);axes[2].set_ylabel('Right attraction (nN)');axes[2].set_xlabel('Simulation time (s)');axes[2].set_xlim(16.7,25.9)
fig.suptitle('Local dispersion model in air  |  Uncalibrated material parameters')
fig.savefig(D/'release_traces.png',dpi=170);plt.close(fig)

cv2.setNumThreads(1)
signs=np.array(list(itertools.product((-1,1),repeat=3)))
faces=[[0,1,3,2],[4,5,7,6],[0,1,5,4],[2,3,7,6],[0,2,6,4],[1,3,7,5]]
def rotation(row):
    w,x,y,z=[row[k] for k in ['qw','qx','qy','qz']]
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
def label(img,msg,x,y,size=.53,colour=(225,229,228)):
    cv2.putText(img,msg,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,colour,1,cv2.LINE_AA)
def panel(row,near):
    img=np.full((392,584,3),(36,33,29),np.uint8)
    pos=np.array([row[k] for k in ['x','y','z']])
    R=rotation(row);points=pos+25*signs@R.T
    look=np.array([-.5,-.83,.59] if not near else [.76,.60,.35]);look/=np.linalg.norm(look)
    right=np.cross([0,0,1],look);right/=np.linalg.norm(right);up=np.cross(look,right)
    center=pos if near else np.array([-75,0,43]);scale=4.0 if near else 1.14
    def proj(points):
        v=np.asarray(points)-center
        return np.round(np.stack([292+scale*(v@right),208-scale*(v@up)],axis=-1)).astype(np.int32)
    floor=np.array([[-250,-175,0],[100,-175,0],[100,175,0],[-250,175,0]])
    cv2.fillConvexPoly(img,proj(floor),(78,75,69),cv2.LINE_AA)
    target=np.array([[-25,-25,0],[25,-25,0],[25,25,0],[-25,25,0]])
    cv2.polylines(img,[proj(target)],True,(175,200,68),2,cv2.LINE_AA)
    # Sorted polygons and round local asperities. Shafts are schematic.
    painters=[]
    for i,face in enumerate(faces):
        v=points[face];n=np.mean(v,axis=0)-pos;n/=np.linalg.norm(n)
        shade=.64+.30*max(0,n@np.array([.3,-.35,.84]))
        painters.append((np.mean(v@look),'face',v,tuple(int(u*shade) for u in (78,180,233))))
    for tag,col in [('left',(192,176,156)),('tip',(177,213,206))]:
        j=np.array([row[f'{tag}_{k}'] for k in 'xyz'])
        painters.append((j@look,'jaw',j,col))
    for _,kind,p,col in sorted(painters,key=lambda x:x[0]):
        if kind=='face':
            shape=proj(p);cv2.fillConvexPoly(img,shape,col,cv2.LINE_AA);cv2.polylines(img,[shape],True,(58,70,79),1,cv2.LINE_AA)
        else:
            px,other=proj([p,p+[0,0,65]])
            cv2.line(img,px,other,col,max(2,round(scale*3)),cv2.LINE_AA);cv2.circle(img,px,max(3,round(scale*3.9)),col,-1,cv2.LINE_AA)
    if near and row['original_gap_um']!=-1:
        dot=proj([row[f'patch_{k}'] for k in 'xyz'])
        cv2.circle(img,dot,4,(176,60,230),-1,cv2.LINE_AA);cv2.circle(img,dot,5,(245,235,234),1,cv2.LINE_AA)
    label(img,'LOCAL CONTACT VIEW' if near else 'PLATFORM VIEW',14,25)
    if near:label(img,'Magenta dot: original material point',14,375,.47)
    return img
def writer(file,fps):
    return subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','error','-y','-f','rawvideo',
       '-pix_fmt','bgr24','-s','1200x556','-r',str(fps),'-i','-','-an','-c:v','libx264','-preset','veryfast',
       '-crf','18','-threads','3','-pix_fmt','yuv420p','-movflags','+faststart',str(D/file)],stdin=subprocess.PIPE)
normal=writer('full_local_vdw_60fps.mp4',60);slow=writer('release_local_vdw_4x.mp4',30)
counts=[0,0]
for i in range(9,len(data),10):
    row=data[i];t=row['t'];use_normal=i%20==9;use_slow=t>=16.4
    if not use_normal and not use_slow:continue
    img=np.full((556,1200,3),(31,28,25),np.uint8)
    img[53:445,12:596]=panel(row,False);img[53:445,604:1188]=panel(row,True)
    label(img,'LOCAL CONTACT DYNAMICS   /   DISPERSION IN AIR',15,34,.82)
    stage=next(s for end,s in [(6.7,'APPROACH'),(10.9,'GRASP / LIFT'),(15.1,'TRANSPORT'),(16.7,'LOWER'),(18.7,'SYMMETRIC OPENING'),(19,'PROBE'),(20.9,'FORWARD / DOWNWARD PASS'),(22.6,'RETREAT'),(26,'OBSERVE')] if t<=end)
    label(img,f'{t:6.3f} s  |  {stage}',18,475,.69,(147,220,213))
    g=max(0,row['gap_um'])*1000;orig=row['original_gap_um']
    orig_label='untracked' if orig==-1 else f'{max(orig,0)*1000:.1f} nm'
    label(img,f'Original point gap: {orig_label}    |    Nearest gap: {g:.1f} nm    |    Right attraction: {row["force_nN"]:.2f} nN',18,503,.57)
    label(img,'Rigid-body simulation / schematic geometry / assumed material parameters / prescribed actuator commands',18,534,.50)
    raw=img.tobytes()
    if use_normal:normal.stdin.write(raw);counts[0]+=1
    if use_slow:slow.stdin.write(raw);counts[1]+=1
for w in [normal,slow]:
    w.stdin.close();assert w.wait()==0
for file,n in zip(['full_local_vdw_60fps.mp4','release_local_vdw_4x.mp4'],counts):
    c=cv2.VideoCapture(str(D/file));decoded=0
    while c.grab():decoded+=1
    fps=c.get(cv2.CAP_PROP_FPS);c.release();assert decoded==n and fps==(60 if file.startswith('full') else 30)
print('Verified',counts,'frames; final force below 1 pN at',detach)
