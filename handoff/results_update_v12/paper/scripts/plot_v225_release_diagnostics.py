"""Align v225 encoded wrist RGB with observation, frozen rollout, and QAT records."""
from pathlib import Path
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.patches import Rectangle
import hashlib
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]
V=P/'round11/edge-placement-v225'
times=(8.,14.5,21.,28.,31.5,36.5)
names=('Approach','Grasp','Transport','Opening','Shearing','Withdrawn')
records=[]
def read(name):return json.loads((V/name).read_text())
beliefs={r['t']:r for r in map(json.loads,(V/'belief.jsonl').read_text().splitlines())}
probes={round(r['t'],1):r for r in read('probe.json')}
cap=cv2.VideoCapture(str(V/'native-r1/full_dual_rgb.mp4'))
assert cap.get(cv2.CAP_PROP_FPS)==60
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7,'pdf.fonttype':42})
fig=plt.figure(figsize=(7.1,3.55))
gs=fig.add_gridspec(4,6,height_ratios=(1.05,.65,1,.66),left=.115,right=.995,bottom=.15,top=.87,hspace=.48,wspace=.25)
blue,orange,green='#487BAF','#C67430','#48885B'
cm=LinearSegmentedColormap.from_list('abs_error',['#f5f7fa','#c3deed','#70a8cf','#487baf','#39385e'])
norm=LogNorm(1e-6,.05,clip=True)
row_axes=[]
for j,(t,name) in enumerate(zip(times,names)):
 ax=fig.add_subplot(gs[0,j]);row_axes.append(ax) if j==0 else None
 frame=round((t-1/120)*60);cap.set(cv2.CAP_PROP_POS_FRAMES,frame);ok,im=cap.read();assert ok
 ax.imshow(cv2.cvtColor(im[38:505,535:1002],cv2.COLOR_BGR2RGB));ax.axis('off');ax.set_title(f'{name}\n{t:g} s',fontsize=6.7,weight='bold',pad=4)
 ax=fig.add_subplot(gs[1,j]);row_axes.append(ax) if j==0 else None
 c=beliefs[t]['contact']
 for i,(v,col,edge) in enumerate(zip(c,['#B6D898','#C2A4E0','#E4B746'],['#66894C','#80609F','#967017'])):
    width=.56
    if v>1e-8:
      rgba=np.ones((256,1,4));rgba[:,:,:3]=to_rgb(col);rgba[:,:,3]=np.linspace(.025,.95,256)[:,None]
      ax.imshow(rgba,extent=(i-width/2,i+width/2,0,v),origin='lower',aspect='auto',zorder=2)
      ax.add_patch(Rectangle((i-width/2,0),width,v,fill=False,edgecolor=edge,linewidth=1.05,zorder=3))
    ax.hlines(v,i-.31,i+.31,color='#23252B',lw=1.25,zorder=4)
    ax.text(i,v+.07,f'{v:.2f}',fontsize=5.8,ha='center',weight='bold',color=edge)
 ax.set_ylim(0,1.35);ax.set_xlim(-.7,2.7);ax.set_xticks(range(3),['L','R','P']);ax.set_yticks([]);ax.tick_params(length=0,pad=0);ax.spines[['left','right','top']].set_visible(False)
 ax=fig.add_subplot(gs[2,j]);row_axes.append(ax) if j==0 else None
 m=read(f'm0-{round(t*10)}.json');paths=m['paths'];best=m['best'];flags=np.array(paths['flags'],dtype=bool);assert flags[best].all()
 for n in sorted(range(m['K']),key=lambda n:n==best):
    positions=(np.array(paths['tool'][n])-m['tool'])*1e6
    count=int(np.cumprod(flags[n]).sum())
    pts=np.vstack([[0.,0.,0.],positions[:count]])
    col=orange if n==best else (blue if count==m['H'] else '#acb3b8')
    ax.plot(pts[:,0],pts[:,1],color=col,lw=1.5 if n==best else .65,alpha=1 if n==best else .7)
    if n==best:ax.scatter(*pts[-1,:2],s=11,color=col)
 ax.axhline(0,color='#dce0e3',lw=.4,zorder=0);ax.axvline(0,color='#dce0e3',lw=.4,zorder=0)
 ax.set(xlim=(-80,80),ylim=(-80,80),aspect='equal');ax.set_xticks([-60,0,60]);ax.set_yticks([-60,0,60] if j==0 else []);ax.tick_params(length=1,labelsize=5.7,pad=.6)
 for sp in ax.spines.values():sp.set_color('#c5cbd0')
 ax.text(.99,.97,f"#{best} · {flags.all(1).sum()}/16",va='top',ha='right',transform=ax.transAxes,fontsize=5.5)
 sub=gs[3,j].subgridspec(1,2,wspace=.08)
 for k,profile in enumerate(('FP16','W8A8')):
    e=probes[t][profile];a=np.array(e['map']);assert a.shape==(16,16) and np.isclose(a.mean(),e['h_mae'],rtol=1e-4)
    ax=fig.add_subplot(sub[0,k])
    if j==0 and k==0:row_axes.append(ax)
    mat=ax.imshow(np.maximum(a,1e-6),norm=norm,cmap=cm,interpolation='nearest')
    ax.set_title(profile,fontsize=6.5,pad=1.5);ax.set_xticks([]);ax.set_yticks([])
    ax.set_xlabel(f"{e['h_mae']:.1e}",fontsize=6,labelpad=1.5)
    for sp in ax.spines.values():sp.set_visible(False)
cap.release()
for ax,label in zip(row_axes,['Wrist RGB','Contact\nscore','Tool futures\nΔx, Δy (µm)','GRU error\nvs FP32']):
 b=ax.get_position();fig.text(.012,(b.y0+b.y1)/2,label,va='center',fontsize=6.6,weight='bold')
cb=fig.colorbar(mat,cax=fig.add_axes([.33,.044,.38,.014]),orientation='horizontal',ticks=[1e-6,1e-4,1e-2])
cb.ax.tick_params(labelsize=6,pad=1)
for ext in ('pdf','png','svg'):fig.savefig(P/f'figures/v225_release_diagnostics.{ext}',dpi=400)
source_names=['belief.jsonl','probe.json','native-r1/full_dual_rgb.mp4']+[f'm0-{round(t*10)}.json' for t in times]
metadata=dict(status='PASS',times_s=list(times),stages=list(names),contact_scores=[beliefs[t]['contact'] for t in times],source_hashes={n:hashlib.sha256((V/n).read_bytes()).hexdigest() for n in source_names},origin='Scripted RGB rollout with recorded offline model probes',style='Gradient fill; opaque outline; black bar cap; identical [0,1] score scale',time_alignment='frame=round((t-1/120)*60)')
(P/'data/figure9_timepoint_validation.json').write_text(json.dumps(metadata,indent=2))
print(json.dumps({'status':'PASS','timestamps':list(times),'panels':24}))
