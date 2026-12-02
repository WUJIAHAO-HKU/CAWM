"""Reference-inspired Figure 5; unchanged reconstructed aggregates, no invented distributions."""
from pathlib import Path
import json, hashlib
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]
source=P.parent/'qawm-project-handoff-20261104/reconstructed/RECONSTRUCTED_ONLY_data.json'
s=json.loads(source.read_text());out=P/'figure5-redesign-20261107'
out.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.labelsize':7,'axes.titlesize':8,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6,'xtick.labelsize':6.5,'ytick.labelsize':6.5})
orange,gold,blue,red,ink='#CD863F','#E8C994','#42649A','#BC6669','#303030'
fig=plt.figure(figsize=(7.05,4.65),facecolor='white')
gs=fig.add_gridspec(2,3,left=.075,right=.988,top=.88,bottom=.15,wspace=.43,hspace=.65)
axs=[fig.add_subplot(gs[i,j]) for i in range(2) for j in range(3)]
def style(ax,letter,title):
 ax.spines[['top','right']].set_visible(False)
 ax.spines[['left','bottom']].set_color('#888888')
 ax.tick_params(length=2.5,width=.6,color='#888888')
 ax.set_title(title,pad=9)
 ax.text(-.24,1.11,letter,transform=ax.transAxes,fontsize=12,fontweight='bold')
def bands(ax,n):
 for i in range(n):
  if i%2==0: ax.axvspan(i-.47,i+.47,color='#F1F1F1',lw=0,zorder=0)
 ax.set_xlim(-.6,n-.4)
def paired(ax,values,names):
 bands(ax,len(names))
 for i,(nom,persistent) in enumerate(values):
  ax.plot([i-.14,i+.14],[nom,persistent],color='#A8A8A8',lw=.85,zorder=2)
  for dx,val,col in [(-.14,nom,orange),(.14,persistent,gold)]:
   ax.scatter(i+dx,val,s=39,c=col,edgecolors='#70583B',lw=.5,zorder=3)
   ax.text(i+dx,val+(3.5 if dx<0 else -5),f'{val:g}',ha='center',va='center',fontsize=6.5)
 ax.set_xticks(range(len(names)),names);ax.set_ylim(48,101)
 ax.set_yticks([50,75,100]);ax.set_ylabel('Episode success (%)')
style(axs[0],'a','Policy comparison')
a=np.array(list(s['main']['methods'].values()))[:,1:]
paired(axs[0],a,['RGB\npolicy','Visual\nWM','Adaptive\nQAWM'])
style(axs[1],'b','Fixed-budget ablations');ab=s['ablation']
paired(axs[1],np.c_[ab['nominal_success'],ab['persistent_success']],['Full','No\nhistory','Pooled','No\nresidual'])
style(axs[2],'c','Multi-step prediction');ax=axs[2];bands(ax,4)
err=ab['H10_position_error_um']
ax.bar(range(4),err,width=.46,color=[blue,'#A9BED9','#A9BED9','#A9BED9'],edgecolor='#536B8B',linewidth=.55)
for i,v in enumerate(err): ax.text(i,v+.20,f'{v:.1f}',ha='center')
ax.set_xticks(range(4),['Full','No\nhistory','Pooled','No\nresidual'])
ax.set_ylim(0,8);ax.set_yticks([0,2,4,6,8]);ax.set_ylabel('H10 position error (µm)')
style(axs[3],'d','Precision and ranking');ax=axs[3];q=s['qat']
ax.set_xlim(-.5,4.5);ax.set_ylim(2.5,-.5)
vals=[q['success'],q['ranking_reversals_percent'],q['relative_latency']]
for row,(v,color,maximum) in enumerate(zip(vals,[blue,orange,'#8F8F8F'],[100,20,1])):
 cmap=LinearSegmentedColormap.from_list(str(row),['#FAF9F5',color])
 ax.imshow(np.array(v)[None,:],extent=(-.5,4.5,row+.5,row-.5),vmin=0,vmax=maximum,cmap=cmap,aspect='auto')
 for col,num in enumerate(v): ax.text(col,row,f'{num:g}',ha='center',va='center',fontsize=7,color='white' if num/maximum>.68 else ink)
ax.set_xticks(range(5),['FP32','FP16\nQAT','INT8\nPTQ','INT8\nQAT','Contact\nINT8'])
ax.set_yticks(range(3),['SR (%) ↑','Reversal\n(%) ↓','Time\n(× FP32) ↓']);ax.tick_params(axis='both',length=0)
for x in np.arange(-.5,5): ax.axvline(x,color='white',lw=1)
for y in np.arange(-.5,3): ax.axhline(y,color='white',lw=1)
ax.spines[:].set_visible(False)
ax.text(.5,-.34,'Row scales: 0–100% / 0–20% / 0–1×',transform=ax.transAxes,ha='center',fontsize=5.9,color='#666666')
style(axs[4],'e','Adaptive search budget');b=s['allocation'];ax=axs[4]
ax.plot(b['relative_total_latency'][:3],b['success'][:3],ls='--',color='#AAAAAA',lw=.8)
for i,(x,y,n) in enumerate(zip(b['relative_total_latency'],b['success'],['Low','Medium','High','Rule','Learned'])):
 col,m=(blue,'o') if i<3 else ((gold,'s') if i==3 else (red,'D'))
 ax.scatter(x,y,s=38,c=col,edgecolor=ink,linewidth=.45,marker=m,zorder=3)
 ax.annotate(n,(x,y),xytext=[(4,-10),(3,-10),(-22,5),(-18,-12),(-12,8)][i],textcoords='offset points',fontsize=6.5)
ax.set_xlim(.35,1.07);ax.set_ylim(72,94);ax.set_yticks([75,80,85,90]);ax.set_xticks([.4,.6,.8,1])
ax.set_ylabel('Episode success (%)');ax.set_xlabel('Total time / fixed high')
style(axs[5],'f','Where compute is saved');ax=axs[5];bd=b['breakdown'];bottom=np.zeros(2)
for j,(name,col) in enumerate(zip(bd['components'],['#D7D7D7',blue,'#AFC3DC',red,gold])):
 v=np.array([bd['Fixed high'][j],bd['Learned allocator'][j]])
 ax.bar([0,1],v,bottom=bottom,width=.48,color=col,edgecolor='white',lw=.45,label=name);bottom+=v
assert np.allclose(bottom,[b['relative_total_latency'][2],b['relative_total_latency'][4]])
for i,v in enumerate(bottom): ax.text(i,v+.03,f'{v:g}×',ha='center')
ax.set_xticks([0,1],['Fixed\nhigh','Learned']);ax.set_xlim(-.6,1.6);ax.set_ylim(0,1.15)
ax.set_yticks([0,.5,1]);ax.set_ylabel('Time / fixed high')
ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.32),frameon=False,fontsize=5.7,columnspacing=.65,handlelength=1.1)
fig.legend(handles=[Line2D([],[],marker='o',color='none',markerfacecolor=c,markeredgecolor='#70583B',markersize=5,label=n) for c,n in [(orange,'Nominal adhesion'),(gold,'Persistent adhesion')]],loc='upper center',bbox_to_anchor=(.5,.998),ncol=2,frameon=False,fontsize=7.2)
fig.text(.5,.935,'Contact reasoning  ·  Quantization  ·  Adaptive computation',ha='center',fontsize=8,color='#555555')
for ext in ['pdf','png','svg']: fig.savefig(out/f'Figure5_reference_style.{ext}',dpi=300,facecolor='white',bbox_inches='tight',pad_inches=.04)
fig.savefig(P/'figures/RECONSTRUCTED_ONLY_task2_controls.pdf',bbox_inches='tight',pad_inches=.04)
(out/'DATA_BINDING.json').write_text(json.dumps({'origin':s['status'],'source':str(source.resolve()),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'data_changed':False,'panels':{'a':a.tolist(),'b':ab,'c':err,'d':q,'e':b,'f':bd},'distribution_samples_added':False,'heatmap_ranges':[[0,100],[0,20],[0,1]]},indent=2),encoding='utf-8')
print(out/'Figure5_reference_style.png')
