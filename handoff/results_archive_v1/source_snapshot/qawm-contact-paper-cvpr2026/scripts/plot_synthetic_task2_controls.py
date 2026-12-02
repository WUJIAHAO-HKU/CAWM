"""Task 2 overview. All inputs are authored examples, not episode records."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
P=Path(__file__).resolve().parents[1]
s=json.loads((P.parent/'qawm-project-handoff-20261104/synthetic/SYNTHETIC_ONLY_data.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.labelsize':8,'axes.titlesize':9,'pdf.fonttype':42})
blue,orange,green,ink='#487BAF','#C27B3C','#418550','#273643'
fig,axs=plt.subplots(2,2,figsize=(7.05,3.74),layout='constrained')
for ax in axs.flat:
 ax.spines[['right','top']].set_visible(False);ax.spines[['left','bottom']].set_color('#9ba1a5')
 ax.tick_params(length=2,width=.6);ax.set_axisbelow(True);ax.grid(axis='y',color='#e2e5e7',lw=.55)
def title(ax,label): ax.set_title(label,loc='left',weight='bold',pad=5)
ax=axs[0,0];title(ax,'(a) Full-episode success')
a=np.array(list(s['main']['methods'].values()))[:,1:]
for j,(color,edge,pat,name) in enumerate([('#A4C7E0',blue,'','Nominal'),('#FFBE85',orange,'//','Persistent')]):
 bars=ax.bar(np.arange(3)+(j-.5)*.34,a[:,j],.33,color=color,edgecolor=edge,hatch=pat,label=name,lw=.75)
 ax.bar_label(bars,fontsize=7,padding=1)
ax.set_xticks(range(3),['RGB policy','Visual WM','Adaptive QAWM']);ax.set_ylim(0,116);ax.set_ylabel('Episode SR (%)');ax.legend(ncol=2,loc='upper center',fontsize=6.8,frameon=False,handlelength=1)
ax=axs[0,1];title(ax,'(b) Fixed-budget ablations')
for key,col,m,name in [('nominal_success',blue,'o','Nominal'),('persistent_success',orange,'s','Persistent')]:
 ax.plot(range(4),s['ablation'][key],color=col,marker=m,mfc='white',lw=1.1,ms=4,label=name)
ax.set_xticks(range(4),['Full','No history','Pooled','No residual']);ax.set_ylim(54,101);ax.set_ylabel('Episode SR (%)');ax.legend(ncol=2,fontsize=6.8,frameon=False,loc='upper right')
ax=axs[1,0];title(ax,'(c) Precision and ranking');q=s['qat']
bars=ax.bar(range(5),q['ranking_reversals_percent'],color=['#D6D6D6','#C3DEED','#FFBE85','#DFD3E9','#94CE94'],edgecolor=ink,lw=.65)
ax.bar_label(bars,fontsize=7,padding=2);ax.set_ylim(0,24)
ax.set_xticks(range(5),['FP32','FP16\nQAT','INT8\nPTQ','INT8\nQAT','Contact\nINT8 QAT']);ax.set_ylabel('Order reversals (%)')
ax=axs[1,1];title(ax,'(d) Search budgets');b=s['allocation']
for i,(x,y,n) in enumerate(zip(b['relative_total_latency'],b['success'],['Low','Medium','High','Rule','Learned'])):
 col,m=(blue,'o') if i<3 else ((orange,'s') if i==3 else (green,'D'))
 ax.scatter(x,y,s=30,facecolor='white',edgecolor=col,marker=m,lw=1.4,zorder=3);ax.annotate(n,(x,y),xytext=[(4,0),(5,-1),(-22,-9),(-22,-4),(3,4)][i],textcoords='offset points',fontsize=7)
ax.set_xlim(.34,1.06);ax.set_ylim(73,92);ax.set_ylabel('Episode SR (%)');ax.set_xlabel('Total latency relative to fixed high')
fig.savefig(P/'figures/SYNTHETIC_ONLY_task2_controls.pdf')
