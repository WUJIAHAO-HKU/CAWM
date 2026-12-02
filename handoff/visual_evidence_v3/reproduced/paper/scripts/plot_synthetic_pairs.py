"""Matched-pair outcome composition for the two distinct held-out splits."""
from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parents[1]
d=json.loads((P/'data/SYNTHETIC_ONLY_release_pairs.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':7,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(3.46,2.05),sharey=True)
labels=['Full model','Single frame','Robot history','History masked','Always withdraw']
for j,ax in enumerate(axs):
 counts=np.array([x[j] for x in d['methods'].values()]);assert np.all(counts.sum(1)==64)
 starts=np.zeros(len(counts))
 for k,(col,name) in enumerate(zip(['#487BAF','#FFBE85','#94CE94','#DFD3E9'],['Both correct','Withdraw only','Shear only','Neither'])):
  ax.barh(range(5),counts[:,k],left=starts,height=.62,color=col,edgecolor='white',lw=.45,label=name);starts+=counts[:,k]
 for i,v in enumerate(counts[:,0]):
  ax.text(v/2 if v else 2,i,str(v),ha='center',va='center',fontsize=6.6,color='white' if v else '#333333')
 ax.set_xlim(0,64);ax.set_xticks([0,32,64]);ax.tick_params(length=0,pad=2)
 ax.set_yticks(range(5),labels);ax.set_ylim(4.5,-.5)
 ax.spines[['top','left','right']].set_visible(False);ax.spines['bottom'].set_color('#aab0b3')
 ax.set_title(['Attraction','Friction'][j],fontsize=8,weight='bold')
fig.subplots_adjust(left=.26,right=.97,bottom=.29,top=.85,wspace=.15)
fig.text(.62,.15,'Matched pairs (64 per condition)',ha='center',fontsize=7)
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,-.01),ncol=4,frameon=False,handlelength=.85,columnspacing=.6,handletextpad=.3,fontsize=6.15)
fig.savefig(P/'figures/SYNTHETIC_ONLY_release_pairs.pdf')
