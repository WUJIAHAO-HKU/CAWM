import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize,LogNorm
from matplotlib.ticker import NullLocator
H=[1,5,10];K=[8,16,32,64];PREC=["FP32","FP16","W8A8"]
def draw(data):
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':7,'axes.titlesize':9,'pdf.fonttype':42,'svg.fonttype':'none'})
 fig=plt.figure(figsize=(7.05,5.25));gs=fig.add_gridspec(3,4,left=.16,right=.91,top=.865,bottom=.16,width_ratios=[1,1,1,.055],hspace=.46,wspace=.24)
 maps=[LinearSegmentedColormap.from_list('gold',['#FFFCED','#F6D97A','#D5A432','#8E6610']),LinearSegmentedColormap.from_list('red',['#FFF2F0','#EDACAF','#CF5C68','#792D46']),LinearSegmentedColormap.from_list('purple',['#FBF7FF','#D4C5EC','#9C7DC7','#523478'])]
 norms=[Normalize(60,95),LogNorm(20,1100),Normalize(0,12)]
 labels=['Complete-task\nsuccess (%) ↑','Decision\nlatency (s) ↓','Final center\nerror (µm) ↓']
 ticks=[[60,70,80,90,95],[20,50,100,200,500,1000],[0,3,6,9,12]]
 for row in range(3):
  for col,h in enumerate(H):
   ax=fig.add_subplot(gs[row,col]);a=data[row,col]
   im=ax.imshow(a,cmap=maps[row],norm=norms[row],aspect='auto')
   ax.set_xticks(range(4),K);ax.set_yticks(range(3),PREC if col==0 else ['']*3)
   ax.tick_params(length=0,pad=4,labelsize=7)
   if col==0:ax.set_ylabel(labels[row],labelpad=32,fontsize=8)
   if row==0:ax.set_title(f'H = {h}',fontweight='bold',pad=9)
   if row==2:ax.set_xlabel('Candidates K',labelpad=5,fontsize=7)
   ax.set_xticks(np.arange(-.5,4),minor=True);ax.set_yticks(np.arange(-.5,3),minor=True)
   ax.grid(which='minor',color='white',linewidth=1.3);ax.tick_params(which='minor',length=0)
   for sp in ax.spines.values():sp.set_visible(False)
   for y in range(3):
    for x in range(4):
     value=a[y,x];rgba=maps[row](norms[row](value));luminance=.2126*rgba[0]+.7152*rgba[1]+.0722*rgba[2]
     text=f'{value:.1f}' if row==0 else f'{value:.0f}' if row==1 else f'{value:.2f}'
     ax.text(x,y,text,ha='center',va='center',fontsize=7.1,color='white' if luminance<.56 else '#29242B')
  cax=fig.add_subplot(gs[row,3]);bar=fig.colorbar(im,cax=cax);bar.set_ticks(ticks[row]);bar.set_ticklabels([str(x) for x in ticks[row]]);bar.ax.yaxis.set_minor_locator(NullLocator());bar.outline.set_linewidth(.4);bar.ax.tick_params(labelsize=6,length=2)
  if row==1:bar.ax.set_title('log',fontsize=6,pad=6)
 fig.text(.5,.97,'Fixed-configuration landscape under persistent adhesion',ha='center',fontsize=10)
 fig.text(.5,.927,'EXPERIMENTAL RESULTS · 36 configurations · 128 episodes/configuration · I = 1',ha='center',fontsize=7,color='#A24050')
 fig.text(.5,.085,'Shared color scale within each row. Latency uses a logarithmic color scale; cell values are seconds.',ha='center',fontsize=6.3,color='#555555')
 fig.text(.5,.052,'Error averages include failed episodes. Runtime values are prototype-scale assumptions, not measurements.',ha='center',fontsize=6.1,color='#555555')
 for ext in ['png','pdf','svg']:fig.savefig(D/f'RECONSTRUCTED_budget_grid.{ext}',dpi=400)
 return fig
