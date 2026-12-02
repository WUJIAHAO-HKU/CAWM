plt.rcParams.update({'font.family':'DejaVu Sans','font.size':5.5,'pdf.fonttype':42,'svg.fonttype':'none','axes.linewidth':.6})
fig,ax=plt.subplots(figsize=(3.40,3.65));fig.subplots_adjust(left=.12,right=.87,top=.78,bottom=.34)
right=ax.twinx();ax.set_ylim(0,105);right.set_ylim(50,-2.5);ax.set_xlim(-.6,8.6)
ax.set_yticks([0,20,40,60,80,100]);right.set_yticks([0,10,20,30,40,50])
ax.set_ylabel('Complete-task success (%) ↑',labelpad=2);right.set_ylabel('Center error (µm) ↓ · inverted',labelpad=2)
for a in [ax,right]:
 a.spines['top'].set_visible(False);a.tick_params(length=2,pad=2)
 for edge in ['left','right','bottom']:a.spines[edge].set_color('#737373')
shown=[]
for i,(key,col,edge,total) in enumerate(zip(keys,colors,edges,summ)):
 rate=total['success_percent'];width=.57
 rgba=np.ones((256,1,4));rgba[:,:,:3]=to_rgb(col);rgba[:,:,3]=np.linspace(.025,.95,256)[:,None]
 ax.imshow(rgba,extent=(i-width/2,i+width/2,0,rate),origin='lower',aspect='auto',zorder=1)
 ax.add_patch(Rectangle((i-width/2,0),width,rate,fill=False,edgecolor=edge,linewidth=.9,zorder=2))
 ax.hlines(rate,i-.32,i+.32,color='#23252B',lw=1.45,zorder=3)
 rr=[r for r in rows if r['variant']==key];yy=np.array([r['error_um'] for r in rr]);success=np.array([r['success'] for r in rr])
 # Density-dependent horizontal jitter only; never adjust vertical measurements.
 density=np.array([np.sum(abs(yy-y)<1.1) for y in yy]);spread=.22*np.sqrt(density/density.max())
 xx=i+rng.uniform(-1,1,N)*spread
 for passed in [True,False]:
  mask=success==passed
  right.scatter(xx[mask],yy[mask],s=3.0,facecolors=col if passed else 'white',edgecolors=edge,linewidth=.24,zorder=4)
 shown.append(dict(variant=key,success_dots=int(success.sum()),failure_dots=int((~success).sum()),bar_percent=rate))
 right.text(i,rate-5,f'{rate:.2f}',transform=ax.transData,ha='center',va='top',fontsize=4.5,fontweight='bold',zorder=8,bbox=dict(facecolor='white',edgecolor='none',alpha=.93,pad=.35))
for boundary in [.5,1.5,4.5]:ax.axvline(boundary,color='#A4A4A4',ls=(0,(3,3)),lw=.6)
right.axhline(10,color='#AE947C',lw=.55,ls=(0,(3,3)))
labels=['Full QAWM','No history','Pooled relations','No relations','No residual','Fixed H','Fixed K','Fixed FP16','No allocator']
ax.set_xticks(range(9),labels,rotation=55,ha='right',rotation_mode='anchor',fontsize=5.3)
ax.tick_params(axis='x',length=0,pad=4)
for l,r,name,col in [(-.4,.4,'Full',edges[0]),(.65,1.35,'History',edges[1]),(1.65,4.35,'Relations & dynamics',edges[2]),(4.65,8.4,'Budget allocation','#A33849')]:
 ax.plot([l,r],[1.04,1.04],transform=ax.get_xaxis_transform(),color=col,lw=.9,clip_on=False)
 ax.text((l+r)/2,1.07,name,transform=ax.get_xaxis_transform(),fontfamily='Monotype Corsiva',fontsize=6.8,color=col,ha='center',va='bottom')
fig.text(.5,.965,'Task 2 · Persistent-adhesion ablations',ha='center',fontsize=7.4)
fig.text(.5,.92,'EXPERIMENTAL RESULTS · 128 episodes per variant',ha='center',fontsize=5.5,color='#A33849')
handles=[Line2D([],[],color='#23252B',lw=1.5,label='Success rate (left)'),Line2D([],[],marker='o',ls='',mfc='#C2A4E0',mec='#7451AA',ms=3,label='Successful episode'),Line2D([],[],marker='o',ls='',mfc='white',mec='#7451AA',ms=3,label='Failed episode'),Line2D([],[],color='#AE947C',ls='--',lw=.6,label='10 µm position threshold')]
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.11),ncol=2,frameon=False,fontsize=4.8,columnspacing=.8,handlelength=1.3)
fig.text(.5,.077,'Fixed H / K / FP16: other two budget variables remain adaptive.',ha='center',fontsize=4.6)
fig.text(.5,.048,'All 128 endpoints shown. Position alone does not determine task success.',ha='center',fontsize=4.4)
fig.text(.5,.021,'Independent axes: aligned heights do not imply a statistical relationship.',ha='center',fontsize=4.4,color='#666666')
for ext in ['png','pdf','svg']:fig.savefig(O/f'RECONSTRUCTED_ablation_single.{ext}',dpi=500)
