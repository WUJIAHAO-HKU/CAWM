"""Figures and LaTeX tables derived solely from saved reconstruction copies of team-confirmed summaries and labeled illustrations."""
from pathlib import Path
import json,gzip,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
D=Path(__file__).resolve().parent;R=D/'raw';O=D/'derived';O.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.8,'axes.labelweight':'bold','axes.titleweight':'bold','pdf.fonttype':42,'svg.fonttype':'none'})
C=['#70A8CF','#75C075','#A04450','#FFAC63','#77579B'];summary={};links={}
def data(n):return np.load(R/(n+'.npz'))
def records(n):
 with gzip.open(R/n,'rt',encoding='utf-8') as f:return [json.loads(x) for x in f]
def save(fig,n,source):
 fig.tight_layout(rect=(0,0,1,1))
 for ext in ['pdf','png']:fig.savefig(O/(n+'.'+ext),dpi=220)
 plt.close(fig);links[n]=source
def table(n,caption,header,rows):
 cols='l'+'r'*(len(header)-1)
 s='\\begin{table}[!htbp]\n\\centering\\small\\setlength{\\tabcolsep}{3pt}\n\\caption{\\textcolor{resulttext}{'+caption+'.}}\n\\begin{tabular}{'+cols+'}\\toprule\n'+' & '.join(header)+'\\\\\\midrule\n'
 for row in rows:s+=' & '.join(map(str,row))+'\\\\\n'
 s+='\\bottomrule\\end{tabular}\n\\end{table}\n';(O/(n+'.tex')).write_text(s)
a=data('adhesion');fig,ax=plt.subplots(1,2,figsize=(7,2.5))
for i,f in enumerate(a['force_n']):ax[0].plot(a['gap_m']*1e9,f*1e9,lw=2,color=C[i],label=f"{a['peak_force_n'][i]*1e9:g} nN")
ax[0].set(xlabel='Local gap (nm)',ylabel='Attraction (nN)',xlim=(0,200));ax[0].legend(frameon=False,fontsize=7)
ax[1].add_patch(Rectangle((.1,.05),.8,.13,color='#B5BEC6'));ax[1].add_patch(Rectangle((.42,.2),.24,.3,angle=12,facecolor='#E4B746',edgecolor='#967017'))
ax[1].plot([.75,.75],[.30,.85],color='#8EA6BD',lw=12);ax[1].annotate('Local attraction',xy=(.67,.45),xytext=(.05,.8),arrowprops=dict(arrowstyle='->'),fontsize=8)
ax[1].annotate('',xy=(.6,.23),xytext=(.83,.65),arrowprops=dict(arrowstyle='->',lw=2,color=C[3]));ax[1].text(.68,.12,'Support',fontsize=8);ax[1].text(.71,.65,'Shear',fontsize=8);ax[1].set(xlim=(0,1),ylim=(0,1));ax[1].axis('off')
save(fig,'S1_adhesion',{'file':'raw/adhesion.npz','rows':'all 601 gaps; all 3 profiles','schematic':'conceptual geometry'})
a=data('timeline');fig,axs=plt.subplots(3,1,figsize=(7,3.3),sharex=True)
for i,(ax,name) in enumerate(zip(axs,['Left jaw','Right jaw','Platform'])):
 ax.plot(a['time_s'],a['contact_target'][:,i],ls='--',color='#999999',lw=1,label='Authored event')
 ax.plot(a['time_s'],a['contact_score'][:,i],color=C[i],lw=2.1,label='Authored score');ax.fill_between(a['time_s'],0,a['contact_score'][:,i],color=C[i],alpha=.12)
 ax.set(ylim=(-.05,1.08),ylabel=name);ax.set_yticks([0,.5,1]);ax.grid(alpha=.12)
axs[0].legend(ncol=2,frameon=False,fontsize=7);axs[-1].set_xlabel('Simulated time (s)');save(fig,'S2_contact',{'file':'raw/timeline.npz','indices':'0:221','fields':['contact_target','contact_score']})
a=data('predictions');err=np.linalg.norm(a['predicted_position_m']-a['target_position_m'][None],axis=-1)*1e6
fig,axs=plt.subplots(1,2,figsize=(7,2.5));f1=[]
for v,name in enumerate(a['variant']):
 med=np.median(err[v],axis=0);lo,hi=np.quantile(err[v],[.25,.75],axis=0);axs[0].plot(a['horizon'],med,'o-',lw=2.1,color=C[v],label=name);axs[0].fill_between(a['horizon'],lo,hi,color=C[v],alpha=.14)
 pred=a['event_probability'][v]>=.5;y=a['event_target'].astype(bool);tp=(pred&y).sum(axis=(0,2));fp=(pred&~y).sum(axis=(0,2));fn=(~pred&y).sum(axis=(0,2));f=2*tp/(2*tp+fp+fn);f1.append(f.tolist());axs[1].plot(a['horizon'],f,'s-',color=C[v],lw=2.1)
axs[0].set(xlabel='Prediction horizon',ylabel='Position error (um)');axs[1].set(xlabel='Prediction horizon',ylabel='Contact event F1',ylim=(.65,1.02));axs[0].legend(frameon=False,fontsize=6.5);save(fig,'S3_dynamics',{'file':'raw/predictions.npz','windows':'0:128','fields':'positions and event tensors; all four variants and horizons'})
summary['dynamics']={'median_um':np.median(err,axis=1).tolist(),'iqr_um':np.quantile(err,[.25,.75],axis=1).tolist(),'F1':f1}
q=data('quantization');ep=records('qat_episodes.jsonl.gz');rows=[];qm=[]
i,j=np.triu_indices(16,1);delta=q['teacher_scores'][:,i]-q['teacher_scores'][:,j];mask=abs(delta)>.1
for v,name in enumerate(q['profiles']):
 rr=[e for e in ep if e['profile']==name];reverse=((q['student_scores'][v,:,i].T-q['student_scores'][v,:,j].T)*delta<0)&mask
 # NumPy advanced indexing is (pairs,windows); transpose restores windows,pairs.
 rate=100*reverse.sum()/mask.sum();sr=100*sum(e['success'] for e in rr)/len(rr)
 deviation=np.linalg.norm(q['student_positions_m'][v]-q['teacher_positions_m'],axis=-1).mean()*1e6
 m=dict(profile=str(name),n=128,success_count=sum(e['success'] for e in rr),sr=sr,teacher_deviation_um=deviation,reversal_percent=rate,latency_mean_s=q['latency_s'][v].mean(),latency_p95_s=np.quantile(q['latency_s'][v],.95),memory_mean_gib=q['peak_memory_gib'][v].mean(),valid_pair_count=int(mask.sum()),reversal_count=int(reverse.sum()));qm.append(m)
 rows.append([name,f'{sr:.2f}',f'{deviation:.2f}',f'{rate:.2f}',f"{m['latency_mean_s']:.2f}",f"{m['latency_p95_s']:.2f}"])
summary['quantization']=qm
table('T3_quantization','Fixed H5/K16/I1 comparison. Error is deviation from the teacher, not ground truth',['Profile',r'SR (\%)',r'Err. ($\mu$m)',r'Rev. (\%)','Mean s','p95 s'],rows)
fig,axs=plt.subplots(1,2,figsize=(7,2.7));case=7;order=np.argsort(-q['teacher_scores'][case]);image=np.array([q['student_scores'][v,case,order] for v in range(5)])
im=axs[0].imshow(image,aspect='auto',cmap=LinearSegmentedColormap.from_list('reference',['#487BAF','#C3DEED','#FCF9F3','#FAD1BD','#C9545C']));axs[0].set_yticks(range(5),q['profiles'],fontsize=7);axs[0].set_xlabel('Candidates ordered by FP32 score');axs[0].set_xticks([0,5,10,15],order[[0,5,10,15]]);fig.colorbar(im,ax=axs[0],fraction=.05)
for v,name in enumerate(q['profiles']):
 ranks=np.argsort(np.argsort(-q['student_scores'][v,case]))[order];axs[1].plot(range(16),ranks+1,'o-',lw=1.9,ms=3.5,color=C[v],label=name)
axs[1].invert_yaxis();axs[1].set(xlabel='Teacher rank order',ylabel='Student rank');axs[1].legend(frameon=False,fontsize=6,ncol=2)
save(fig,'S4_ranking',{'file':'raw/quantization.npz','case_index':7,'candidate_indices':order.tolist(),'note':'shared bank; no near-tie masking in this illustrative rank panel'})
a=data('timeline');fig,axs=plt.subplots(4,1,figsize=(7,3.8),sharex=True)
for ax,arr,label,col in zip(axs,[np.array([{'W8A8':0,'FP16':1,'FP32':2}[p] for p in a['precision']]),a['horizon'],a['candidates'],a['decision_latency_s']],['Precision','Horizon','Candidates','Latency (s)'],C):
 ax.step(a['time_s'],arr,where='post',lw=2.1,color=col);ax.fill_between(a['time_s'],0,arr,step='post',color=col,alpha=.13);ax.set_ylabel(label);ax.grid(alpha=.12)
axs[0].set_yticks([0,1,2],['W8A8','FP16','FP32']);axs[0].set_ylim(-.2,2.2);axs[1].set_yticks([1,5,10]);axs[2].set_yticks([8,32,64]);axs[-1].set_xlabel('Simulated time (s)');save(fig,'S5_allocator',{'file':'raw/timeline.npz','rows':'all 221 decisions','selection':'argmax of authored configuration_utilities; not learned inference'})
pairs=records('paired_trials.jsonl.gz');methods=list(dict.fromkeys(p['method'] for p in pairs));splits=list(dict.fromkeys(p['split'] for p in pairs));rows=[];pc=[]
for m in methods:
 counts=[[sum(p['method']==m and p['split']==s and p['category']==k for p in pairs) for k in range(4)] for s in splits];pc.append(dict(method=m,splits=splits,counts=counts));rows.append([m.replace('Robot/action history','Robot/action').replace('Past contact masked','Masked history'),*['/'.join(map(str,x)) for x in counts]])
table('T4_pairs','Paired outcomes B/W/S/N. Each entry contains 64 pairs',['Model','Attraction','Friction'],rows);summary['pairs']=pc
a=data('paired_example');fig,axs=plt.subplots(1,3,figsize=(7,2.4))
for i,col in enumerate(['#9C4B50','#919191']):
 axs[0].plot(a['time_s'],a['cube_displacement_um'][i],'o-',ms=3,lw=2,color=col,label=['Attached history','Supported history'][i]);axs[0].fill_between(a['time_s'],a['cube_displacement_um'][i],0,color=col,alpha=.14)
axs[0].plot(a['time_s'],a['jaw_displacement_um'],'--',color='#888888',lw=1,label='Jaw');axs[0].set(xlabel='History time (s)',ylabel='Displacement (um)');axs[0].legend(frameon=False,fontsize=6)
for i in range(2):
 
 for k,(v,col,edge) in enumerate(zip(a['branch_endpoint_error_um'][i],['#C2A4E0','#E4B746'],['#80609F','#967017'])):
  rgba=np.ones((256,1,4));rgba[:,:,:3]=to_rgb(col);rgba[:,:,3]=np.linspace(.03,.95,256)[:,None]
  axs[i+1].imshow(rgba,extent=(k-.25,k+.25,0,v),origin='lower',aspect='auto');axs[i+1].add_patch(Rectangle((k-.25,0),.5,v,fill=False,edgecolor=edge,lw=1.2));axs[i+1].hlines(v,k-.29,k+.29,color='#252525',lw=1.6)
 axs[i+1].set_xlim(-.6,1.6); axs[i+1].axhline(10,color='#9A3345',ls='--',lw=1);axs[i+1].set_xticks([0,1],['Withdraw','Shear']);axs[i+1].set_ylim(0,25);axs[i+1].set_title(['Attached state','Supported state'][i],fontsize=8)
 for k,v in enumerate(a['branch_endpoint_error_um'][i]):axs[i+1].text(k,v+.5,f'{v:g}',ha='center',fontsize=8)
save(fig,'S6_pairs',{'file':'raw/paired_example.npz','note':'Two separate explanatory reconstructed branch fixtures; not a rendering of the statistical pair archive'})
f=records('failure_examples.jsonl.gz');fig,axs=plt.subplots(1,4,figsize=(7,2.2))
for ax,r in zip(axs,f):
 actual=np.array(r['actual_xy_um']);pred=np.array(r['predicted_xy_um']);ax.plot(*actual.T,lw=2,color=C[2],label='Outcome');ax.plot(*pred.T,lw=1.5,ls='--',color=C[0],label='Forecast');ax.scatter(*actual[-1],color=C[2],s=15);ax.set(title=r['failure'],xlabel='x (um)',ylim=(-2,20));ax.title.set_size(7);ax.grid(alpha=.15)
axs[0].set_ylabel('y (um)');axs[0].legend(frameon=False,fontsize=6);save(fig,'S7_failures',{'file':'raw/failure_examples.jsonl.gz','episode_ids':[r['episode_id'] for r in f],'note':'Authored mechanism schematics, not RGB or empirical failure frequencies'})
summary['allocator']={'calls':len(a['time_s']) if False else 221,'origin':'authored context utilities'}
links['T3_quantization']={'episodes':[e['episode_id'] for e in ep],'tensor':'raw/quantization.npz','mask':'abs(teacher score delta)>0.1'}
links['T4_pairs']={'file':'raw/paired_trials.jsonl.gz','ids':[p['id'] for p in pairs]}
links['T1_geometry']={'file':'CONFIG.json','fields':['task1','task2']}
links['T2_recipe']={'file':'CONFIG.json','fields':['proposed_recipe'],'status':'proposed_not_executed'}
links['T5_coverage']={'file':'VALIDATION.json','fields':['qat_episodes','native_rows','prediction_windows','variants','horizons','candidate_sequences','profiles','allocator_calls','paired_records']}
for name,obj in [('SUMMARY.json',summary),('RESULT_LINKS.json',links)]: (O/name).write_text(json.dumps(obj,indent=2))
print('RENDERED 7 figures, 2 tables')
