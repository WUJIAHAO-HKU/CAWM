"""Hypothetical figure design only. NEVER ingest into empirical paper results.

All inputs are authored scenario assumptions, not measurements, forecasts,
statistical samples, published baseline scores, or acceptance thresholds.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

D=Path(__file__).resolve().parent
COLORS=dict(ours='#F4C742',rgb='#5B7FA7',wm='#9CBF84',teal='#75A5A8',purple='#8C7BAE',
            ink='#25364A',grid='#E6E9ED',red='#B53C3C',gray='#C3C9D2')
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
    'font.size':11,'axes.labelsize':12,'axes.titlesize':13,'axes.titleweight':'bold',
    'axes.edgecolor':'#80909C','axes.linewidth':.8,'xtick.color':COLORS['ink'],
    'ytick.color':COLORS['ink'],'text.color':COLORS['ink'],'axes.labelcolor':COLORS['ink'],
    'legend.frameon':False,'svg.fonttype':'path','savefig.facecolor':'white'})

data={
 'status':'SYNTHETIC_ONLY_NOT_EXPERIMENTAL_RESULTS',
 'purpose':'Hypothetical evidence patterns and figure design; not a forecast or CVPR acceptance threshold',
 'source':'Manually authored illustrative assumptions; no empirical result files read',
 'uncertainty':'No samples, seeds, confidence intervals or significance tests are fabricated',
 'fairness_assumptions':'Within each task/condition all methods share observations, training/adaptation access, reset distribution, endpoint and hardware',
 'main':{'conditions':['Task 1\nInsertion','Task 2\nNominal adhesion','Task 2\nPersistent adhesion'],
   'methods':{'Strong RGB policy (hyp.)':[90,88,60],'Visual world model (hyp.)':[86,83,68],
              'QAWM adaptive (hyp.)':[90,87,81]},'unit':'percent'},
 'ablation':{'methods':['M0 full\nFP32 fixed','A1\nNo history','A2\nPooled relations','A3\nResidual off'],
   'nominal_success':[88,79,80,76],'persistent_success':[82,65,67,60],
   'H10_position_error_um':[3.1,5.9,5.4,6.8],
   'protocol':'Same training recipe and fixed planning budget; all values hypothetical'},
 'qat':{'methods':['FP32\nReference','FP16\nShared\nQAT','INT8\nPTQ','INT8\nOrdinary\nQAT','INT8\nContact\nQAT'],
   'success':[88,87,73,83,87],'ranking_reversals_percent':[0,1.6,20,9,3],
   'relative_latency':[1,.91,.87,.87,.87],
   'protocol':'Task2 nominal; same teacher, data, H=5, K=16, I=1; imagined ranking comparison masks near ties; timings assumed'},
 'allocation':{'methods':['Fixed low','Fixed medium','Fixed high','Rule allocator','Learned allocator'],
   'relative_total_latency':[.42,.68,1.,.56,.54],'success':[76,84,88,83,87],
   'protocol':'Task2 nominal; same QAT export and measured-in-practice configuration catalogue would be required; all costs here assumed',
   'breakdown':{'components':['Observation','Physics','Neural rollout','Allocator','Other'],
                'Fixed high':[.07,.70,.18,0.,.05], 'Learned allocator':[.07,.35,.075,.005,.04]}},
 'caveat':'Current real deployment remains far slower; relative timing assumptions do not imply real-time control.'
}
(D/'SYNTHETIC_ONLY_data.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

def setup(ax,title,ylabel,ylim=None):
    ax.set_title(title,loc='left',pad=13)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(axis='y',color=COLORS['grid'],lw=.7)
    ax.spines[['top','right']].set_visible(False)
    ax.tick_params(length=3)
    if ylim:ax.set_ylim(*ylim)

def frame(fig,title,footer):
    fig.text(.5,.973,'SYNTHETIC ONLY  |  NOT EXPERIMENTAL RESULTS',ha='center',va='top',
             fontsize=13,fontweight='bold',color=COLORS['red'])
    fig.text(.5,.925,title,ha='center',va='top',fontsize=17,fontweight='bold')
    fig.text(.025,.035,footer,va='bottom',fontsize=9,color='#5A6572')
    for ax in fig.axes:
        ax.text(.5,.48,'HYPOTHETICAL',transform=ax.transAxes,ha='center',va='center',
                fontsize=22,color=COLORS['red'],alpha=.075,rotation=16,zorder=0)

def labels(ax,bars,fmt='{:.0f}',offset=1.5):
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+offset,fmt.format(b.get_height()),
                ha='center',va='bottom',fontsize=10)

def save(fig,name):
    fig.savefig(D/(name+'.png'),dpi=220)
    fig.savefig(D/(name+'.svg'),metadata={'Title':'SYNTHETIC ONLY — '+name,
        'Description':'All numerical values are hypothetical assumptions. Not measured experiment results.'})
    plt.close(fig)

# 1. Comparable nominal performance, and a hypothetical stress-test advantage.
fig,ax=plt.subplots(figsize=(10.5,5.8))
fig.subplots_adjust(left=.085,right=.97,bottom=.22,top=.74)
x=np.arange(3);w=.23
for i,(name,values) in enumerate(data['main']['methods'].items()):
    bars=ax.bar(x+(i-1)*w,values,w,label=name,color=[COLORS['rgb'],COLORS['wm'],COLORS['ours']][i],
                edgecolor=COLORS['ink'],linewidth=.7)
    labels(ax,bars,offset=1.3)
setup(ax,'(a) Task completion under matched conditions','Assumed success rate (%)',(0,105))
ax.set_xticks(x,data['main']['conditions']);ax.set_xlabel('Hypothetical task / evaluation condition',labelpad=10)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1.12),ncol=3,fontsize=10)
frame(fig,'01  |  Stronger evidence need not mean winning every task',
      'All methods and values are hypothetical; baseline labels do not refer to measured published models.\n'
      'Each group assumes identical evaluation conditions and data access. No statistical significance is implied.')
save(fig,'SYNTHETIC_ONLY_01_task_results')

# 2. Component attribution: common fixed-budget M0, not adaptive M0.
fig,axs=plt.subplots(1,2,figsize=(11.7,5.8),gridspec_kw={'width_ratios':[1.3,1]})
fig.subplots_adjust(left=.065,right=.975,bottom=.24,top=.76,wspace=.27)
v=data['ablation'];x=np.arange(4);w=.34
for offset,key,color,label in [(-w/2,'nominal_success',COLORS['wm'],'Nominal adhesion'),
                               (w/2,'persistent_success',COLORS['teal'],'Persistent adhesion')]:
    bars=axs[0].bar(x+offset,v[key],w,color=color,edgecolor=COLORS['ink'],linewidth=.65,label=label)
    labels(axs[0],bars,offset=1.3)
setup(axs[0],'(a) Closed-loop component ablation','Assumed success rate (%)',(0,105))
axs[0].set_xticks(x,v['methods'],fontsize=10)
axs[0].legend(loc='lower center',fontsize=10,ncol=2,bbox_to_anchor=(.5,1.14))
bars=axs[1].bar(x,v['H10_position_error_um'],.62,color=[COLORS['ours'],COLORS['rgb'],COLORS['wm'],COLORS['teal']],
               edgecolor=COLORS['ink'],linewidth=.65)
labels(axs[1],bars,'{:.1f}',.15)
setup(axs[1],'(b) Multi-step prediction quality','Assumed H10 position error (µm)',(0,8.2))
axs[1].set_xticks(x,['M0','A1','A2','A3'])
axs[1].set_xlabel('Hypothetical ablation variant')
frame(fig,'02  |  Prediction quality should explain the control gain',
      'Synthetic ablation assumptions: same training recipe, data and fixed search budget.\n'
      'M0 here is the fixed-budget FP32 reference (88% nominal), not the adaptive version (87%).')
save(fig,'SYNTHETIC_ONLY_02_ablation')

# 3. Quantization claims isolated from changing H or K.
fig,axs=plt.subplots(1,3,figsize=(13,5.7))
fig.subplots_adjust(left=.055,right=.98,bottom=.25,top=.76,wspace=.32)
v=data['qat'];x=np.arange(5)
pal=[COLORS['gray'],COLORS['wm'],COLORS['rgb'],COLORS['teal'],COLORS['ours']]
for ax,title,key,ylabel,ylim,fmt in [
    (axs[0],'(a) Task success','success','Assumed success rate (%)',(0,105),'{:.0f}'),
    (axs[1],'(b) Candidate ranking','ranking_reversals_percent','Assumed pairwise reversals (%)',(0,25),'{:g}'),
    (axs[2],'(c) Total planning latency','relative_latency','Assumed latency / FP32 latency',(0,1.2),'{:.2f}')]:
    bars=ax.bar(x,v[key],.67,color=pal,edgecolor=COLORS['ink'],linewidth=.65)
    labels(ax,bars,fmt,.02*(ylim[1]-ylim[0]))
    setup(ax,title,ylabel,ylim)
    ax.set_xticks(x,v['methods'],fontsize=8.8)
frame(fig,'03  |  Contact-aware QAT protects decisions, not just activations',
      'Synthetic assumptions only. Fixed H=5, K=16, I=1; identical teacher and data assumed.\n'
      'Latency is normalized, not milliseconds. Integer speedup is limited by unchanged physical computation.')
save(fig,'SYNTHETIC_ONLY_03_QAT')

# 4. Distinguish smaller neural cost from smaller total planning work.
fig,axs=plt.subplots(1,2,figsize=(11.7,5.9),gridspec_kw={'width_ratios':[1.2,1]})
fig.subplots_adjust(left=.065,right=.975,bottom=.22,top=.76,wspace=.25)
v=data['allocation'];ax=axs[0]
ax.plot(v['relative_total_latency'][:3],v['success'][:3],color=COLORS['rgb'],lw=1.4,
        marker='o',ms=7,label='Fixed configurations (hyp.)')
ax.scatter([.56],[83],marker='s',s=90,color=COLORS['wm'],edgecolor=COLORS['ink'],label='Rule allocator (hyp.)',zorder=3)
ax.scatter([.54],[87],marker='*',s=240,color=COLORS['ours'],edgecolor=COLORS['ink'],linewidth=.8,label='Learned allocator (hyp.)',zorder=4)
for xp,yp,lab,off in [(.42,76,'Low: 76%',(-35,-22)),(.68,84,'Medium: 84%',(7,-25)),
                      (1.,88,'High: 88%',(-53,13)),(.56,83,'Rule: 83%',(10,-12)),
                      (.54,87,'Learned: 87%',(-75,26))]:
    ax.annotate(lab,(xp,yp),xytext=off,textcoords='offset points',fontsize=10)
setup(ax,'(a) Quality–cost trade-off','Assumed Task 2 success rate (%)',(0,105))
ax.set_xlim(0,1.13);ax.set_xlabel('Assumed total latency / fixed-high latency')
ax.legend(loc='lower right',fontsize=9)
ax=axs[1];breakdown=v['breakdown'];bottom=np.zeros(2)
for key,color in zip(breakdown['components'],[COLORS['gray'],COLORS['rgb'],COLORS['teal'],COLORS['purple'],COLORS['wm']]):
    j=breakdown['components'].index(key)
    values=[breakdown['Fixed high'][j],breakdown['Learned allocator'][j]]
    ax.bar([0,1],values,.54,bottom=bottom,color=color,edgecolor='white',linewidth=.7,label=key)
    bottom+=values
for i,value in enumerate(bottom):ax.text(i,value+.035,f'{value:.2f}×',ha='center',fontweight='bold')
setup(ax,'(b) Where time could be saved','Assumed normalized latency',(0,1.28))
ax.set_xticks([0,1],['Fixed high','Learned allocator'])
ax.legend(loc='upper right',fontsize=8.7,ncol=2)
frame(fig,'04  |  Joint allocation must reduce work in the full loop',
      'Illustrative values, not measured allocator outputs. Fixed high: 88% at 1.00×; learned: 87% at 0.54×.\n'
      'The 46% hypothetical time reduction comes mainly from fewer physical rollout evaluations, not INT8 alone.')
save(fig,'SYNTHETIC_ONLY_04_budget')

assert np.allclose(np.sum(data['allocation']['breakdown']['Fixed high']),1.)
assert np.allclose(np.sum(data['allocation']['breakdown']['Learned allocator']),.54)
assert data['main']['methods']['QAWM adaptive (hyp.)'][1]==data['allocation']['success'][-1]
assert data['ablation']['nominal_success'][0]==data['qat']['success'][0]==data['allocation']['success'][2]
(D/'SYNTHETIC_ONLY_manifest.json').write_text(json.dumps({
    'status':data['status'],'contains_empirical_data':False,'generated_images':4,
    'writes_to_paper_or_experiment_ledger':False,
    'source_reference':'https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines',
    'reference_use':'Review principles only; none of the numerical assumptions come from CVPR guidance.'},indent=2),encoding='utf-8')
print('Created four watermarked hypothetical figures, SVGs and explicitly synthetic JSON inputs.')
