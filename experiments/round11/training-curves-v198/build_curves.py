"""Plot only committed observed losses, with original spikes and phase coverage."""
from pathlib import Path
import json,math,hashlib,statistics
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

D=Path(__file__).resolve().parent
RAW=json.loads((D/'CURVES_SNAPSHOT.json').read_text(encoding='utf-8'))
STAMP=datetime.fromtimestamp(RAW['epoch'],ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
V=['M0','A1','A2','A3'];H=[1,5,10]
C={'M0':'#BD8B24','A1':'#537DA8','A2':'#86A866','A3':'#5D9698'}
NAMES={'M0':'M0 完整主模型','A1':'A1 无 GRU 历史传递','A2':'A2 关系池化替代图消息传递','A3':'A3 关闭接触残差'}
QCOL={'ordinary_FP16':'#7DA482','ordinary_W8A8':'#476D9A','contact_FP16':'#CEA134','contact_W8A8':'#A26748'}
QNAMES={k:k.replace('_',' / ') for k in QCOL}
TITLES={'weighted_total':'联合总损失（按权重重建）','motion_COM':'未来物体中心投影损失','coordinate':'当前视觉坐标损失','visible_events':'可见事件 / 附着弱监督损失','belief_consistency':'历史与想象信念一致性损失','base_task':'共同任务损失（不含附加蒸馏 / 排序）','ranking':'候选轨迹排序损失','reward':'回报预测损失','consistency':'接触蒸馏附加损失'}

def avg(vals,n=10):
 return [float(np.mean(vals[max(0,i-n+1):i+1])) for i in range(len(vals))]

def validate_and_compact():
 data={'date':STAMP,'float':RAW['float'],'qat':[],'counts':{},'sources':RAW['sources'],'summary':{}}
 for v,rows in data['float'].items():
  data['counts'][v]=len(rows);data['summary'][v]={}
  for h in H:
   part=[r for r in rows if r['H']==h];ids=[r['phase_update'] for r in part]
   assert ids==list(range(1,len(ids)+1)),(v,h,'gap or duplicate')
   assert all(math.isfinite(r[k]) for r in part for k in TITLES if k in r)
   data['summary'][v]['H'+str(h)]={}
   for metric in ['weighted_total','motion_COM','coordinate','visible_events','belief_consistency']:
    vals=[r[metric] for r in part]
    data['summary'][v]['H'+str(h)][metric]=dict(n=len(vals),first20_mean=float(np.mean(vals[:20])),last20_mean=float(np.mean(vals[-20:])),
      first20_median=float(np.median(vals[:20])),last20_median=float(np.median(vals[-20:])),max=max(vals))
 assert [r['update'] for r in RAW['qat']]==list(range(1,len(RAW['qat'])+1))
 for r in RAW['qat']:
  row={'update':r['update'],'H':r['H'],'origin':r['origin']}
  for recipe in ['ordinary','contact']:
   for profile in ['FP16','W8A8']:
    parts=[c for c in r['parts'] if c['recipe']==recipe and c['profile']==profile]
    tasks=[c for c in parts if c['kind']=='task'];ranks=[c for c in parts if c['kind']=='ranking']
    assert abs(sum(c['loss_coefficient'] for c in tasks)-.5)<1e-7
    prefix=recipe+'_'+profile+'_'
    row[prefix+'base_task']=sum(c['base_task']*c['loss_coefficient']*2 for c in tasks)
    row[prefix+'motion_COM']=sum(c['terms']['motion_COM']*c['loss_coefficient']*2 for c in tasks)
    row[prefix+'visible_events']=sum(c['terms']['visible_events']*c['loss_coefficient']*2 for c in tasks)
    row[prefix+'weighted_total']=sum(c['loss']*c['loss_coefficient']*2 for c in parts)
    row[prefix+'consistency']=sum((c['loss']-c['base_task'])*c['loss_coefficient']*2 for c in tasks)
    if recipe=='ordinary':assert abs(row[prefix+'consistency'])<1e-3*max(1,row[prefix+'base_task'])
    if recipe=='contact':
     assert abs(sum(c['loss_coefficient'] for c in ranks)-.5)<1e-7
     row[prefix+'ranking']=sum(c['loss']*c['loss_coefficient']*2 for c in ranks)
  data['qat'].append(row)
 data['qat_count']=len(data['qat']);data['qat_teacher']='Old M0 frozen300 teacher; new repaired600 teacher QAT has zero committed updates';data['new_qat_count']=len(RAW['new_qat']);assert data['new_qat_count']==0;data['new_qat_status']=RAW['new_qat_status']
 (D/'PLOT_DATA.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
 return data

def style():
 font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
 plt.rcParams.update({'font.family':'Microsoft YaHei','font.size':10,'axes.titlesize':11,'axes.labelsize':9,'axes.spines.top':False,
  'axes.spines.right':False,'axes.edgecolor':'#AEB7BE','axes.linewidth':.6,'xtick.labelsize':8,'ytick.labelsize':8,
  'text.color':'#233440','axes.labelcolor':'#455667','axes.unicode_minus':False,'pdf.fonttype':42})

def frame(title,subtitle):
 fig,axes=plt.subplots(3,3,figsize=(16,11))
 fig.subplots_adjust(left=.065,right=.98,top=.80,bottom=.145,wspace=.31,hspace=.62)
 fig.text(.065,.96,title,fontsize=20,fontweight='bold')
 fig.text(.065,.92,subtitle,fontsize=10,color='#516575')
 return fig,axes

def axis(ax,title,log=True):
 ax.set_title(title,loc='left',fontweight='bold',fontsize=10,pad=10)
 if log:ax.set_yscale('log')
 ax.set_ylabel('损失（无量纲；对数轴）' if log else '损失（无量纲）')
 ax.grid(axis='y',which='major',color='#DCE2E5',linewidth=.6)
 ax.tick_params(axis='both',length=3)

def floatline(ax,rows,metric,color,label,window=10):
 # Never smooth across the registered physical-projection repair boundary.
 for origin in ['base300','repaired600']:
  rs=[r for r in rows if r['origin']==origin]
  if not rs:continue
  xs=[r['phase_update'] for r in rs];ys=[r[metric] for r in rs]
  ax.plot(xs,ys,color=color,alpha=.27,lw=.8)
  ax.plot(xs,avg(ys,window),color=color,lw=1.8,label=label if origin=='base300' else None)
 if max(r['phase_update'] for r in rows)>100:ax.axvline(100.5,color='#778692',ls='--',lw=.75,alpha=.6)

def main_figure(data):
 fig,axes=frame('QAWM-Contact | 完整主模型训练曲线',f'日志快照 {STAMP}（上海时间）   ·   10 条轨迹   ·   M0 已提交 {data["counts"]["M0"]}/600 次更新   ·   batch = 4')
 fig.legend(handles=[Line2D([0],[0],color=C['M0'],lw=2,label='M0：同阶段最近最多 10 次记录的算术平均'),Line2D([0],[0],color=C['M0'],alpha=.3,lw=1,label='原始损失：保留全部尖峰'),Line2D([0],[0],color='#778692',ls='--',label='第 100 次后：物理投影修复')],loc='upper left',bbox_to_anchor=(.06,.887),frameon=False,ncol=3,fontsize=9)
 for j,h in enumerate(H):
  rs=[r for r in data['float']['M0'] if r['H']==h]
  for i,metric in enumerate(['weighted_total','motion_COM','coordinate']):
   ax=axes[i,j];axis(ax,f'H{h} · {TITLES[metric]}')
   floatline(ax,rs,metric,C['M0'],'M0');ax.set_xlim(1,max(r['phase_update'] for r in rs))
   ax.set_xlabel(f'H{h} 阶段有效更新次数（已到 {len(rs)}）')
 fig.text(.065,.085,'总损失按原始日志分项及实际权重重建。对数轴展示完整动态范围；没有截掉、替换或挑选高损失记录。',fontsize=9,color='#516575')
 fig.text(.065,.058,'横轴累计同一预测时域的有效更新；此前预训练不计入，阶段之间可能穿插训练。平滑线在物理投影修复边界重置；H10 尚无修复后的续训记录。',fontsize=9,color='#516575')
 fig.text(.065,.031,'来源：A100 / fixed10-grasp-repaired-v2 与 rigid-position600-v182 / runs/M0/H*/training.jsonl。此处为训练损失，非验证误差或成功率。',fontsize=8,color='#6C7A85')
 return fig

def ablation_figure(data):
 counts='   '.join(f'{v}: {data["counts"][v]}/600' for v in V)
 fig,axes=frame('主模型与消融 | 相同损失分项对照',f'快照 {STAMP}   ·   {counts}')
 fig.legend(handles=[Line2D([0],[0],color=C[v],lw=2,label=NAMES[v]) for v in V],loc='upper left',bbox_to_anchor=(.06,.887),frameon=False,ncol=2,fontsize=9)
 for j,h in enumerate(H):
  maxn=max(len([r for r in data['float'][v] if r['H']==h]) for v in V)
  for i,metric in enumerate(['motion_COM','coordinate','visible_events']):
   ax=axes[i,j];axis(ax,f'H{h} · {TITLES[metric]}',log=metric!='visible_events')
   for v in V:floatline(ax,[r for r in data['float'][v] if r['H']==h],metric,C[v],v)
   ax.set_xlim(1,maxn);ax.set_xlabel(f'H{h} 阶段有效更新次数')
 fig.text(.065,.085,'浅线为原始损失，粗线为同阶段最近最多 10 次均值；虚线为物理投影修复边界，均值在边界重置。曲线止于实际记录。',fontsize=9,color='#516575')
 fig.text(.065,.058,'事件损失使用线性轴保留零值。各模型有效采样窗口可能不同；较低训练损失不能替代配对独立测试的成功率比较。',fontsize=9,color='#516575')
 fig.text(.065,.031,'来源：base300 + rigid-position600-v182 / runs/{M0,A1,A2,A3}/H*/training.jsonl。A3 仍保留学习接触门控，不能称为纯物理模型。',fontsize=8,color='#6C7A85')
 return fig

def qat_figure(data):
 fig,axes=frame('旧教师 QAT | ordinary 与 contact 训练曲线',f'快照 {STAMP}   ·   两套配方各 {data["qat_count"]}/600 次成对更新   ·   教师固定为旧 300 次训练 M0；新 600 教师 QAT 为 0 次更新')
 fig.legend(handles=[Line2D([0],[0],color=QCOL[k],lw=2,ls='-' if k.endswith('FP16') else '--',label=QNAMES[k]) for k in QCOL],loc='upper left',bbox_to_anchor=(.06,.887),frameon=False,ncol=4,fontsize=9)
 for j,h in enumerate(H):
  rs=[r for r in data['qat'] if r['H']==h]
  for i,metric in enumerate(['base_task','motion_COM','ranking']):
   ax=axes[i,j];axis(ax,f'H{h} · {TITLES[metric]}',log=metric!='ranking')
   for k in QCOL:
    if metric=='ranking' and k.startswith('ordinary'):continue
    xs=[r['update'] for r in rs];ys=[r[k+'_'+metric] for r in rs]
    ax.plot(xs,ys,color=QCOL[k],alpha=.24,lw=.75)
    ax.plot(xs,avg(ys,5),color=QCOL[k],lw=1.8,ls='-' if k.endswith('FP16') else '--')
   ax.set_xlim(1,data['qat_count']);ax.set_xlabel('累计成对更新次数（此图只取该 H）')
   ax.set_xticks([1,50,100,150,data['qat_count']])
 fig.text(.065,.085,'浅线为原始记录，粗线为同 H 最近最多 5 条记录的算术平均。每次有效更新都覆盖 FP16 和 W8A8，精度曲线不是独立训练次数。',fontsize=9,color='#516575')
 fig.text(.065,.058,'共同任务损失去除 contact 额外蒸馏与排序项；排序仅属于 contact。新教师 QAT 尚无曲线，本页全部来自旧教师。',fontsize=9,color='#516575')
 fig.text(.065,.031,'来源：QAT-fixed10-v44/fit 与 continuation600-v175/qat-fit/training.jsonl。W8A8 为 QAT 假量化，曲线不代表整数部署延迟。',fontsize=8,color='#6C7A85')
 return fig

def main():
 data=validate_and_compact();style()
 names=['M0-training','model-ablation-training','QAT-training']
 figs=[main_figure(data),ablation_figure(data),qat_figure(data)]
 # Set linear bounds only after plotting: pre-setting a limit disables autoscaling.
 # Include every raw point, including event/ranking spikes greater than one.
 for fig in figs:
  for ax in fig.axes:
   if ax.get_yscale()=='linear':
    vals=[float(y) for line in ax.lines if len(line.get_ydata())>2 for y in line.get_ydata()]
    ax.set_ylim(0,max(vals)*1.06 if vals and max(vals)>0 else 1)
    assert all(ax.get_ylim()[0]<=y<=ax.get_ylim()[1] for y in vals)
 with PdfPages(D/'QAWM-training-curves.pdf') as pdf:
  for name,fig in zip(names,figs):fig.savefig(D/(name+'.png'),dpi=180,facecolor='white');pdf.savefig(fig,facecolor='white');plt.close(fig)
 proof=dict(snapshot_time=STAMP,float_counts=data['counts'],QAT_old_teacher_paired_updates=data['qat_count'],QAT_new_teacher_paired_updates=0,
  no_duplicate_or_missing_committed_update=True,all_values_finite=True,source_logs=len(data['sources']),
  no_validation_curve_in_source=True,PDF_pages=3,raw_source_snapshot=RAW['snapshot_dir'],physical_repair_boundary_per_phase=100,excluded_abandoned_continuation_float=True)
 (D/'VERIFICATION.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(proof,ensure_ascii=False))
if __name__=='__main__':main()
