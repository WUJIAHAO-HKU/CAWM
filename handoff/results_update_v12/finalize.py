from pathlib import Path
import shutil,json,hashlib,re
D=Path(__file__).resolve().parent;H=D.parent;P=H.parent/'qawm-contact-paper-cvpr2026'
for folder in ['reconstructed-ablation-design-20261107/single-column-128','reconstructed-budget-grid-20261107']:
 for p in (P/folder).iterdir():
  if p.is_file() and p.suffix in ['.csv','.json','.txt']:
   q=D/'paper'/p.relative_to(P);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
for p in (P/'data').glob('*'):
 if p.is_file() and p.suffix in ['.json','.csv','.txt','.md']:
  q=D/'paper/data'/p.name
  if not q.exists():shutil.copy2(p,q)
old=json.loads((P/'data/paper_visual_provenance_20261106.json').read_text())
oldmap={e['id']:e for e in old['entries']}
def expand(p):
 text=p.read_text(encoding='utf-8')
 return re.sub(r'\\input\{([^}]+)\}',lambda m:expand(P/(m[1]+'.tex')),text)
text=expand(P/'main.tex');entries=[]
for env,body in re.findall(r'\\begin\{(figure\*?|table\*?)\}(.*?)\\end\{\1\}',text,re.S):
 labels=re.findall(r'\\label\{([^}]+)\}',body)
 label=labels[-1] if labels else 'unlabeled';e=dict(oldmap.get(label,{}));e.update(id=label,aliases=labels,type=env)
 if label=='tab:two_task_comparison':e.update(origin='reconstructed_design',source='paper/data/two_task_comparison_design/episodes.csv',replay='verify.py',links='recomputed/TABLE_EPISODE_LINKS.json')
 elif label=='fig:reconstructed_release':e.update(origin='reconstructed_pairs',source='paired_trials.jsonl.gz',replay='verify.py --render',links='recomputed/PAIR_POINT_LINKS.json')
 elif label=='fig:task2_controls':e.update(origin='reconstructed_design',source='/root/qawm-ablation-single-v10-20261107',replay='verify.py --render')
 elif label=='fig:budget_grid':e.update(origin='reconstructed_design',source='/root/qawm-budget-grid-v11-20261107',replay='verify.py --render')
 else:e.update(archive='/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106',note=e.get('note','Prior unchanged source evidence'))
 entries.append(e)
assert len(entries)==10,len(entries)
(D/'CURRENT_PAPER_RESULTS.json').write_text(json.dumps(dict(main_pdf_sha256=hashlib.sha256((P/'main.pdf').read_bytes()).hexdigest(),main_figures=9,main_tables=1,entries=entries,
 unchanged_supplement_archive='/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106',
 current_video_archive='/root/blockdata/qawm-video-v225',
 status='All main figure/table environments indexed; metric/data provenance remains differentiated'),ensure_ascii=False,indent=2),encoding='utf-8')
(D/'README_zh.txt').write_text('论文更新与重建数据归档 v12\n'
 '本包对应2026年11月7日最新论文：Table1双任务单SR列、Task2新增GR00T/LingBot-VLA 2.0、Figure8四面板带数值面积折线图。\n'
 '服务器 /root/qawm-paper-update-v12-20261107；SSH ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com（使用已配置密钥）。\n'
 'Python /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python\n'
 '复算：进入本目录后 python verify.py --render\n'
 '导出：python export_episode.py T2/groot/000 --out /tmp/qawm-v12-example\n'
 'paper/main.pdf及paper/sec/results_tables/two_task_design.tex为最新论文和表；paper/scripts/plot_reconstructed_pairs.py为最新Figure8脚本。\n'
 'Table1：1792回合（T1 768、T2 1024），全部重建。原始字段、逐组统计、固定假设位于paper/data/two_task_comparison_design/。\n'
 'Task1的五个基线SR保留既有聚合值；重建的释放和稳定标签不能反推旧实测已有这些能力。\n'
 'Figure8：paired_trials.jsonl.gz保存640对、1280个成员结果，复用v6已有记录。40点由四分类重计，未新增观测或显著性结论。\n'
 'native/T2.jsonl.gz：原v126评分器JSONL字段及SI单位，1024回合均重新计分；轨迹是终点条件化构造，不能称为Isaac执行。\n'
 'native/T1.jsonl.gz：通用episode_summary及扩展阶段格式。没有原生Task1释放日志接口可验证，因此未宣称完整原生Task1仿真重放。\n'
 '导出的endpoint.json是评分器返回结构，episode_summary.json是显式扩展汇总；不伪装为含actions/sensor_audits的完整原生runner日志。\n'
 'Figure6已有v10原始包；Figure7已有v11原始包，UPSTREAM_VALIDATION.json记录本次服务器重验。CURRENT_PAPER_RESULTS.json逐项覆盖当前9图1表及其证据位置。\n'
 '原视频/物理状态/模型推理证据保留于既有v3-v9与v225路径，新比较数据不替换它们。所有新增记录均formal_result=false。\n'
 'FILES.json为服务器文件哈希清单；recomputed/保存按回合复算后的指标、图和链接；SERVER_SYNC.json为上传核验收据。\n',encoding='utf-8')
print('Indexed',len(entries),'current figure/table environments')
