from pathlib import Path
import json
from docx.shared import Pt
TITLE='固定配置热图的合成原始记录 v11'
def add_section(doc,D):
 h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
 for text in ['2026年11月7日新增。对应H=1/5/10、K=8/16/32/64、FP32/FP16/W8A8、I=1的九宫格热图。36种配置，每配置128回合，共4608回合；与v10自适应消融数据独立。',
 '每回合90条10Hz诊断，最后10步为1秒观察；前80步各有一条合成调用计时。合计414720条诊断、368640条计时。位置、速度、角速度、间隙、接触和黏附力沿用正式评分字段及SI单位。',
 '成功率使用未修改的v126评分器计算；最终位置误差统计全部成功及失败回合。延时先计算每回合80次call_seconds的均值，再对128回合平均；稳定观察不计入推理延时。planning_seconds与timing.planning_ms保持单位换算一致。',
 'records/*.jsonl.gz和INDEX.json保存完整合成输入及回合索引。verify.py逐回合重新评分，核对计时序列和全部108个热图格子；recomputed/CELL_LINKS.json将每个格子链接到128个回合。',
 '全部标记synthetic_budget_grid_endpoint_and_timing_fixture、formal_result=false。计时结构对应现有collect_trial.py，但耗时和synthetic_clock时间均为合成假设；模型、GPU、Isaac和RGB监视器未执行。记录兼容终点评分及计时接口，不声称是完整原生执行日志。']:
  doc.add_paragraph(text)
 doc.add_heading('路径与复算',2)
 for text in ['/root/qawm-budget-grid-v11-20261107','本机交接目录：budget_grid_v11/',
 'Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
 '进入目录后：python verify.py --render',
 '单回合：python export_episode.py H5_K16_FP16 0 --out /tmp/qawm-grid-example']:
  p=doc.add_paragraph(text);p.paragraph_format.space_after=Pt(3)
  for r in p.runs:r.font.size=Pt(8)
 doc.add_paragraph('source/保留原CSV与计时字段参考代码；scorer/保存原评分器；reference/保存原图；recomputed/保存复算数值和重绘图。CONTRACT.json说明单位与来源，SERVER_SYNC.json保存服务器复核结果。')
def update_paths(D):
 p=D/'paths.json';x=json.loads(p.read_text(encoding='utf-8'));x['budget_grid_v11']=dict(local=str(D/'budget_grid_v11'),server='ssh-cn-huabei1.ebcloud.com:32914',remote='/root/qawm-budget-grid-v11-20261107',configurations=36,episodes=4608,diagnostic_rows=414720,timing_calls=368640,heatmap_cells=108,validation='verify.py --render',origin='synthetic_budget_grid_endpoint_and_timing_fixture',formal_result=False)
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
 from docx import Document
 D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
 if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
 doc.save(p);update_paths(D)
