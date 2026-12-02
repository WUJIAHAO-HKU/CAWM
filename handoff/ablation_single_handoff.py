from pathlib import Path
import json
from docx.shared import Pt
TITLE='单栏消融图的逐回合合成数据 v10'
def add_section(doc,D):
 h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
 for text in [
 '2026年11月7日新增。对应最新金色、浅绿、紫色和红色渐变单栏图：9组，每组128回合，共1152条合成回合；旧20回合版本保留。',
 '每回合包含90条10Hz诊断，共103680条。字段包括物体位置、线速度、角速度、支撑间隙、工具净空、接触计数和黏附力，采用原生SI单位；附源/目标位置、尺寸、终止协议和原评分器输出。',
 '记录由已设定的合成终点构造，再用未修改的v126终点评分器计分。完整成功要求抬升、10微米位置容差、支撑、撤离、脱离及最后1秒稳定。每组3个低位置误差失败保留未释放/未稳定状态。',
 'verify.py读取全部压缩原始记录，重算每个成功标志、终点误差、成功率和统计量，再绘图。实心/空心点数量与柱高一致。此次本地重绘PNG与原图逐像素一致；负例测试验证残余黏附会将成功改判为失败。',
 '全部标记synthetic_endpoint_conditioned_fixture、formal_result=false。该包兼容正式终点评分输入/输出，不冒充完整策略执行日志。RGB监视器、模型、Isaac及物理求解器未执行，相关绑定明确为空；原始视频数据链保持独立。']:
  doc.add_paragraph(text)
 doc.add_heading('路径与使用',2)
 for text in ['/root/qawm-ablation-single-v10-20261107','本机交接目录：ablation_single_v10/',
 '服务器Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
 '进入该目录后运行：python verify.py --render',
 '单回合展开：python export_episode.py full 0 --out /tmp/qawm-synthetic-full-000']:
  p=doc.add_paragraph(text);p.paragraph_format.space_after=Pt(3)
  for r in p.runs:r.font.size=Pt(8)
 doc.add_paragraph('records/*.jsonl.gz保存原始诊断；INDEX.json定位回合；source/保留原图数据；scorer/为原评分器；recomputed/为复算输出；reference/为原图。CONTRACT.json与README_zh.txt说明兼容范围，SERVER_SYNC.json保存服务器验证结果。')
def update_paths(D):
 p=D/'paths.json';x=json.loads(p.read_text(encoding='utf-8'))
 x['ablation_single_v10']=dict(local=str(D/'ablation_single_v10'),server='ssh-cn-huabei1.ebcloud.com:32914',remote='/root/qawm-ablation-single-v10-20261107',episodes=1152,diagnostic_rows=103680,origin='synthetic_endpoint_conditioned_fixture',validation='verify.py --render',export='export_episode.py full 0 --out /tmp/qawm-synthetic-full-000',compatibility='v126 endpoint scorer inputs/outputs; not full native runner execution')
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
 from docx import Document
 D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
 if not any(t.text==TITLE for t in doc.paragraphs):add_section(doc,D)
 doc.save(p);update_paths(D)
