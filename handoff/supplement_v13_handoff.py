from pathlib import Path
import json
from docx import Document
from docx.shared import Pt
D=Path(__file__).resolve().parent;TITLE='附录与合成原始记录更新 v13'
def add_section(doc,D):
 h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
 for t in [
 '2026年11月8日更新。附录按A实验设置、B模型训练实现、C接触与动力学、D量化与预算、E配对决策和失败、F视频与复现六部分重写。当前附录9页，7张结果/机制图及5张表。最新正文为10页，Figure9已增至6个时间点。',
 '新增数值明确标记SYNTHETIC_DESIGN_V13，图注保留红色说明，图内采用正常科研配色。柱图使用渐变透明、粗描边及黑色顶线；折线采用参考图的蓝绿酒红橙、加粗线条和浅色填充；热图采用蓝浅色酒红渐变。',
 '数据包括640个QAT端点回合、136850条原v126兼容诊断行、128个匹配预测窗口、4变体×4预测时域、2048条共享候选动作序列及5精度评分、221次预算选择、640个既有配对结果、4个解释性分支终点与4类失败示意。',
 '附录QAT表固定H5/K16/I1，与正文自适应主模型不是同一配置。FP32/FP16/PTQ/普通QAT/接触QAT对应116/115/96/106/114次成功，分母均128。候选评分诊断与端点回合是并列合成设计，不声称前者实际驱动后者。',
 '新增接触与预算时间线使用同一22秒、221点时钟。正文Figure9仍取自旧脚本仿真视频及离线模型探针，时刻为8、14.5、21、28、31.5、36.5秒；两者不得混称同一回合。',
 '所有数值曲线来自raw/，derived/RESULT_LINKS.json提供字段、索引、回合对应关系；SCHEMA.json记录NPZ形状和类型，RAW_HASHES.json检查来源未被改写。']:
  doc.add_paragraph(t)
 doc.add_heading('最新文件入口',2)
 for t in ['正文：outputs/qawm-contact-paper-cvpr2026/main.pdf',
 '附录：outputs/qawm-contact-paper-cvpr2026/supplementary.pdf',
 '源码：sec/appendix_v13.tex；入口：sec/supplementary_content.tex',
 '本地数据与脚本：outputs/qawm-project-handoff-20261104/supplement_v13/',
 '服务器：/root/qawm-supplement-v13-20261108',
 '连接：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com（已配置密钥）']:
  p=doc.add_paragraph(t)
  for r in p.runs:r.font.size=Pt(8)
 h=doc.add_heading('附录复算和兼容范围',1);h.paragraph_format.page_break_before=True
 for t in [
 '运行python render.py后执行python verify.py。验证逐回合通过原v126评分器，核对成功率、误差、F1、排序反转率、平均与p95延时、utility argmax和配对四类计数。负向测试检查修改成功标志或汇总值不能通过对应检查。',
 'python generate.py会重新生成明确标记的合成数据；验证脚本不自动生成缺失数据。原生回合导出命令：python export_episode.py v13/qat/4/000 --out /tmp/qawm-v13-example。',
 '导出包含endpoint.json、context.json、protocol.json、termination_record.json、native/vdw_trace.jsonl和SYNTHETIC_ORIGIN.json。与真实数据对齐的是已核对的端点评分接口、单位及字段；预测/预算NPZ为声明的诊断张量格式。',
 '本包不包含虚构的训练优化器、checkpoint推理、原生INT8内核或Isaac恢复执行记录。训练超参数表是拟定复现配方，合成数据不能证明该配方的实际训练效果。',
 '旧配对计数沿用既有640组，四类结果与正文Figure8一致。S6中的4个分支示例单独标为解释性设计；失败图也是机制示意，不代表失败样本统计。',
 '服务器上传前仅清理了两个可重新下载的pip缓存文件，记录在CACHE_RECLAIM.json；原始回合、模型、视频没有删除。远端来源哈希和复算回执见SERVER_SYNC.json。']:
  doc.add_paragraph(t)
 doc.add_heading('结果文件索引',2)
 for t in ['S1 adhesion.npz；S2/S5 timeline.npz及catalog.json',
 'S3 predictions.npz；S4 quantization.npz',
 'S6 paired_example.npz；S7 failure_examples.jsonl.gz',
 'QAT表 qat_episodes.jsonl.gz及quantization.npz',
 '配对表 paired_trials.jsonl.gz；旧附录 previous_supplementary_content.tex',
 '服务器Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python']:
  p=doc.add_paragraph(t)
  for r in p.runs:r.font.size=Pt(8)
def update_paths(D):
 p=D/'paths.json';j=json.loads(p.read_text(encoding='utf-8'));j['supplement_v13']=dict(local=str(D/'supplement_v13'),remote='/root/qawm-supplement-v13-20261108',appendix=str(D.parent/'qawm-contact-paper-cvpr2026/supplementary.pdf'),main=str(D.parent/'qawm-contact-paper-cvpr2026/main.pdf'),origin='SYNTHETIC_DESIGN_V13',verify='python verify.py',figures=7,qat_episodes=640)
 p.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
 p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
 if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
 doc.save(p);update_paths(D)
