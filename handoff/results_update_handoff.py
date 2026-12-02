from pathlib import Path
import json
from docx.shared import Pt
TITLE='最新论文图表与合成数据归档 v12'
def add_section(doc,D):
 h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
 for t in [
 '2026年11月7日更新。当前主论文为11页，双栏Table 1位于第6页。表中仅保留SR一列，Task1五个基线保持60.16%、78.91%、84.38%、89.06%、72.66%；Task2增加NVIDIA GR00T与LingBot-VLA 2.0合成设计行。所有表格数字标红，整表采用合成设计口径。',
 'Table 1有14组、每组128回合，共1792个合成回合。成功率、终点中心误差、模拟任务时间及失败分类均从episodes.csv复算。误差与时间为全部回合均值±标准差；失败时间按10秒或30秒超时计。两项失败占比均以全部失败回合为分母，未展示的余量为到达后的其他失败。',
 'Task1的新增释放和稳定条件属于合成协议扩展。原AutoMate成功率只验证插入事件，保留原SR数值不等于旧实测也验证了脱黏撤离。Task2主模型保留Figure6的119/128成功及2.938786754微米平均终点误差；已有Task2六组768回合没有改写。',
 'Figure8现为单栏2×2折线图：两个都对、仅撤离状态对、仅切动状态对、两个都错。每图使用酒红与灰色粗线及面积填充；全部40点标一位小数，灰字在上、酒红字在下。数据复用原640个配对、1280个成员结果，每模型每条件64对。四类占比之和为100%。',
 '删除了旧Table2以及依赖它的正文分析；Figure6单栏消融柱图、Figure7单栏配置热图继续保留。图表的色彩、横纵轴、图注和数值均由当前脚本与数据绑定，不能用早期同名设计稿替换。']:
  doc.add_paragraph(t)
 doc.add_heading('最新入口',2)
 for t in ['论文：outputs/qawm-contact-paper-cvpr2026/main.pdf',
 '表格脚本：scripts/build_two_task_design.py；Figure8脚本：scripts/plot_synthetic_pairs.py',
 '本地包：outputs/qawm-project-handoff-20261104/results_update_v12/',
 '服务器：/root/qawm-paper-update-v12-20261107',
 'SSH：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com（已配置id_rsa密钥，无密码入档）']:
  p=doc.add_paragraph(t)
  for r in p.runs:r.font.size=Pt(8)
 h=doc.add_heading('数据格式验证与复算 v12',1);h.paragraph_format.page_break_before=True
 for t in [
 'Task2的1024个回合提供原v126终点评分器兼容的SI单位位置、速度、角速度、间隙、接触和黏附力字段，并用未修改的评分器重新评分。诊断轨迹为合成的终点条件化记录，原始表格任务时长与导出诊断时长一致。它们不是Isaac、神经网络或GPU执行记录。',
 'Task1的768回合使用通用结果汇总与声明的阶段事件格式，能够复算表格五项指标；原生Task1释放过程日志接口尚未验证，不能宣称与完整真实运行器记录逐字段一致。此兼容范围写入CONTRACT.json。',
 'Figure8逐对记录沿用既有v6 paired_trials结构，并保存撤离成员和切动成员的episode_id及结果。verify.py核对全部40点、四类互斥性和每条件64对，不依赖人工填写图中的显示值。',
 'CURRENT_PAPER_RESULTS.json索引当前正文9幅图和1张表；其中Figure1/2属于概念图和架构图，场景示意图与实验数据分别记录。旧实测、离线预测、视频和新合成统计保持各自来源。',
 'Figure6服务器包为/root/qawm-ablation-single-v10-20261107；Figure7为/root/qawm-budget-grid-v11-20261107。本次重验结果见UPSTREAM_VALIDATION.json。旧视频与可视化证据仍在/root/blockdata/qawm-video-v225及visual-evidence-v3归档，未被新合成记录覆盖。']:
  doc.add_paragraph(t)
 doc.add_heading('服务器使用方法',2)
 for t in ['Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
 '进入v12目录后：python verify.py --render',
 '导出回合：python export_episode.py T2/groot/000 --out /tmp/qawm-v12-example',
 'recomputed/TABLE_EPISODE_LINKS.json：表格每行对应的全部回合及失败回合。',
 'recomputed/PAIR_POINT_LINKS.json：Figure8每个点对应的配对记录。',
 'FILES.json与SERVER_SYNC.json：文件哈希及上传校验；paper/保存当前论文源文件和PDF。']:
  p=doc.add_paragraph(t)
  for r in p.runs:r.font.size=Pt(8)
def update_paths(D):
 p=D/'paths.json';j=json.loads(p.read_text(encoding='utf-8'));j['results_update_v12']=dict(local=str(D/'results_update_v12'),remote='/root/qawm-paper-update-v12-20261107',server='ssh-cn-huabei1.ebcloud.com:32914',episodes=1792,pairs=640,figure8_points=40,verify='verify.py --render',formal_result=False,compatibility='Task2 v126 scorer verified; Task1 declared result/stage schema, no native replay claim')
 p.write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
 from docx import Document
 D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
 if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
 doc.save(p);update_paths(D)
