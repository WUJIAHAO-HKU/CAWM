from pathlib import Path
import json
from docx.shared import Pt
TITLE='论文结果与视频数据的统一格式核对'
def add_section(doc,D):
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v5 已统一核对当前论文的 10 张图、11 张表和 5 个 v225 视频，共 413 项检查通过。核对按每类数据的实际读取程序进行，覆盖论文数值、观测与动作、接触信念、候选预测、预算、精度探针和训练记录。六张数值图在原渲染环境下与论文图逐像素一致。')
    doc.add_heading('补齐的格式与读取验证',2)
    doc.add_paragraph('三个合成回合的 303 帧双 RGB 观测和 300 条动作转移已导出为原生 torch shard，并通过 PublicJointEpisodes 加载。RGB 轴序改为 T×2×3×512×512，动作与奖励长度为 T−1，上一执行动作按时间对齐。H1、H5、H10 窗口与三回合批处理均通过原 batch_windows。')
    doc.add_paragraph('可视化导出扩展为全部 303 行接触信念、303 份候选预测和 303 行预算记录。旧转换器将微米误差写入像素字段的问题已修正，现使用相机重投影。预算字段调用原 MPPIBudget 和 features 核对；完整 QAWM 的六个精度探针同时保存输入、输出张量和 v225 格式统计，可重新计算热图与误差。')
    doc.add_paragraph('六份历史合成训练日志共 3600 条更新已转换为原标量曲线读取器能处理的结构，并保持每条原损失及参数值。其原始计算对象仍按记录声明为 32 维数值模型。完整主模型及 ordinary/contact QAT 的原生 checkpoint、优化器和续训加载继续使用上一节的 v4 包。')
    doc.add_heading('视频与论文逐项对应',2)
    doc.add_paragraph('frame_data_index.jsonl 保存 2331 个显示帧对应的原 RGB、物理 trace、历史信念、候选来源、精度探针和预算请求。原视频中的离线 M0 锚点、局部物理搜索与示例预算日程分别保留来源。QAT_SNAPSHOT_INDEX.json 补上原精度视频输入快照的路径与哈希。')
    doc.add_paragraph('论文的模拟汇总和配对计数仍使用各自原始数据，不由三个格式样例回合反推。PAPER_COVERAGE.json 逐项指向图表来源；六张数值图已重新生成并核对。原环境为 Matplotlib 3.11.2，服务器 3.10.3 的数值文字相同、边距略有差异；LOCAL_RENDER_CHECK.json 固定原环境和字体哈希。')
    doc.add_heading('统一入口与用法',2)
    doc.add_paragraph('本地为交接文档旁 unified_compat_v5，远端路径及验证命令如下。')
    for line in ('cd /root/blockdata/qawm-paper-results/unified-compat-v5-20261106','PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python','$PY audit.py'):
        p=doc.add_paragraph();r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_paragraph('reports/SUMMARY.json 是统一报告；FORMAT_COVERAGE.json 列出实际验证的接口；README_zh.txt 说明转换和重建方法。默认检查已保存样例，--build 重建本目录样例。数据和代码已同步至 EBCloud，交接压缩包包含本地副本。')
    doc.add_paragraph('本次覆盖文件格式、实际读取和展示对应关系。未知视觉监督保持 mask；合成采集策略标签不改写。完整仿真恢复、GPU RNG、各消融专用权重及 CUDA INT8 执行另有验证范围，不计入此次格式检查。')
def update_paths(D):
    p=D/'paths.json';d=json.loads(p.read_text(encoding='utf-8'))
    d['unified_compat_v5']=dict(local=str(D/'unified_compat_v5'),remote='/root/blockdata/qawm-paper-results/unified-compat-v5-20261106',server='ssh-cn-huabei1.ebcloud.com:32914',validation='audit.py',report='reports/SUMMARY.json',coverage='FORMAT_COVERAGE.json',checks_passed=413,paper_figures=10,paper_tables=11,current_videos=5)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    doc.save(p);update_paths(D);print('v5 handoff updated')
