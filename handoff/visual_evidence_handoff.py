from pathlib import Path
import json
from docx.shared import Pt

def add_section(doc,D):
    h=doc.add_heading('论文图表来源与接口兼容核对',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v3 对当前正文和附录的 10 个图、11 个表建立了逐项来源索引。六张数值图由保存的数据和脚本重新生成，按相同分辨率栅格化后与当前论文图逐像素一致。来源与展示数值核对通过，不代表缺失的原始实验记录已经补齐。')
    doc.add_heading('归档入口',2)
    p=doc.add_paragraph();r=p.add_run('/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106');r.font.name='Consolas';r.font.size=Pt(9)
    doc.add_paragraph('本地镜像位于交接文档旁 visual_evidence_v3。PAPER_ASSET_REGISTRY.json 覆盖所有当前图表；VIDEO_REGISTRY.json 记录 v225 视频的路径、帧率、哈希和所用记录。paper 保存论文快照；sources 保存原数值、诊断数据、四个时间戳的原视频帧与生成代码。')
    doc.add_heading('四类来源分别管理',2)
    doc.add_paragraph('模拟结果使用原始汇总和构造的配对计数；Task1 历史结果使用原报告和 CSV；v225 展示脚本录像及离线模型诊断；封面、架构、机理图使用设计说明、提示词及场景参数。说明性插图不视为测量图，不为它们编造力或轨迹。')
    doc.add_heading('格式兼容性检查',2)
    doc.add_paragraph('适配器把合成 HDF5 导出为当前真实 v225 的 belief.jsonl 与 m0 预测 JSON 格式，检查字段、类型、H/K 维度及四元数长度。HDF5 的 xyzw 显式换序为 native JSON 的 wxyz。所有导出保留 synthetic 标记，原日志不被覆盖。')
    code='PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python\n$PY scripts/validate_evidence.py\n$PY scripts/reproduce_all_numeric_figures.py\nEP=/root/blockdata/qawm-paper-results/synthetic-v2-20261106\n$PY scripts/export_native_compatible.py "$EP/synthetic/full_records/episodes/stable_release"'
    p=doc.add_paragraph();r=p.add_run(code);r.font.name='Consolas';r.font.size=Pt(8.5)
    doc.add_paragraph('检查报告位于 reports/validation.json、figure_raster_comparison.json、native_compatibility.json 和 remote_video_check.json。重绘仅写入 reproduced，不修改当前论文。')
    doc.add_heading('已验证的范围',2)
    doc.add_paragraph('v3 已验证现有图表的来源与数值重绘，以及指定的接触信念和候选可视化接口。训练 checkpoint 和日志的兼容性现已由后续 v4 补充，详见下一节；完整机器人观测传输、CUDA 执行和仿真恢复状态另行验证。')

if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text=='论文图表来源与接口兼容核对' for x in doc.paragraphs):add_section(doc,D);doc.save(p)
    p=D/'paths.json';d=json.loads(p.read_text(encoding='utf-8'))
    d['visual_evidence_v3']=dict(local=str(D/'visual_evidence_v3'),remote='/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106',
        registry='PAPER_ASSET_REGISTRY.json',compatibility_scope='v225 belief and m0 JSON layouts only',full_experimental_equivalence=False)
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');print('v3 documentation updated')
