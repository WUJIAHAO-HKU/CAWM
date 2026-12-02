"""Append explicitly synthetic full-record testing documentation."""
from pathlib import Path
import json
from docx.shared import Pt

def add_section(doc,D):
    h=doc.add_heading('完整合成记录测试包 v2',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v2 在原模拟汇总之外补充完整格式样例，用于测试轨迹、接触力、候选、预算、训练日志的读取和可视化。所有新文件均标记 synthetic，不进入论文实测统计。原 v1 归档保留，数值未修改。')
    def code(text):
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(5)
        r=p.add_run(text);r.font.name='Consolas';r.font.size=Pt(9)
    doc.add_heading('服务器与本地入口',2)
    code('ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com\ncd /root/blockdata/qawm-paper-results/synthetic-v2-20261106\nPY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python')
    doc.add_paragraph('本地镜像在本交接文档旁的 results_archive_v2；详细字段、生成假设和命令见 TEST_PACKAGE_GUIDE_zh.txt。独立压缩包为 QAWM_SYNTHETIC_TEST_v2_20261106.zip。')
    doc.add_heading('新增记录覆盖',2)
    doc.add_paragraph('三个回合分别演示稳定释放、黏附后被带走、释放后偏离目标。每回合有 101 个观测时刻、6001 个 600 Hz 物理采样点及 101 份规划文件；三回合共 303 份候选记录。H、K、I 随示例日程变化。')
    doc.add_paragraph('每回合提供双视角 512×512 带水印示意 RGB、相机矩阵、工具和机器人状态、动作、GRU128、接触节点与边特征、轨迹、力、间隙和终止记录。候选文件保存分项奖励、得分、可行性、权重、最佳样本与返回序列。')
    doc.add_paragraph('六个训练显示标签各含 600 条更新，实际计算对象是 32 维二次函数和动量 SGD，保留前后参数、梯度、动量、学习率与损失。它们是可核算的日志测试样例，不是 QAWM 或 QAT 训练证据。精度探针独立保存合成输入、权重与 FP32、FP16、W8A8 数值输出。')
    doc.add_heading('核查与复现',2)
    code('python3 scripts/validate.py\n$PY scripts/validate_fixtures.py\npython3 scripts/recompute.py\n$PY scripts/reproduce_figures.py\n$PY scripts/preview_fixtures.py')
    doc.add_paragraph('原六张模拟图从既有汇总值与配对计数复算。新增记录的预览图另存 reproduced/synthetic_fixture_preview.png，不替换论文结果。校验报告见 reports/validation.json 与 validation_fixtures.json。')
    h=doc.add_heading('合成记录的读取与适用范围',1);h.paragraph_format.page_break_before=True
    doc.add_heading('单回合读取示例',2)
    code('EP=synthetic/full_records/episodes/stable_release\n$PY scripts/validate_episode.py "$EP" --allow-synthetic\n$PY scripts/read_fixture.py "$EP" --step 65')
    doc.add_paragraph('不加 --allow-synthetic 时，校验器拒绝合成回合。HDF5 的文件属性和 JSONL 的每行都携带来源标记；manifest 的权重哈希明确说明是生成器占位，不对应 QAWM 权重。')
    doc.add_heading('生成假设',2)
    doc.add_paragraph('运动轨迹由解析函数规定，RGB 是针孔投影示意图，关节信号没有绑定机器人运动学。接触力是随间隙变化的代理量，额外的 unmodeled_balancing_force_N 显式记录规定运动所需的未建模力。数值平衡不等于完成真实接触物理求解。')
    doc.add_paragraph('候选预测由解析生成器产生；MPPI 权重和返回序列可由候选得分重算，但它们不驱动预设执行轨迹。预算 logits、配置和耗时属于脚本示例。配置中的 FP16/W8A8 名称不代表规划真的在相应设备精度下执行。')
    doc.add_paragraph('精度探针进行了 CPU 数值量化对照，支持重新计算误差。训练日志中的参数更新也可重新计算。两者都与真实模型权重、训练数据和部署计时分开，不用于证明 QAT 的任务收益。')
    doc.add_heading('与论文及真实缺项的关系',2)
    doc.add_paragraph('synthetic/aggregates 与 synthetic/pairs 仍是论文模拟图表的唯一数值来源。新增三个回合只覆盖解析和可视化路径，不能扩充成功率分母、补出置信区间或替代真实轨迹。reports/missing_real_records.json 中的真实证据缺项仍然有效。')
    doc.add_paragraph('v2 可由 scripts/generate_fixtures.py 重建。只在自己的复制目录运行生成和 seal 脚本，以免覆盖已有文件哈希。后续正式结果应由真实 checkpoint 运行和评测记录独立汇总。')

if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text=='完整合成记录测试包 v2' for x in doc.paragraphs):add_section(doc,D);doc.save(p)
    pp=D/'paths.json';v=json.loads(pp.read_text(encoding='utf-8'))
    v['synthetic_test_package_v2']=dict(local=str(D/'results_archive_v2'),server='ssh-cn-huabei1.ebcloud.com:32914',remote='/root/blockdata/qawm-paper-results/synthetic-v2-20261106',
        origin='synthetic',paper_metric_source='original aggregates only; full_records are separate format tests',guide='TEST_PACKAGE_GUIDE_zh.txt')
    pp.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8');print('v2 handoff updated')
