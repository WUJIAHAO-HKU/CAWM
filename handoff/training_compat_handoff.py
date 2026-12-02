from pathlib import Path
import json
from docx.shared import Pt

TITLE='训练记录与断点恢复格式兼容'
def add_section(doc,D):
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v4 补齐完整 QAWM 主模型、QAT 双配方续训与 QAT 推理导出的原生格式样例。服务器 CPU 加载验证共 27 项通过，覆盖 1,098,888 个模型参数；训练曲线提取代码可直接读取两种日志。记录统一保留 synthetic 来源标记。')
    doc.add_heading('文件与验证结果',2)
    doc.add_paragraph('float/checkpoint.pt 保存完整 state_dict、AdamW 视觉与其他参数两组状态、训练阶段、采样顺序和游标、随机数状态及未提交梯度。原模型恢复函数严格加载通过，原训练器恢复代码完成状态恢复。恢复后的下一次更新与保存前连续执行的模型张量和 AdamW 状态逐项一致。')
    doc.add_paragraph('qat/paired-resume.pt 保存 ordinary 与 contact 两套模型、优化器和梯度，以及共享候选、组件游标、loss scale 和精度更新计数。两种配方均通过恢复与下一步更新一致性检查。qat/ordinary-checkpoint.pt 和 contact-checkpoint.pt 均由原 qat_export.load_qat 加载，通过全部量化算子的 FP16 与 W8A8 fake-quant 前向检查。')
    doc.add_paragraph('float 和 qat 目录均含 training.jsonl、protocol.json、status.json。原曲线提取逻辑成功解析损失项与更新计数；parsed_curves.json 保存解析结果。当前训练器没有独立 scheduler，v4 验证的是原生分阶段学习率应用函数及其对 Adam moments 的保留。')
    doc.add_heading('路径与运行方式',2)
    doc.add_paragraph('本地目录为本交接文档旁的 training_compat_v4。服务器使用既有 EBCloud SSH 连接，远端目录如下。')
    for line in ('/root/blockdata/qawm-paper-results/training-compat-v4-20261106',
                 'cd /root/blockdata/qawm-paper-results/training-compat-v4-20261106',
                 'PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
                 '$PY verify_training.py'):
        p=doc.add_paragraph();r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_paragraph('默认命令只加载并检查既有 checkpoint，更新校验报告。添加 --build 可重新生成本 v4 目录的合成样例。validation.json 是检查报告，contract.json 记录字段、形状和 dtype，files.json 记录文件哈希；continuous_expected.json 保存连续执行对照摘要。')
    doc.add_heading('范围与版本',2)
    doc.add_paragraph('本次验证使用完整模型参数与数值测试目标，覆盖训练记录、恢复逻辑和导出接口。完整物理任务训练入口、数据集 reader、各消融专用权重、GPU RNG 和 CUDA INT8 kernel 尚需各自验证。QAT 恢复采用保存的 v195 训练器代码片段；该版本与 contact178 导出记录的源码哈希均已登记，避免混淆版本。')
    doc.add_paragraph('v4 扩展此前 v3 的兼容范围；v1 至 v3 的论文数据、图表和视频来源保持原有索引。v2 的小型优化器样例仍保留，完整 QAWM 训练格式联调请使用 v4。')

def update_paths(D):
    p=D/'paths.json';data=json.loads(p.read_text(encoding='utf-8'))
    data['training_compat_v4']=dict(local=str(D/'training_compat_v4'),remote='/root/blockdata/qawm-paper-results/training-compat-v4-20261106',server='ssh-cn-huabei1.ebcloud.com:32914',validation='verify_training.py',report='validation.json',tests_passed=27,parameter_count=1098888,origin='synthetic',scope='M0 and paired QAT checkpoint/resume, native curve parsing, CPU operator loading')
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    for paragraph in doc.paragraphs:
        if paragraph.text.startswith('已验证现有图表的来源与数值重绘，以及指定的接触信念和候选可视化接口。'):
            paragraph.text='v3 已验证现有图表的来源与数值重绘，以及指定的接触信念和候选可视化接口。训练 checkpoint 和日志的兼容性现已由后续 v4 补充，详见下一节；完整机器人观测传输、CUDA 执行和仿真恢复状态另行验证。'
    doc.save(p);update_paths(D);print('Training compatibility documentation updated')
