from pathlib import Path
import json,shutil
from docx import Document
from docx.shared import Pt
D=Path(__file__).resolve().parent;H=D.parent;P=H.parent/'qawm-contact-paper-cvpr2026'
p=H/'QAWM_Contact_Project_Handoff.docx';title='原生执行核验与文稿修复 v15'
backup=D/'handoff_before.docx'
if not backup.exists():shutil.copy2(p,backup)
doc=Document(p)
if any(x.text==title for x in doc.paragraphs):raise RuntimeError('v15 already appended')
note=doc.paragraphs[0].insert_paragraph_before('最新状态以文末 v15 为准。合成汇总的数值复算已通过；完整模型到原生闭环结果的生成链尚未通过。Task1 新建场景回放与历史论文回合分开记录。')
for r in note.runs:r.font.size=Pt(10)
h=doc.add_heading(title,1);h.paragraph_format.page_break_before=True
for text in [
 '本次核验实际运行了原生 Isaac 场景、CUDA INT8 算子和学习式分配器，并保留成功检查与失败回合。交付范围是合成测试包及其执行证据，不能将此前设计的成功率追认为新回合实测结果。',
 'Task1 新建了圆形包络轴孔的合成释放场景。两次独立 Isaac/PhysX 进程各执行 12,000 个物理步，保存位置、四元数、线速度、角速度、双指吸引力、工具间隙、接触反力和指令。第二次回放与第一次逐列完全一致。该场景采用脚本插入和原生动力学释放，不是旧网格环境或学习策略的重放。',
 'Task1 末段中心误差均值为 0.05287 µm。位置、支撑、漂移、撤离和力消失检查通过；速度与角速度未达到稳定阈值，完整任务评分为失败。回放可重复与任务成功分别记录，不以修改判据把失败改为成功。',
 'Task2 使用已有 v226 范德华近似场景，完整模型接收原生双 RGB 和允许的机器人状态。已保存模型输入、GRU/接触图后验、分配器特征及全部候选配置效用。学习式分配器选择 W8A8/H10/K16，但模型首步 geometry_valid=false，规划拒绝执行，动作数为 0。未生成抓放成功回合。',
 '原生 QAT 独立探针实际执行 35 次 CUDA torch._int_mm。保存每次 INT8 输入矩阵、INT8 权重矩阵和 INT32 输出；独立整数矩阵乘积逐元素完全一致，同时通过 fake-quant 对照。该检查证明原生算子执行，不能替代被视觉门槛阻断的整次规划。',
 '分配器权重 SHA256 为 dd9bff75975ec4696442c13594c3a6230827daf9f3cfa8b1fd07c649b9c471dc，来自合成部件执行训练。CPU 重新载入后复算选择一致。原正式 v215 目录只有 6/48 条试验，无训练完成的 utility.pt；两者不得混称。'
]:doc.add_paragraph(text)
doc.add_heading('黏附模型与论文口径修复',2)
for text in [
 '新 Task1 力函数与 Task2 原生 C++ 力函数核对了 3,202 个样本。最大差为 6.62×10⁻²⁴ N；两者均随局部正间隙衰减，1 nm 正则项，10–20 nm 平滑截断。参数为假设有效参数，没有真实材料标定。附录 S1 的 30 nm/500 nm 曲线是另一组解释性扫参，现已明确区分。',
 '主文 QAT 反转率统一为附录张量复算的 5.93%→0.98%，不再引用旧版 9%→3%。主文多秒级延时与附录亚秒级合成延时缺乏共同执行绑定，现已声明不能合并为加速结论。失效的补充表格指引已改为项目历史归档。',
 '正文、附录及大表明确保留合成设计口径；Task1 基线历史 SR 数字未修改。论文仍为待实验验证的设计稿。'
]:doc.add_paragraph(text)
h=doc.add_heading('执行数据与复算入口',1);h.paragraph_format.page_break_before=True
paths=[
 '服务器：EBCloud，ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com，使用已配置密钥。',
 '新执行包：/root/qawm-execution-repair-v15-20261108',
 '本地：'+str(D),
 '最新正文：'+str(P/'main.pdf'),
 '最新附录：'+str(P/'supplementary.pdf'),
 '正文与附录源文件：main.tex；supplementary.tex；sec/appendix_v13.tex。',
 'Task1：task1-r1/、task1-r2/ 中的 scene.usda、runner.py、manifest.json、native_trace.npz、result.json。',
 'Task2：task2-r5/ 中的 bindings.json、runner.py、policy-000-failed.pt.gz、result.json 与 native/ 原生场景日志。',
 'QAT：NATIVE_QAT_PROBE.json、native_qat_operands.npz。',
 '力模型：FORCE_LAW_VALIDATION.json、vdw_force_samples.csv、force_probe.cpp、force_probe.so。',
 '核验：EXECUTION_VALIDATION.json；STRICT_GATE_CHECK.json；SERVER_VERIFY.json。'
]
for text in paths:
    par=doc.add_paragraph(text)
    for r in par.runs:r.font.size=Pt(9)
doc.add_heading('使用方法和未完成项',2)
for text in [
 '在服务器新执行包目录下使用 /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python。运行 verify_execution.py --allow-incomplete 只核对已有记录结构及复算；去掉参数会对完整生成链进行检查，当前正确返回退出码 1。不能把前一命令退出码 0 当成完整任务通过。',
 'Task1 复跑：python task1_native_replay.py --output task1-new --compare task1-r1。输出目录必须不存在；新进程等待共享 GPU 锁，不中断其他任务。运行环境、源代码及场景发生变化后应生成新记录，不覆盖旧回合。',
 'Task2 复跑：python native_chain.py --output task2-new --controls 300。该程序使用合成训练权重和学习式分配器，保留原始视觉有效性及规划约束。预计仍会触发当前视觉门槛；应修复或训练感知模块后生成新的版本。',
 '独立 QAT 探针：python native_qat_probe.py。黏附力核验：python verify_force_law.py。完整检查还要求有效候选推演、实际动作执行、独立端点评分和所有原始文件绑定。目前缺少 Task2 成功闭环、旧合成汇总的逐回合原生因果复算，以及旧 Task1 环境的原始回放。',
 '本次清理了约 306 MiB 可重新下载的 pip 缓存，未删除模型、视频和原始实验。检查记录见 CACHE_RECLAIM.json。调试失败回合 r1–r4 仍保留，不计入正式成功率。'
]:doc.add_paragraph(text)
doc.save(p)
j=json.loads((H/'paths.json').read_text(encoding='utf8'))
j['execution_repair_v15']=dict(local=str(D),remote='/root/qawm-execution-repair-v15-20261108',data_origin='synthetic_fixture_plus_actual_execution_checks',structural_checks_pass=True,full_chain_complete=False,task1_native_fixture_replay=True,task1_original_replay=False,task2_executed_controls=0,qat_native_probe_calls=35,latest_main=str(P/'main.pdf'),latest_supplement=str(P/'supplementary.pdf'),verify='python verify_execution.py',scope='New executions do not retrospectively bind old authored aggregates')
(H/'paths.json').write_text(json.dumps(j,ensure_ascii=False,indent=2),encoding='utf8')
print('Updated handoff and paths.json')
