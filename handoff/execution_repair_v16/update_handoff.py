from pathlib import Path
from datetime import datetime
import json,shutil,re
from docx import Document
from docx.shared import Pt
D=Path(__file__).resolve().parent;H=D.parent;P=H.parent/'qawm-contact-paper-cvpr2026'
path=H/'QAWM_Contact_Project_Handoff.docx';title='完整模型执行链修复与自动核验 v16'
if not (D/'handoff_before_v16.docx').exists():shutil.copy2(path,D/'handoff_before_v16.docx')
doc=Document(path)
for section in doc.sections:
    for paragraph in section.header.paragraphs:
        if re.search(r'2026\s*年\s*11\s*月\s*8\s*日',paragraph.text):
            paragraph.text=re.sub(r'2026\s*年\s*11\s*月\s*8\s*日','2026年11月9日',paragraph.text)
            for run in paragraph.runs:run.font.size=Pt(8)
for i,paragraph in enumerate(doc.paragraphs):
    if paragraph.text==title:
        node=paragraph._p
        while node is not None and node.tag.endswith('}p'):
            following=node.getnext();node.getparent().remove(node);node=following
        break
status=json.loads((D/'PIPELINE_STATUS.json').read_text())
audit=json.loads((D/'CHAIN_AUDIT.json').read_text())
stamp=datetime.now().strftime('%Y-%m-%d %H:%M')
verdict='全部通过' if audit['all_passed'] else '尚未全部通过'
summary=f'最新执行状态见文末 v16，更新于 {stamp}。已训练 QAT178 的 FP16 与原生 W8A8 策略调用均已执行成功。完整抓放、学习式分配器闭环及独立恢复核验以 CHAIN_AUDIT.json 为准；当前结论为{verdict}。'
for paragraph in doc.paragraphs:
    if paragraph.text.startswith('最新状态以文末 v15') or paragraph.text.startswith('最新执行状态见文末 v16'):
        paragraph.text=summary;break
else:doc.paragraphs[0].insert_paragraph_before(summary)
h=doc.add_heading(title,1);h.paragraph_format.page_break_before=True
texts=[
 'v16 修复了权重与执行模块绑定。v15 原生回合加载的是合成格式测试权重，视觉输出接近初始化；同一帧 RGB 输入下，已训练 M0 与 QAT178 均通过几何检查，对象置信度分别为 0.9155 和 0.9505。v16 使用已训练 QAT178，不改动模型结构或几何有效性判据。',
 '场景启动会缓存同名旧 diagnostic_policy 模块，并可能安装阶段式步长规则。v16 按绑定路径独立加载策略类，逐项核对源代码哈希，再断言旧阶段规则未安装；每次实际执行的精度、H、K、I 必须与选定配置一致。每回合独立保存执行器一致性回执。',
 '完整模型 FP16/H1/K8 首次调用耗时 97.91 秒，W8A8/H1/K8 为 98.40 秒；两者均包含参考执行器一致性预检。每次调用分别记录 1,028 次对应精度层执行，随后在原生混合 Isaac 场景执行了模型动作并取得新观测。上述记录证明首步闭环可执行，不是抓放成功率。',
 f'配对配置记录已完成 {status.get("completed_trials",0)}/{status.get("total_trials",12)} 条，流程快照为 {status.get("state")}。集成配置为 FP16/H1/K8、W8A8/H1/K8、FP16/H1/K16、W8A8/H3/K8，覆盖精度、预测步长与候选数量。完整原始调用与实际执行后的状态保留在各回合目录。',
 '分配器拟合使用开发种子 2026112101 的两个起始组（前缀 0 和 1），独立验证使用 2026112102。前缀由同一学习策略实际执行，不使用脚本接近动作。每个配置记录单控制区间的实际收益；仿真私有状态仅用于离线收益标签，不进入模型或分配器输入。该小规模配对试验用于执行链集成。',
 'UtilityRegressor 已完成 600 次更新并保存全部快照。训练从第 80 步原样恢复为单线程，消除 320 线程调度开销；第 599 步独立重算第 600 步，权重、优化器及部署权重逐位一致。QAT178 与该学习式分配器已进入 Task2 闭环，保留 300 步上限及撤离后固定 1 秒观察规则。'
]
for text in texts:doc.add_paragraph(text)
doc.add_heading('原生物理核验',2)
doc.add_paragraph('Task1 新建圆形包络轴孔场景在两次独立进程中均通过全部 8 项终点检查。每次以 24 kHz 执行 240,000 个物理步，20 列状态与力记录逐列完全一致，末段平均中心误差为 0.20756 µm。该版本使用等价单位转换与更小积分步，成功阈值保持不变，回放结果见 TASK1_PAIR_RESULT.json。场景采用脚本插入和原生动力学释放，材料参数未标定；这不是旧 Task1 网格或历史论文回合的重放。')
doc.add_paragraph('Task2 原生环境采用 v226 外部 C++ 刚体接触求解器，Isaac 负责关节、渲染和状态回读。表面吸引采用 1 nm 正则项及 10–20 nm 平滑截断的距离衰减模型。新执行记录为明确标识的合成环境数据，不会反向替代论文此前人为设计的汇总结果。')
h=doc.add_heading('运行入口与证据路径',1);h.paragraph_format.page_break_before=True
for text in [
 '服务器：EBCloud；ssh -i "$HOME\\.ssh\\id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com。',
 '执行目录：/root/qawm-execution-repair-v16-20261109',
 'Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
 '本地执行包：'+str(D),
 '模型：learned-budget-v215/contact178.pt；SHA256 为 1ba405c4b96e48d84395c785d082aaf7d667765e10cdd27b1bede5e08295bdc7，FP16 与 W8A8 各 178 次 QAT 更新。完整模型与原生算子的加载实现为 runtime.py、qat_export.py。',
 '主流程：pipeline.py；进度：PIPELINE_STATUS.json、pipeline-resumed.log；早期记录：pipeline.log；自动核验：watch_chain.py、watch-chain-scaled.log。',
 '已执行首步记录：utility-first-r1/ 与 utility-int8-r2/；原始模型输入、后验、候选动作和评分、动作、执行后状态保存在 control-000.pt.gz；result.json 保留资源与结果字段。',
 '配对试验：utility-种子-p前缀-配置/；学习分配器：utility.pt、utility.json；来源：UTILITY_SOURCES.json；训练快照、线程切换恢复请求和回执：allocator_training/。',
 '完整闭环输出：task2-learned-r1/；新进程动作回放：task2-learned-replay-r1/。policy-*.pt.gz 保存输入、随机状态、后验、想象、分配器输入与效用、原生整数算子样本；native-*.pt.gz 保存实际动作、后续 RGB、原生物理记录及独立评分行。稳定观察的每一步分别保存。',
 '严格核验：audit_chain.py、CHAIN_AUDIT.json；动作与候选核验：audit_actions.py；优化器恢复：verify_allocator_resume.py、ALLOCATOR_RESUME.json；回放：replay_task2.py；Task1：task1_pair.py、task1_native_final.py、task1-final-r1/ 与通过后生成的 task1-final-r2/。完整性清单由 seal_evidence.py 生成。'
]:
    q=doc.add_paragraph(text)
    for run in q.runs:run.font.size=Pt(9)
doc.add_heading('核验与复跑方法',2)
for text in [
 '登录服务器并进入执行目录后运行 tail -f pipeline-resumed.log 查看主流程；运行 tail -f task2-learned-r1.log 查看每次策略与原生动作执行。cat task2-learned-r1/status.json 可查看闭环进展。',
 '使用上述 Python 执行 audit_chain.py 进行严格检查。退出码 0 才代表该执行链各门槛全部满足；--allow-incomplete 用于查看正在运行的检查项，不能据此宣称闭环通过。',
 'pipeline.py 可复用已完成的配对结果；遇到已有但未完成的输出目录会停止并保留记录，避免覆盖失败证据。原生场景共享 GPU 锁；已处理上一进程释放锁与 CUDA 上下文退出之间的短暂间隔，不中断其他任务。',
 '当前最新正文：'+str(P/'main.pdf'),
 '当前最新附录与上述正文同目录：supplementary.pdf。完整路径另存于 paths.json。',
 '论文源文件同目录：main.tex、supplementary.tex、sec/appendix_v13.tex。本次更新执行核验，论文设计数据尚未由新原生结果替换。'
]:doc.add_paragraph(text)
doc.save(path)
paths=json.loads((H/'paths.json').read_text(encoding='utf-8'))
paths['execution_repair_v16']=dict(local=str(D),remote='/root/qawm-execution-repair-v16-20261109',updated_at=stamp,
  all_passed=audit['all_passed'],latest_status='PIPELINE_STATUS.json',strict_audit='CHAIN_AUDIT.json',
  command='python audit_chain.py',main_pdf=str(P/'main.pdf'),supplementary_pdf=str(P/'supplementary.pdf'),
  scope='Trained QAT178, matched native trials, learned allocator and independent replay in synthetic environments')
(H/'paths.json').write_text(json.dumps(paths,ensure_ascii=False,indent=2),encoding='utf-8')
(H/'LATEST_HANDOFF.txt').write_text('最新交接文档：'+str(path)+'\n最新执行目录：'+str(D)+'\n服务器：/root/qawm-execution-repair-v16-20261109\n完整闭环是否通过以 CHAIN_AUDIT.json 为准。\n',encoding='utf-8')
print('Updated v16 handoff and path index:',stamp)
