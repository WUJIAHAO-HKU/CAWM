from pathlib import Path
import json
from docx.shared import Pt
TITLE='模拟结果的回合级执行与复算'
def add_section(doc,D):
    report=json.loads((D/'episode_linkage_v6/reports/SUMMARY.json').read_text(encoding='utf-8'))
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v6 将原有模拟汇总连接到 3980 个合成执行回合，覆盖 391683 个控制步和 35688 次候选规划。56 项模拟指标与 10 组配对计数已由回合记录复算一致。新分母、配置身份、执行动作及评分规则统一保存在数据库中。')
    doc.add_heading('成功率和模型配置',2)
    doc.add_paragraph('主结果、消融、QAT 与预算对比共 27 组，每组纳入全部 100 个回合，包括失败回合。100 是本次合成协议选择的分母；原始汇总副本保持不变。每个回合关联方法、条件、种子、重置状态、配置 ID 与哈希；各消融使用独立配置身份。')
    doc.add_heading('候选选择和预算执行',2)
    doc.add_paragraph('每次规划记录精度标签、H、K、候选动作、预测状态、teacher/student 分数及选中索引。校验器核对所选动作确实进入合成执行器，并逐步重放后继状态。QAT 每组包含 500 个有效排序比较；预算账本关联每次规划的候选规模和相对成本。')
    doc.add_heading('释放决策和未见条件',2)
    doc.add_paragraph('五个方法在两个参数划分上各使用 64 对场景，共 1280 个分支。同一对保留相同当前几何观测、不同历史特征和接触状态。分支执行撤离或切动，再按终态分为双正确、仅撤离正确、仅切动正确、双错误；计数由评分器重新生成。Task2 使用 10 微米误差、撤离后 1 秒稳定观察及 300 步超时。')
    doc.add_heading('合成记录的生成范围',2)
    doc.add_paragraph('本层按已有模拟汇总构造回合，再检查执行与评分一致性。它运行简化准静态执行器；消融开关是配置标签，精度排序采用受控扰动，预算采用阶段日程，相对成本系数拟合原汇总。原生 checkpoint、训练回合与 CUDA 内核绑定保留为空，未将 v4 加载测试权重冒充本次回合的来源。')
    doc.add_paragraph('原 H10 误差未指定环境条件，新增 400 个离线误差探针明确采用 nominal 回合，保留原条件为 unspecified。原视频继续沿用 v5 帧索引；新合成回合不回填到原视频，也不改变原图表数值。')
    h=doc.add_heading('回合数据的定位和使用',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('交接目录下 episode_linkage_v6 保存本地副本。服务器副本位于以下目录，使用 NumPy 和 SQLite 即可读取，无需启动 GPU 或 Isaac。')
    for line in ('/root/blockdata/qawm-paper-results/episode-linkage-v6-20261106',
                 'PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
                 '$PY validate.py',
                 '$PY inspect_records.py --metric syn-0008',
                 '$PY inspect_records.py --episode syn6-episode-00701 --out /tmp/qawm-syn'):
        p=doc.add_paragraph();r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_heading('按问题查文件',2)
    items=[('一个成功率包含哪些回合','reports/RECOMPUTED_METRICS.json 给出原指标 ID、分子分母及所有 episode ID。links 表连接指标与回合。'),
      ('某个回合用了哪个模型','EPISODE_INDEX.jsonl 给出模型 ID 和哈希；MODEL_REGISTRY.json 给出配置定义和原生绑定状态。'),
      ('候选是否实际执行','导出回合的 trace.npz 与 candidates.json，可比对计划步、所选索引、动作及后继状态。'),
      ('预算收益如何复算','costs 表逐次保存配置规模、成本系数和分量。该层使用假设相对成本，不代表硬件计时。'),
      ('配对释放结果如何归类','paired_trials 表关联两个分支；reports/RECOMPUTED_PAIRS.json 给出从终态复算的计数。'),
      ('论文和原视频如何对应','PAPER_EPISODE_LINKS.json 连接论文模拟图表；VIDEO_BINDING.json 保留原 v5 视频数据链。')]
    for title,body in items:
        p=doc.add_paragraph();p.add_run(title+'。').bold=True;p.add_run(body)
    doc.add_heading('校验与后续原生绑定',2)
    doc.add_paragraph(f'本次 {report["checks"]} 项检查通过，覆盖数据库外键、文件哈希、完整分母、动作重放、候选选择、评分、配对和参数划分。关闭夹爪合拢的反事实检查也验证了合成执行器不会继续抬起物体。')
    doc.add_paragraph('NATIVE_EXECUTION_BINDINGS.json 逐配置列出尚需接入的原生权重、训练记录、评测日志及真实精度/分配器执行记录。今后新增正式结果时按这些键替换数据源，保留合成包作为回归测试。README_zh.txt 和 SCHEMA.json 给出完整字段、单位、时间对齐和重建命令。')
def update_paths(D):
    p=D/'paths.json';x=json.loads(p.read_text(encoding='utf8'))
    x['episode_linkage_v6']=dict(local=str(D/'episode_linkage_v6'),remote='/root/blockdata/qawm-paper-results/episode-linkage-v6-20261106',server='ssh-cn-huabei1.ebcloud.com:32914',origin='synthetic_aggregate_conditioned_fixture',episodes=3980,metrics=56,paired_groups=10,validation='validate.py',guide='README_zh.txt',native_model_execution=False)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    doc.save(p);update_paths(D);print('v6 handoff updated')
