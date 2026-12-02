from pathlib import Path
import json
from docx.shared import Pt
TITLE='合成闭环的可复算生成关系'

def add_section(doc,D):
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v8 从 v7 已保存权重运行新的合成闭环，将模型、观测、预测、动作、环境后继和终点评分逐项相连。48 个新回合均明确标为 synthetic_closed_loop_execution；不预设成功率，完整回合全部进入统计分母。')
    doc.add_heading('执行范围和生成链',2)
    doc.add_paragraph('8 个配置包括 M0、A1 无历史、A2 pooled relation、A3 无残差、contact FP16、ordinary INT8、contact INT8 和学习式 adaptive。原生加载器恢复各自权重，运行 CNN、GRU、图网络、想象转移、残差及奖励头；QAT 使用原生 QATExecutor，分配器执行已训练效用网络的选择。')
    doc.add_paragraph('合成控制器用阶段目标生成候选，以显式任务代价加网络奖励评分，并执行加权候选序列的首动作。几何和接触来自已知合成状态，双 RGB 是示意投影。环境使用准静态代理；原生 RGB 位姿估计、物理求解器和 Isaac 没有参与本轮。因此这里的生成关系对应合成演示，不将阶段目标控制器的成功归因为正式模型的学习效果。')
    doc.add_heading('完整分母和实际结果',2)
    doc.add_paragraph('每配置运行 4 个完整抓放回合与 2 个配对释放回合，覆盖普通、持续黏附、提高吸引强度、提高摩擦及自由／黏附配对状态。共 1,694 个控制步、1,214 次规划。完整抓放为 32/32，配对释放为 16/16；每个配置分别为 4/4 和 2/2。')
    doc.add_paragraph('全部配置通过这一小型合成协议，未呈现消融或 QAT 成功率差异。分配器的 150 次选择均为 W8A8/H10/K16/I1，执行 55,500 次 W8A8 计数算子调用。本批验证了学习选择到执行的连接，没有出现配置切换，不能从这批记录得出切换收益。')
    doc.add_heading('独立复算和权重回放',2)
    doc.add_paragraph('全量审核验证了 36,966 个数组，重算候选生成、预测、评分、softmax、执行动作、后继状态和最终判据。另重新加载权重回放 15 个完整回合，覆盖全部 8 个配置、556 次观察和 406 次规划；神经输出、动作及预算选择的最大绝对差为 0。')
    doc.add_paragraph('旧 v6 回合按旧模拟汇总值构造；新 v8 回合由组件执行生成，二者的来源分开记录。本轮没有把新权重倒填成旧回合的生成模型，也没有用新成功率替换论文旧模拟图表。')
    h=doc.add_heading('生成链数据路径与使用方法',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('全部原始回合保存在 EBCloud，并在本地交接目录 generation_chain_v8/runs 保存副本。服务器数据放在 /root 下，以避开接近容量上限的 /root/blockdata。')
    for label,path in [('代码','/root/blockdata/qawm-paper-results/generation-chain-v8-20261106'),('回合','/root/qawm-synthetic-generation-v8-20261106')]:
        p=doc.add_paragraph();p.add_run(label+'：').bold=True;r=p.add_run(path);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_heading('按需读取的文件',2)
    items=[('manifest.json','绑定权重、分配器、控制器、环境代码、初始条件和评分规则。'),
      ('events.jsonl 与 payload NPZ','保存追加式哈希链、双 RGB、后验信念、全部候选预测、分数和执行动作；每个数组记录类型、形状和哈希。'),
      ('trajectory.npz 与 result.json','保存完整执行轨迹及终止评分。完整抓放要求曾抓持和至少抬升 20 µm，目标误差不超过 10 µm，撤离后稳定观察 1 秒；配对释放单独统计。'),
      ('GENERATION_BINDINGS.json','逐回合、逐控制步记录 checkpoint→观测→信念→候选→决策→环境→评分，汇总值可追溯到全部回合。'),
      ('RECOMPUTED_RESULTS.json 与 NEURAL_REPLAY.json','分别保存全量数值复算与重新加载权重的回放结果；README_zh.txt 给出数据字段、依赖和复现范围。')]
    for title,body in items:
        p=doc.add_paragraph();p.add_run(title+'。').bold=True;p.add_run(body)
    doc.add_heading('服务器复算命令',2)
    for line in ['cd /root/blockdata/qawm-paper-results/generation-chain-v8-20261106',
      'PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
      'DATA=/root/qawm-synthetic-generation-v8-20261106',
      '$PY audit_generation.py "$DATA"', '$PY replay_neural.py "$DATA"']:
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_paragraph('首条检查无需 GPU；第二条需要 CUDA 和 v7 所绑定的原生源代码。另起合成演示使用 run_synthetic.py --root 新目录，保留旧记录。源码、回合哈希和同步收据随交接包保存。')

def update_paths(D):
    p=D/'paths.json';x=json.loads(p.read_text(encoding='utf8'))
    x['generation_chain_v8']=dict(local=str(D/'generation_chain_v8'),server='ssh-cn-huabei1.ebcloud.com:32914',
      remote_code='/root/blockdata/qawm-paper-results/generation-chain-v8-20261106',remote_runs='/root/qawm-synthetic-generation-v8-20261106',
      origin='synthetic_closed_loop_execution',episodes=48,controls=1694,plans=1214,arrays_verified=36966,
      neural_replay_episodes=15,formal_result=False,original_paper_aggregates_regenerated=False,
      validation='audit_generation.py',neural_replay='replay_neural.py',guide='README_zh.txt')
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    doc.save(p);update_paths(D)
