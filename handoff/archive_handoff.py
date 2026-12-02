"""Append the results archive guide to the existing handoff."""
from pathlib import Path
import json
from docx.shared import Pt,RGBColor

def add_section(doc,D):
    h=doc.add_heading('模拟结果服务器归档与复算',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('已将现有模拟结果整理为可复算数据包，使用统一字段、来源标记和文件哈希。56 个汇总数值与 10 行配对计数覆盖当前两套示例数据。数据包能够重算论文的模拟图表；没有给定的真实轨迹、接触力和网络输出保留为缺项。')
    doc.add_heading('服务器路径与命令',2)
    doc.add_paragraph('连接英博云服务器后进入以下目录。归档不启动 GPU，也不改变正在运行的训练和评测。')
    def code(text):
        p=doc.add_paragraph()
        p.paragraph_format.space_after=Pt(5)
        for i,line in enumerate(text.splitlines()):
            r=p.add_run(('\n' if i else '')+line);r.font.name='Consolas';r.font.size=Pt(9)
    code('ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com\ncd /root/blockdata/qawm-paper-results/synthetic-v1-20261106\npython3 scripts/validate.py\npython3 scripts/recompute.py\npython3 scripts/test_validation.py')
    doc.add_paragraph('本地镜像位于本交接文档旁的 results_archive_v1。reports/validation.json 给出逐项校验，reproduced/summary.json 保存重算值。MANIFEST.json 固定原始数据、论文快照、规范与代码的 SHA256。')
    doc.add_heading('复现图形与数据入口',2)
    doc.add_paragraph('使用已有 Isaac Python 环境运行绘图脚本。输出在 reproduced/source_snapshot；包含原交接文档四张图与当前论文两张模拟结果图。绘图只运行 numpy 和 matplotlib。')
    code('PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python\n$PY scripts/reproduce_figures.py')
    doc.add_paragraph('synthetic/aggregates/metrics.jsonl 保存汇总值与原始 JSON 定位；synthetic/pairs/counts.json 保存配对四类结局。source_snapshot 保留原始文件及论文快照，specifications/figure_sources.json 关联图表与数据。')
    doc.add_heading('论文口径',2)
    doc.add_paragraph('自适应主模型与固定 FP32 消融完整模型分别对应 87/81 和 88/82 的 nominal/persistent 示例成功率。QAT 与预算示例只属于 nominal；H10 位置误差的工况未指定。完整模型配对计数重算为 91/128 对、213/256 个状态。未给样本量的成功率不补造分母或置信区间。')
    doc.add_paragraph('原交接图中的 Task1 假设值继续归档，但不替换论文实测基线。v225 脚本录像、离线预测和 v226 场景检查另列外部索引，不能当作这些假设成功率的原始试验。')
    h=doc.add_heading('真实记录规范与待补数据',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('记录规范位于 specifications/recording_contract.json，manifest 格式见 episode_manifest.schema.json。templates 仅为带 template_only 标记的空模板，不是实验数据。reports/missing_real_records.json 列出五类研究共 54 项记录缺项。')
    doc.add_heading('每次试验应保存的记录',2)
    for text in [
        '观测与执行：无损双 RGB、标定与时间戳、机器人状态、请求动作、限幅命令及实际执行运动。',
        '信念与规划：GRU128、四节点和三条接触边特征、接触输出、每轮候选动作及预测、分项奖励、可行性、MPPI 权重、最终返回序列。',
        '物理与结果：逐子步位姿、速度、角速度、接触间隙、黏附与摩擦力、力矩，以及完整终止和一秒稳定观察记录。真值与模型输入分开存储。',
        '量化与分配：实际提交的训练更新、量化参数、同输入不同精度输出、分配器输出、执行精度与 H/K/I、各模块耗时和峰值显存。',
        '配对释放：实际配对身份、匹配误差、完整场景与接触记忆快照、四条分支执行记录、筛选比例及未见物理参数区间。']:
        doc.add_paragraph(text)
    doc.add_heading('核查与补采',2)
    code('$PY scripts/test_episode_contract.py\n$PY scripts/validate_episode.py /absolute/path/to/episode')
    doc.add_paragraph('真实记录校验检查哈希、维度、时序、四元数、候选权重和稳定窗口等内部一致性。测试只生成临时格式样例并自动删除。校验通过不替代场景重放、物理真实性检查或原始成功判据重算。')
    code('python3 scripts/validate.py --require-measured\n# 此命令应拒绝将当前模拟包作为实测结果')
    doc.add_paragraph('实际试验完成后，将原始记录存入新的 measured 版本，由记录重算统计并更新论文。不得把模拟汇总反向补成真实轨迹。v225 的脚本演示最终中心误差约 28.76 µm，不能作为 10 µm 判据下的成功试验。')
    doc.add_paragraph('详细命令和字段说明见 README_zh.txt；上传回执与服务器校验见 reports/remote_receipt.json、reports/remote_validation.json。缺项描述仅针对模拟结果的证据，不表示服务器其他目录绝无相关记录。')

if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx'
    d=Document(p)
    if not any(x.text=='模拟结果服务器归档与复算' for x in d.paragraphs):
        add_section(d,D);d.save(p)
    paths=json.loads((D/'paths.json').read_text(encoding='utf-8'))
    paths['synthetic_results_archive']=dict(local=str(D/'results_archive_v1'),server='ssh-cn-huabei1.ebcloud.com:32914',
        remote='/root/blockdata/qawm-paper-results/synthetic-v1-20261106',origin='synthetic',
        validation='python3 scripts/validate.py',recompute='python3 scripts/recompute.py',
        missing='reports/missing_real_records.json',specification='specifications/recording_contract.json')
    (D/'paths.json').write_text(json.dumps(paths,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Handoff and path index updated')
