import json
from docx.shared import RGBColor, Pt

def add_section(doc, handoff):
    data=json.loads((handoff/'synthetic/SYNTHETIC_ONLY_release_pairs.json').read_text())
    title=doc.add_heading("Task2 配对释放决策与论文图表",1)
    title.paragraph_format.page_break_before=True
    red=RGBColor.from_string('B3323B')
    def example(text):
        run=doc.add_paragraph().add_run(text)
        run.font.color.rgb=red
    doc.add_paragraph("配对实验选取末帧双视角与机器人状态相近的两个时刻。分别执行直接撤离与切动后撤离，并用同一稳定性判据确定正确动作。只有两个时刻都选对才计为一对正确。")
    example("以下为手工构造的示例。A 的方块随指移动 5.4 µm，直接撤离会带走方块，切动后在目标误差 6 µm 处稳定。B 只移动 0.3 µm，直接撤离后误差为 4 µm，多做一次切动反而使误差达到 15 µm。")
    names=['完整模型','双视角单帧','机器人和动作历史','遮挡历史接触区域','始终直接撤离']
    table=doc.add_table(rows=0,cols=4)
    table.style='Table Grid'
    def row(items):
        for cell,value in zip(table.add_row().cells,items):
            run=cell.paragraphs[0].add_run(value)
            run.font.color.rgb=red
            run.font.size=Pt(9)
    row(['示例方法','未见吸引强度','未见摩擦','两侧都选对 / 128'])
    for name,(x,y) in zip(names,data['methods'].values()):
        assert sum(x)==sum(y)==64
        row([name,' / '.join(map(str,x)),' / '.join(map(str,y)),str(x[0]+y[0])])
    example("两列各 64 对。四个计数依次为两侧都对、仅撤离侧对、仅切动侧对、两侧都错。完整模型单状态正确 213/256，成对正确 91/128；始终撤离则分别为 128/256、0/128。")
    doc.add_heading("论文编排与核对入口",2)
    doc.add_paragraph("图 5 分别展示整回合成功率、固定预算消融、量化排序反转和预算耗时。图 7 用两组堆叠条形图展示未见吸引强度和摩擦工况的四类配对结局。示例图使用多色图形和红色图题。图 8 对齐 v225 脚本录像的四个时刻，展示腕部 RGB、接触估计、离线候选和 QAT 误差；这项单次诊断与模拟成功率分开报告。")
    doc.add_paragraph("交接包中的 synthetic/SYNTHETIC_ONLY_release_pairs.json 保存上述配对计数和 A/B 示例。其余任务比较、量化与预算示例保存在同目录的 SYNTHETIC_ONLY_data.json。")
