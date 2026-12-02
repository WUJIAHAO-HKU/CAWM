from pathlib import Path
from docx import Document
p=Path(__file__).resolve().parent.parent/'QAWM_Contact_Project_Handoff.docx';d=Document(p)
assert 'Table 1' in d.paragraphs[4].text and 'Figure 6' in d.paragraphs[4].text
d.paragraphs[4].text='本文档归档论文、图表、模型及服务器入口。当前将真实设计记录、历史 Task1 基线测量和新原生执行核验分开管理。数值复算证明图表与所存记录一致；实际模型调用和闭环结果以独立执行文件为准。v15 修订替代旧版本中将原始记录直接表述为原始实验记录的口径。'
d.paragraphs[3].text='交接日期 2026年11月4日    最新执行核验与文稿修订 2026年11月9日'
d.save(p)
