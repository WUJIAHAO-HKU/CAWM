from pathlib import Path
from datetime import datetime
import hashlib,json,shutil
from docx import Document
from docx.shared import Inches,Pt,RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

D=Path(__file__).resolve().parent
W=D.parents[1]
P=W/'outputs/qawm-contact-paper-cvpr2026'
L=P/'round11'
SYN=W/'outputs/hypothetical-qawm-preview-20261104'
R='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11'
E=R+'/fixed10-matched-evaluation-v3-measurement-tolerance'
T='/opt/qawm-contact/round11'
data=json.loads((SYN/'SYNTHETIC_ONLY_data.json').read_text(encoding='utf-8'))
plan=json.loads((L/'online-budget-v214/REPLAY_BINDINGS.json').read_text(encoding='utf-8'))
snapshot=json.loads((W/'outputs/qawm-handoff-evidence-20261104.json').read_text(encoding='utf-8'))
doc=Document()
sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.66);sec.bottom_margin=Inches(.63)
sec.left_margin=sec.right_margin=Inches(.7)
sec.header_distance=sec.footer_distance=Inches(.25)

for name in ['Normal','Body Text','Title','Subtitle','Heading 1','Heading 2','Caption']:
    st=doc.styles[name];st.font.name='Calibri';st.font.color.rgb=RGBColor.from_string('000000')
    st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'微软雅黑')
doc.styles['Normal'].font.size=Pt(10.5)
doc.styles['Normal'].paragraph_format.line_spacing=1.12
doc.styles['Normal'].paragraph_format.space_after=Pt(6)
doc.styles['Title'].font.size=Pt(23)
doc.styles['Title'].font.bold=True
for st in doc.styles:
    pp=st.element.find(qn('w:pPr'))
    if pp is not None:
        for border in list(pp.findall(qn('w:pBdr'))):pp.remove(border)
doc.styles['Heading 1'].font.size=Pt(17)
doc.styles['Heading 1'].paragraph_format.space_before=Pt(4)
doc.styles['Heading 1'].paragraph_format.space_after=Pt(10)
doc.styles['Heading 2'].font.size=Pt(12)
doc.styles['Heading 2'].paragraph_format.space_before=Pt(9)
doc.styles['Heading 2'].paragraph_format.space_after=Pt(5)
doc.styles['Caption'].font.size=Pt(9)
doc.styles['Caption'].font.color.rgb=RGBColor.from_string('5E6874')
header=sec.header.paragraphs[0]
header.text='QAWM Contact 项目交接  |  2026 年 11 月 4 日'
header.runs[0].font.size=Pt(8)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run('项目资料与合成示意分区归档   ·   ')
field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
for run in footer.runs:run.font.size=Pt(8)

def p(text,bold=False,style=None):
    x=doc.add_paragraph(style=style);r=x.add_run(text);r.bold=bold
    return x
def h(text,level=2):return doc.add_heading(text,level)
def page(title):
    x=h(title,1);x.paragraph_format.page_break_before=True
def code(text):
    x=p(text)
    x.paragraph_format.space_after=Pt(6)
    x.paragraph_format.line_spacing=1.0
    for r in x.runs:r.font.name='Consolas';r.font.size=Pt(9)
    return x
def table(headers,rows,widths=None,font=9.5):
    t=doc.add_table(rows=1,cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    if widths:
        for c,w in zip(t.columns,widths):c.width=Inches(w)
    for c,s in zip(t.rows[0].cells,headers):c.text=str(s)
    for row in rows:
        for c,v in zip(t.add_row().cells,row):c.text=str(v)
    for i,row in enumerate(t.rows):
        pr=row._tr.get_or_add_trPr();no=OxmlElement('w:cantSplit');pr.append(no)
        if i==0:rep=OxmlElement('w:tblHeader');pr.append(rep)
        for j,c in enumerate(row.cells):
            if widths:c.width=Inches(widths[j])
            c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tc=c._tc.get_or_add_tcPr()
            sh=OxmlElement('w:shd');sh.set(qn('w:fill'),'23384D' if i==0 else ('F3F6F8' if i%2==0 else 'FFFFFF'));tc.append(sh)
            borders=OxmlElement('w:tcBorders')
            for k in ('top','left','bottom','right','insideH','insideV'):
                e=OxmlElement('w:'+k);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
            tc.append(borders)
            margins=OxmlElement('w:tcMar')
            for side,v in [('top',75),('bottom',75),('left',95),('right',95)]:
                e=OxmlElement('w:'+side);e.set(qn('w:w'),str(v));e.set(qn('w:type'),'dxa');margins.append(e)
            tc.append(margins)
            for para in c.paragraphs:
                para.paragraph_format.space_after=Pt(1);para.paragraph_format.line_spacing=1.04
                for run in para.runs:
                    run.font.size=Pt(font)
                    if i==0:run.bold=True;run.font.color.rgb=RGBColor(255,255,255)
    doc.add_paragraph().paragraph_format.space_after=Pt(1)
    return t
def pic(file,width=7.05):
    x=doc.add_paragraph();x.alignment=WD_ALIGN_PARAGRAPH.CENTER
    x.add_run().add_picture(str(file),width=Inches(width))
    x.paragraph_format.space_after=Pt(5)
def path_entry(label,value):h(label);code(str(value))

p('QAWM Contact 论文项目交接文档',style='Title')
p('面向微观装配的视觉接触图世界模型与量化感知规划',style='Subtitle')
p('交接日期  2026 年 11 月 4 日    接收对象  论文与实验接手同学')
p('本文记录研究目标、完整模型、论文和开发入口、服务器分工与连接方式，并完整归档四组假想结果的原始数值及配图。接手工作应从冻结的配置和权重绑定开始，避免根据目录版本号推断实验是否完成。真实基线实验不在本次交接范围；模拟图中的假想参照数据原样保留。')
h('研究目标')
p('微观装配中，相似的 RGB 画面可能对应不同接触状态，工具撤离时会产生不同结果。QAWM Contact 通过双视角视觉历史估计接触信念，用显式物理与受约束残差预测交互，再通过 MPPI 选取动作。QAT 保护低精度预测和动作排序，学习式预算分配器选择当前值得投入的数值精度、预测时域和候选数量。')
h('交接时的状态')
table(['对象','已核实状态'],[
 ('论文','最新现存编译件为 main.pdf 和 supplementary.pdf，修改时间均为 2026 年 11 月 3 日。本文没有修改或重新编译论文。'),
 ('主模型','当前冻结检查点实际 520 次更新，H1 200 次、H5 200 次、H10 120 次；不是已完成 600 次训练。'),
 ('QAT','contact 权重实际 178 次更新，FP16 与 W8A8 分支均有更新；对应旧教师，不等同于主模型 520 步的配套 QAT。'),
 ('学习式分配器','2026 年 11 月 4 日 20 时 27 分核对：6／48 个配置试验完成；第 7 个启动时因临时目录空间不足停止。utility.pt 尚不存在。'),
 ('验证与结果','QAT 导出通过 140 项算子检查、5 个循环模块检查与三步完整预测对照。导出验证不是正式闭环成功率。')],[1.05,6.0])
h('主要研究任务')
p('Task1 是微轴孔插装。轴长 250 µm，有效轴径 23.149 µm，有效孔径 24.602 µm，单边径向间隙 0.727 µm。孔座外部约 240 µm 的尺寸不能写成孔径。')
p('Task2 当前使用 50 µm 立方体、350 µm 支撑台，在同一支撑面内搬移约 150 µm。旧稿中的 80 µm 物体和 200 µm 台面已由当前场景替代。')

page('完整模型架构')
pic(P/'figures/Figure2_architecture_quant_budget_v8_open_panels.png')
p('图 1  当前论文 Figure2 架构图。原始文件位于论文 figures 目录，交接包提供副本。',style='Caption')
h('真实观察更新')
p('腕部 RGB 提供夹爪与零件的局部细节，固定 RGB 提供工作空间的全局几何。两路共享 CNN；空间特征用于区域和关键点提取，几何支路利用标定、重投影与跟踪估计位姿和运动。机器人状态、手指开度与上一执行动作共同输入 GRU128，形成历史信念。')
h('接触图与物理预测')
p('接触图包含左指、物体、右指和静态接收几何四个节点，重点建模左指与物体、右指与物体、物体与支撑或孔座三种关系。两轮消息传递输出接触、滑移和可见分离概率；三个事件并非互斥分类。物理模块预测执行器响应、接触、摩擦、黏附和支撑，小型残差网络修正局部接触冲量，最终通过接触约束求解与积分得到下一状态。')
h('想象预测与动作执行')
p('候选动作评估直接推进物理状态、历史先验和图特征，不重复运行 CNN，也不生成未来 RGB。MPPI 对多条动作序列评分并更新名义序列，验证更新后的序列后执行其第一个动作；下一帧真实观察到来后重新规划。评分回到候选搜索表示优化迭代，不表示执行一个未经验证的单步“最佳动作”。')

page('训练和量化预算分配')
h('训练顺序与符号')
table(['名称','在本项目中的含义'],[
 ('M0','完整主模型。当前冻结版本为约 109 万参数的完整视觉接触图模型。'),
 ('A1','不携带学习到的观察历史；共同的几何和速度跟踪仍保留，不能直接称为单帧感知。'),
 ('A2','以池化关系替换接触图消息传递的消融。'),
 ('A3','关闭接触残差的消融；不是严格意义上的纯物理模型。'),
 ('H1 H5 H10','训练或预测展开 1、5、10 步。目录带 H10 不代表每次在线规划实际使用 H10。'),
 ('K 与 I','K 为候选序列数，I 为 MPPI 优化迭代次数。'),
 ('QAT 与 PTQ','QAT 在训练中模拟低精度并更新权重；PTQ 在训练后量化。不能将二者的结果互换。')],[1.0,6.05])
h('QAT 的实际接入')
p('v215 从 contact178.pt 严格恢复完整权重与训练量化尺度，覆盖 35 个线性算子，包括图更新、GRU 的矩阵运算、先验、残差及事件和奖励头。W8A8 使用每输出通道权重尺度及每张量激活尺度；FP16 使用共享主权重的半精度计算。观察编码保持 FP32，物理状态和评分采用原有浮点表示。底层求解器保留既有数值实现，含内部 FP64 算术，交接时应注意论文中“接触求解均为 FP32”的表述与这一细节尚需统一。')
h('学习式分配器的实际接入')
p('论文定义的是效用回归器 Uψ，而不是阶段阈值规则，也不要求一定使用 PPO。输入为 17 维接触事件、熵、几何与速度有效性、目标误差、近期规划和资源预算特征，加 5 维配置编码；32 与 32 隐层的 MLP 共 1825 个可训练参数。')
p('配置库包含 FP32、FP16、W8A8，H 取 3 或 5，K 取 8 或 16，I 固定为 1，共 12 种配置。先在相同起点、固定 3 个控制步的窗口中采集实际执行回报，再训练效用网络。选择时用实测时间上分位数、余量和显存约束筛选可行配置，再取预测效用最高者；没有可行配置时不发出动作。')
p('v214 是阶段规则加动态 PTQ 的早期开发版本；v215 才是当前 QAT 加学习效用分配的实现入口。效用标签采集、网络拟合和后续规划回放已串联，但当前由于采集停止，尚没有训练好的自适应分配权重。')

page('本地论文和交接文件入口')
path_entry('Windows 工作区',W)
path_entry('论文目录',P)
path_entry('最新已存在论文 PDF',P/'main.pdf')
path_entry('最新已存在补充材料 PDF',P/'supplementary.pdf')
path_entry('LaTeX 入口和正文',P/'main.tex')
code('正文：sec/0_abstract.tex 至 sec/5_conclusion.tex\n方法：sec/3_method.tex    实验：sec/4_experiments.tex\n补充材料入口：supplementary.tex    文献库：references.bib')
path_entry('本地开发脚本和证据',L)
path_entry('最新 QAT 和学习式分配器代码',L/'learned-budget-v215')
code('qat_export.py  profiles.py  learned_allocator.py  deployment.py\ncollect_trial.py  fit_utility.py  owner.py  replay_adaptive.py\nQAT_BINDING.json  EXPORT_RECEIPT.json  IMPLEMENTATION_RECEIPT.json')
path_entry('跨轮次交接状态索引',L/'rigid-position600-v182/GOAL_HANDOFF.json')
p('GOAL_HANDOFF.json 和旧状态文件是有时间戳的快照。交接前应同时检查远端日志和实际文件；例如旧快照写“采集中”，本次远端核对已经显示临时磁盘不足而停止。')

page('服务器开发代码和数据路径')
p('以下 R、E、T 是本页的路径缩写。交接包 paths.json 保存每一项展开后的绝对路径，便于复制。')
code('R = '+R+'\nE = '+E+'\nT = '+T)
h('仿真与正式评测代码  AIMAX')
code('R/full-task-60substep-data-v1/native-scene\nR/intermediate-M0-transfer-v18/source/full_model.py\nR/runtime/source-v4-kernel5/Mini/contact_physics_v1/native_model\nR/intermediate-M0-transfer-v18/runtime\nR/M0-H5-success-priority-native-v1/package/visual-task-formal-mppi.py\nE/package-bounded-graph-v213\nE/native_bridge_unique_runtime_v2.py')
p('native-scene 是当前相机标定和实际仿真场景入口。完整物理链还由 package 中的包装器和运行时绑定组成，不能只复制一个 physics.py 就视为复现当前系统。以评测 plan.json 的 source、runtime、framework、scene 和 checkpoint 哈希为准。')
h('冻结主模型与正式评测目录')
code('E/jobs/M0-frozen-current-v213-final_test-H10/plan.json\nE/jobs/M0-frozen-current-v213-final_test-H10/checkpoint.pt')
p('v213 包含按需细化和受限图缓存等执行优化。当前冻结主模型是 520 步版本；目录中的 H10 是历史任务标识，实际 H、K、I 和精度应读取 plan 及逐次规划记录。正式成功率必须来自完整试验队列和统一终止规则。')
h('训练与 QAT 代码  双 A100 二号')
code('T/rigid-position600-v182/train_full_joint.py\nT/rigid-position600-v182/PROTOCOL.json\nT/rigid-position600-v182/runs\nT/rigid-position600-v182/exports\nT/full-task-fixed10-matched-v1/entry/training_recipe.py\nT/fixed10-grasp-repaired-v2\nT/continuation600-v175/qat-fit/contact-checkpoint.pt\nT/continuation600-v175/qat-fit/ordinary-checkpoint.pt')
h('数据入口')
code('AIMAX：R/full-task-60substep-cohort-v3-io-recovery\nA100：T/full-task-fixed10-matched-v1/dataset\n当前训练数据绑定：T/rigid-position600-v182/PROTOCOL.json')
p('保留固定 10 条数据的任务约束。不同轮次存在重建标签和修复版本，接手时应从训练协议与 dataset manifest 反查实际数据绑定，不能把旧 dataset 目录默认当成当前配方的最终数据源。')

page('主要服务器用途与连接')
h('AIMAX 4090  仿真与主模型评测')
p('用途：Isaac 仿真、相机与场景验证、数据采集、完整闭环正式评测。项目根目录为 /opt/data/private/qawm_assembly/。本次通过既有校外转发成功连接 219.223.181.7 的 25118 端口。2026 年 11 月 4 日 nvidia-smi 报告显存 24564 MiB；用户历史清单称 48GB，实际运行应以当前设备查询为准。')
code('ssh qawm-task2-4090\nssh -i "$HOME\.ssh\soa_machinelearning" -p 25118 root@219.223.181.7')
p('校外直连不可达时，可经信延电脑跳转。历史记录中还有 25821 端口；当前开发绑定使用 25118，不能直接套用旧端口。')
code('ssh -i "$HOME\.ssh\soa_machinelearning" -J rae@100.103.192.125 -p 25118 root@219.223.181.7')
h('傲飞双 A100 二号  QAWM 训练与推理')
p('用途：完整主模型、A1 A2 A3 消融训练，普通与接触感知 QAT。根目录 /opt/qawm-contact/；训练 Python 为 /opt/qawm-contact/envs/train/bin/python。本次经现有转发成功连接校内地址。')
code('校内\nssh -i "$HOME\.ssh\soa_machinelearning" -p 50791 root@10.103.9.37\n本机已配置别名\nssh machinelearning-a100\n校外显式目标\nssh -i "$HOME\.ssh\soa_machinelearning" root@100.90.72.15')
p('本机别名使用 soa-machinelearning-a100.tailaf60d3.ts.net 和 root 用户。用户早先提供的校外写法为 ssh soa-machinelearning-a100@100.90.72.15；这是不同 SSH 用户名，本次未单独验证。优先采用本机已有配置，接手电脑需有自己的密钥和 Tailscale 网络权限。')
h('英博云 24GB  独立部署验证与存储')
p('用途：QAWM 独立仿真与部署验证、SOA 仿真和存储及其他共享工作；目前 v215 配置效用采集使用这台 RTX 4090 D。本次 SSH 直连成功。')
code('ssh -i "$HOME\.ssh\id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com')
p('本机别名 A100 实际指向这台英博云机器，并不代表双 A100。/opt/data/private/qawm_assembly 是 /root/blockdata/qawm-contact-task2 的链接。当前第 7 个试验因 /tmp 所在文件系统空间不足停止，接手先检查空间和保留中的试验产物。')

page('其他服务器和校外跳板')
h('傲飞双 A100 一号  SOA 训练与推理')
p('该机器由用户分配给 SOA 训练与推理，不是当前 QAWM 主训练实例。本次未登录核验。')
code('校内\nssh -i "$HOME\.ssh\soa_product" -p 63645 root@10.103.9.40\n本机已配置别名\nssh product-a100\n校外显式目标\nssh -i "$HOME\.ssh\soa_product" root@100.127.55.78')
p('本机别名使用 soa-product-a100.tailaf60d3.ts.net 和 root 用户。用户历史提供写法 ssh soa-product-a100@100.127.55.78 也保留为连接线索，其用户名与当前别名不同，需按实际 SSH 或 Tailscale 认证配置确认。')
h('信延电脑  GEAR 与校内跳板')
code('校内：ssh rae@192.168.10.104\n校外：ssh rae@100.103.192.125')
p('SSH 端口为 22。当前本机的 OFF_CAMPUS_ROUTES_V170.json 记录经这台电脑的临时转发，分别转发 A100 二号与 AIMAX。127.0.0.1 上的临时端口只对建立转发的这台 Windows 电脑有效，并有到期时间，不应当作固定服务器地址。')
h('勇祥电脑  微型装配与备用跳板')
code('校内：ssh xiang@192.168.10.108\n校外：ssh xiang@100.97.232.16')
p('SSH 端口为 22。本次未单独登录。校外访问校内目标时可以将跳板替换为这台电脑，是否可达取决于该电脑与目标服务器间的路由和账号权限。')
h('Windows 使用说明')
p('以上命令可在 PowerShell 中执行。Tailscale 需要登录到可访问上述设备的网络，目标电脑需要在线。用户名、私钥和端口分别属于不同连接层；ProxyJump 的跳板认证可能仍需要单独配置。')
code('A100 二号经信延跳板\nssh -i "$HOME\.ssh\soa_machinelearning" -J rae@100.103.192.125 -p 50791 root@10.103.9.37')
p('交接包不包含密码、私钥或认证令牌。密钥路径仅表示当前电脑上的位置；新同学应使用获授权的个人密钥或由管理员配置的账号。不要把聊天中出现过的密码写入项目仓库。')

page('运行状态和接手操作')
h('当前版本关系')
p('完整模型冻结检查点 SHA256：')
code('e7cf453c8c478422b209a03980f067874726da18105f4a13ad90217a110ec6f8')
p('v215 contact178.pt SHA256：')
code('1ba405c4b96e48d84395c785d082aaf7d667765e10cdd27b1bede5e08295bdc7')
p('上述两者不能作为“同一教师、同一训练预算”的量化对照直接比较。v215 的 QAT 导出与自适应分配开发在独立目录中运行，没有替换 v213 的既有正式评测包。')
h('预算分配器远端工作目录')
code(E+'/learned-budget-v215')
p('核查时间为 2026 年 11 月 4 日 20 时 27 分。PROGRESS.json 记录完成 6／48 个配置试验，utility.pt 和 READY.json 均不存在。owner-r3.log 的最后错误是第 7 个试验启动失败；该试验尚未提交 result.json。')
code('失败配置：2026112101-p0-W8A8-H5-K8\n日志：trials/2026112101-p0-W8A8-H5-K8.log\n错误：OSError 28  No space left on device\n位置：/tmp/qawm-formal-independent-evaluation')
h('先看日志 再恢复任务')
code('登录英博云后\nD="'+E+'/learned-budget-v215"\ncat "$D/PROGRESS.json"\ntail -n 40 "$D/owner-r3.log"\ndf -h / /tmp /root/blockdata')
p('下一步先定位空间占用，保留已完成试验、原始失败记录和正式评测数据；仅处理已确认可再生的运行缓存。修复后核对失败目录，按相同配置恢复采集。不要将启动失败改写成任务成功或直接丢弃失败证据。')
p('48 个试验设计为 12 个配置、2 个起点窗口、2 个开发 seed。计划流程为配置采集 → fit_utility.py 拟合 → utility.pt → replay_adaptive.py 实际规划验证。两组 seed 属开发划分，配置回放不能替代独立正式成功率评测。')
h('统一评测与训练边界')
p('Task2 采用最多 300 个控制步；达到公开观察下的放置与撤离条件后进行固定 1 秒稳定观察，再评分并结束。位置门槛按当前已接受的 10 µm 条件执行。600 Hz 物理仿真对应每个 0.1 秒控制间隔 60 个物理步。')
p('主模型和 QAT 训练此前按用户要求暂停，以冻结权重进行评测；接手文档本身不授权恢复这些训练。v215 效用数据采集属于后续明确授权的新开发工作。所有模型比较应保持任务条件、成功判据和数据访问条件一致。')

def synthetic_page(title,stem,description):
    page(title)
    p('本页所有数值均为人工设定的合成示意，不是实验测量、预测值或 CVPR 录用门槛。',True)
    pic(SYN/(stem+'.png'), width=5.5 if stem.endswith('04_budget') else 7.05)
    p(description)

synthetic_page('模拟数据一 任务成功率','SYNTHETIC_ONLY_01_task_results',
 '图中的 Strong RGB policy 和 Visual world model 是泛指的假想参照，不代表任何已发表模型的实测值。各组假设观察、训练或适配数据、初始条件、终止规则和硬件一致。')
table(['方法','Task1 插装','Task2 常规黏附','Task2 持续黏附'],
 [[name,*vals] for name,vals in data['main']['methods'].items()],[2.75,1.35,1.45,1.5])
p('全部单位为百分比。QAWM adaptive 的三个值依次为 90、87、81。普通任务接近假想强参照，复杂黏附条件下体现更大收益；这种模式只是实验设计讨论的例子。')
code('原始数据键：main.methods\n图片：synthetic/SYNTHETIC_ONLY_01_task_results.png\n矢量图：synthetic/SYNTHETIC_ONLY_01_task_results.svg')

synthetic_page('模拟数据二 结构消融','SYNTHETIC_ONLY_02_ablation',
 '本组假设训练配方、数据和搜索预算一致。M0 是固定预算 FP32 参考，其常规成功率 88%；与上一页自适应版本 87% 的定义不同。')
v=data['ablation']
table(['变体','常规成功率 %','持续黏附成功率 %','H10 位置误差 µm'],
 [[v['methods'][i].replace('\n',' '),v['nominal_success'][i],v['persistent_success'][i],v['H10_position_error_um'][i]] for i in range(4)],
 [2.6,1.4,1.6,1.45])
p('模拟图将成功率下降与多步位置预测误差增加配对，用于展示怎样组织归因证据。A1 图中的 No history 是简写；真实代码仍保留共同的几何与速度跟踪。')
code('原始数据键：ablation\n图片：synthetic/SYNTHETIC_ONLY_02_ablation.png\n矢量图：synthetic/SYNTHETIC_ONLY_02_ablation.svg')

synthetic_page('模拟数据三 量化感知训练','SYNTHETIC_ONLY_03_QAT',
 '本组假设 Task2 常规黏附条件，固定 H 为 5、K 为 16、I 为 1，使用相同教师和数据。排序反转比较使用共同候选序列并排除近似同分对；这里没有实际生成候选评分或统计样本。')
v=data['qat']
table(['配置','成功率 %','排序反转率 %','相对总耗时'],
 [[v['methods'][i].replace('\n',' '),v['success'][i],v['ranking_reversals_percent'][i],v['relative_latency'][i]] for i in range(5)],
 [2.8,1.3,1.55,1.4])
p('耗时以 FP32 的 1.00 为基准，0.87 表示假设降低 13%，并不表示 0.87 毫秒。所有 INT8 方法采用相同假设耗时，用于隔离 QAT 训练目标对质量的作用。当前真实系统仍为较慢规划，不能据此声称实时性。')
code('原始数据键：qat\n图片：synthetic/SYNTHETIC_ONLY_03_QAT.png\n矢量图：synthetic/SYNTHETIC_ONLY_03_QAT.svg')

synthetic_page('模拟数据四 自适应预算分配','SYNTHETIC_ONLY_04_budget',
 '本组假设 Task2 常规条件，所有配置使用相同模型导出与可选配置库。以下数值并非当前效用网络的输出。')
v=data['allocation']
table(['策略','成功率 %','相对总耗时'],
 [[v['methods'][i],v['success'][i],v['relative_total_latency'][i]] for i in range(5)],
 [3.65,1.7,1.7],font=9)
table(['耗时组成','固定高预算','学习式分配'],
 [[v['breakdown']['components'][i],v['breakdown']['Fixed high'][i],v['breakdown']['Learned allocator'][i]] for i in range(5)]+[['合计',1.00,.54]],
 [3.65,1.7,1.7],font=9)
p('0.54 是 0.07、0.35、0.075、0.005 和 0.04 的和，相对 1.00 假设节省 46%。主要节省来自减少物理预测工作量，不能将整段收益归给 INT8。')
code('原始数据键：allocation\n图片：synthetic/SYNTHETIC_ONLY_04_budget.png')

page('交接包内容与使用方式')
p('交接包将论文快照、开发证据和合成示意分别保存。原始项目文件仍位于本文列出的工作目录；交接包中的副本只代表本次交接时点。')
table(['文件或目录','内容'],[
 ('QAWM_Contact_Project_Handoff.docx','本文，含架构、服务器与全部模拟数值和图。'),
 ('paths.json','论文、源码、训练入口、评测工作目录的绝对路径及主要哈希。'),
 ('connection_commands.txt','按服务器分类的 PowerShell SSH 命令，不含密码或私钥。'),
 ('paper_snapshot','最新现存 main.pdf、supplementary.pdf 和论文 Figure2 副本。'),
 ('synthetic','四张 PNG、四张 SVG、全部原始 JSON 数据、绘图脚本和模拟声明。'),
 ('implementation_v215','QAT 导出与学习式分配器的代码和关键验证记录快照，不含模型权重。'),
 ('evidence','本次服务器路径核查和远端效用采集状态。'),
 ('MANIFEST.json','交接包文件的大小与 SHA256，便于后续校验。')],[2.3,4.75])
h('模拟图复现')
p('synthetic/render_synthetic.py 读取脚本内的人工设定，输出同名 JSON、PNG 和 SVG；需要 Python、NumPy 和 Matplotlib。Word 表格与图来自同一份输入 JSON。')
code('python synthetic/render_synthetic.py')
p('脚本没有读取真实实验 CSV，也没有修改论文 figures 或实验账本。模拟原始值没有采样量、随机种子、误差条或置信区间，因此不能为这些数字补写显著性结论。')
h('接手阅读顺序')
p('先读本文的模型和状态说明，再打开 main.pdf 与 Figure2；代码从冻结评测的 plan.json 进入，以其哈希定位完整实现；量化与分配的新工作从 implementation_v215 和英博云 learned-budget-v215 目录进入。复现实验时先固定权重、数据和配置，再采集评测结果。')
p('当前最直接的待办是恢复英博云效用采集的运行空间、确认配置间真实回报是否具有可学习差异，再完成效用拟合与自适应规划验证。后续正式 QAT 对比还需对齐教师和训练预算，并另行完成独立闭环评测。')

exec((D/'video_appendix_builder.txt').read_text(encoding='utf-8'))
from v225_handoff import add_section
add_section(doc, D)
from v226_handoff import add_section as add_eval_section
add_eval_section(doc)
from paired_handoff import add_section as add_paired_section
add_paired_section(doc, D)
from archive_handoff import add_section as add_archive_section
add_archive_section(doc, D)
from fixture_handoff import add_section as add_fixture_section
add_fixture_section(doc, D)
from visual_evidence_handoff import add_section as add_visual_evidence_section
add_visual_evidence_section(doc, D)
from training_compat_handoff import add_section as add_training_compat_section
add_training_compat_section(doc, D)
from unified_compat_handoff import add_section as add_unified_compat_section
add_unified_compat_section(doc, D)
from episode_linkage_handoff import add_section as add_episode_linkage_section
add_episode_linkage_section(doc, D)
from executable_bindings_handoff import add_section as add_executable_bindings_section
add_executable_bindings_section(doc,D)
from generation_chain_handoff import add_section as add_generation_chain_section
add_generation_chain_section(doc,D)
from recovery_handoff import add_section as add_recovery_section
add_recovery_section(doc,D)
from ablation_single_handoff import add_section as add_ablation_single_section
add_ablation_single_section(doc,D)
from budget_grid_handoff import add_section as add_budget_grid_section
add_budget_grid_section(doc,D)
from results_update_handoff import add_section as add_results_update_section
add_results_update_section(doc,D)
from supplement_v13_handoff import add_section as add_supplement_v13_section
add_supplement_v13_section(doc,D)

out=D/'QAWM_Contact_Project_Handoff.docx'
doc.save(out)
for name in ('synthetic','paper_snapshot','implementation_v215','evidence'):(D/name).mkdir(exist_ok=True)
for pth in SYN.iterdir():
    if pth.is_file():shutil.copy2(pth,D/'synthetic'/pth.name)
for name in ('main.pdf','supplementary.pdf'):shutil.copy2(P/name,D/'paper_snapshot'/name)
shutil.copy2(P/'figures/Figure2_architecture_quant_budget_v8_open_panels.png',D/'paper_snapshot/Figure2_architecture_quant_budget_v8_open_panels.png')
for pth in (L/'learned-budget-v215').iterdir():
    if pth.is_file() and pth.suffix in ('.py','.json','.jsonl') and not pth.name.endswith('_inspect.py'):
        shutil.copy2(pth,D/'implementation_v215'/pth.name)
for name in ('qawm-handoff-evidence-20261104.json','qawm-handoff-server-check-20261104.json'):
    shutil.copy2(W/'outputs'/name,D/'evidence'/name)
paths={'local_workspace':str(W),'local_paper':str(P),'main_pdf':str(P/'main.pdf'),
       'supplementary_pdf':str(P/'supplementary.pdf'),'main_tex':str(P/'main.tex'),
       'local_development':str(L),'local_QAT_allocator':str(L/'learned-budget-v215'),
       'local_handoff':str(D),'remote_round11':R,'remote_evaluation':E,'A100_training_root':T,
       'main_training_entry':T+'/rigid-position600-v182/train_full_joint.py',
       'training_protocol':T+'/rigid-position600-v182/PROTOCOL.json',
       'formal_job':E+'/jobs/M0-frozen-current-v213-final_test-H10',
       'QAT_allocator_remote':E+'/learned-budget-v215',
       'QAT_contact_source':T+'/continuation600-v175/qat-fit/contact-checkpoint.pt',
       'fixed10_data_initial_entry':T+'/full-task-fixed10-matched-v1/dataset',
       'actual_dataset_binding':'Read current PROTOCOL.json and associated dataset manifests',
       'runtime_bindings':{k:plan[k] for k in ('checkpoint','model_source','framework','runtime','planner','native_scene','native_bridge')}}
paths['synthetic_test_package_v2'] = dict(local=str(D/'results_archive_v2'),server='ssh-cn-huabei1.ebcloud.com:32914',
    remote='/root/blockdata/qawm-paper-results/synthetic-v2-20261106',origin='synthetic',
    paper_metric_source='original aggregates only; full_records are separate format tests',guide='TEST_PACKAGE_GUIDE_zh.txt')
paths['visual_evidence_v3'] = dict(local=str(D/'visual_evidence_v3'),remote='/root/blockdata/qawm-paper-results/visual-evidence-v3-20261106',
    registry='PAPER_ASSET_REGISTRY.json',compatibility_scope='v225 belief and m0 JSON layouts only',full_experimental_equivalence=False)
paths['synthetic_results_archive'] = dict(local=str(D/'results_archive_v1'),
    server='ssh-cn-huabei1.ebcloud.com:32914',remote='/root/blockdata/qawm-paper-results/synthetic-v1-20261106',
    origin='synthetic',validation='python3 scripts/validate.py',recompute='python3 scripts/recompute.py',
    missing='reports/missing_real_records.json',specification='specifications/recording_contract.json')
(D/'paths.json').write_text(json.dumps(paths,ensure_ascii=False,indent=2),encoding='utf-8')
from training_compat_handoff import update_paths as update_training_paths
update_training_paths(D)
from unified_compat_handoff import update_paths as update_unified_paths
update_unified_paths(D)
from episode_linkage_handoff import update_paths as update_episode_paths
update_episode_paths(D)
from executable_bindings_handoff import update_paths as update_executable_paths
update_executable_paths(D)
from generation_chain_handoff import update_paths as update_generation_paths
update_generation_paths(D)
from recovery_handoff import update_paths as update_recovery_paths
update_recovery_paths(D)
from ablation_single_handoff import update_paths as update_ablation_single_paths
update_ablation_single_paths(D)
from budget_grid_handoff import update_paths as update_budget_grid_paths
update_budget_grid_paths(D)
from results_update_handoff import update_paths as update_results_update_paths
update_results_update_paths(D)
from supplement_v13_handoff import update_paths as update_supplement_v13_paths
update_supplement_v13_paths(D)
commands='''QAWM connection commands  2026-11-04
No passwords or private keys included. Aliases require the existing local SSH config.

AIMAX active endpoint
ssh -i "$HOME\\.ssh\\soa_machinelearning" -p 25118 root@219.223.181.7
ssh -i "$HOME\\.ssh\\soa_machinelearning" -J rae@100.103.192.125 -p 25118 root@219.223.181.7

QAWM dual A100 machine 2
ssh -i "$HOME\\.ssh\\soa_machinelearning" -p 50791 root@10.103.9.37
ssh machinelearning-a100
ssh -i "$HOME\\.ssh\\soa_machinelearning" root@100.90.72.15

EBCloud RTX 4090 D
ssh -i "$HOME\\.ssh\\id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com

SOA dual A100 machine 1
ssh -i "$HOME\\.ssh\\soa_product" -p 63645 root@10.103.9.40
ssh product-a100
ssh -i "$HOME\\.ssh\\soa_product" root@100.127.55.78

Campus relay Xinyan
ssh rae@100.103.192.125
ssh rae@192.168.10.104

Campus relay Yongxiang
ssh xiang@100.97.232.16
ssh xiang@192.168.10.108
'''
(D/'connection_commands.txt').write_text(commands,encoding='utf-8')
print(out)
print('Document and separate paper, code, synthetic-data snapshots created.')
