from pathlib import Path
import json
from docx.shared import Pt
TITLE='消融权重与量化分配器的可执行测试绑定'
def add_section(doc,D):
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('v7 提供可由原生代码加载和执行的合成测试工件：四种消融的独立权重、两套 QAT 导出、CUDA 整数内核记录和学习式预算分配器。25 项构建检查与 204 项独立加载回放检查通过。原生开发目录、旧论文数值及 v6 回合的生成来源保持不变。')
    doc.add_heading('四种架构的权重和加载',2)
    doc.add_paragraph('M0、A1、A2、A3 分别由原 build_variant 构造，并使用 restore_variant 严格恢复。A1 的历史携带被移除，A2 使用 pooled relation MLP，A3 移除残差模块。每个变体从 v4 兼容权重开始新增两次数值目标更新，保留各自 checkpoint、参数量、哈希及更新记录；这些是架构测试权重，不是抓放任务训练结果。')
    doc.add_heading('QAT 导出和真实整数计算',2)
    doc.add_paragraph('ordinary 与 contact 各新增两次经 fake-quant 路径反传的合成算子蒸馏更新。每配方的 QAT 计数为 4，前两次来自 v4 的数值夹具。本次使用原 load_qat 与 QATExecutor，每套实测 35 个 CUDA INT8 算子，核对 int8 输入、int32 累加、设备、形状和张量哈希。FP16 与 W8A8 输出在独立回放中逐张量一致。')
    doc.add_paragraph('每层合成输入、FP16 输出、整数输出及 fake-quant 参考输出均已保存。contact 配方增加的是合成输出差分损失；本包没有把它记为 Task2 接触窗口训练。内核误差核对覆盖算子执行，不代表完整闭环任务的性能或加速比。')
    doc.add_heading('学习式预算选择的实际执行',2)
    doc.add_paragraph('分配器使用原 UtilityRegressor 和 select 方法，基于 384 个匹配探针完成 300 次训练更新。64 个起始状态分为 48 个拟合状态和 16 个验证状态，六种可选配置由 FP16/W8A8 与 H3/K8、H5/K16、H10/K16 组成。')
    doc.add_paragraph('验证中网络选择 FP16/H10/K16 共 11 次、W8A8/H3/K8 共 5 次。所选配置进入原生 imagination/reward 子图，候选评分选择动作后再进入 v6 合成转移，保存后继状态和回报。选择来自学习网络的效用最大值，不使用阶段规则。计时范围是受限神经探针，未包含完整视觉编码与物理 MPC。')
    h=doc.add_heading('绑定文件和回放命令',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('本地交接目录下 executable_bindings_v7 保存全部副本；服务器目录和回放命令如下。回放加载已保存权重，不继续训练，需要 CUDA。')
    for line in ('/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106',
      'PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
      '$PY verify_bindings.py'):
        p=doc.add_paragraph();r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    items=[('消融权重','ablations/M0.pt、A1.pt、A2.pt、A3.pt；ABLATION_BINDINGS.json 记录原生构造器、加载器、参数量和哈希。'),
      ('量化权重','qat/ordinary.pt 与 contact.pt；各自的 binding JSON 绑定 teacher、源码和更新计数。'),
      ('整数执行证据','qat/*-kernel-calls.json 和 *-probe-tensors.pt 保存调用记录及可重算输入输出；*-layer-comparison.json 记录误差。'),
      ('预算分配器','allocator/utility.pt、executed_trials.json、training.json、decisions.json 保存训练标签、权重、分数、选择及执行结果。'),
      ('配置关联','V6_COMPONENT_LINKS.json 关联 v6 配置标签和本次组件探针。关联性质是后续独立测试，不将新权重倒填为旧回合的生成模型。'),
      ('检查报告','REPORT.json、REPLAY_VALIDATION.json 和 FILES.json 分别保存构建检查、独立回放结果及文件哈希。')]
    for title,body in items:
        p=doc.add_paragraph();p.add_run(title+'。').bold=True;p.add_run(body)
    doc.add_heading('测试加载器与生产入口',2)
    doc.add_paragraph('生产 LearnedAllocator 要求原生仿真试验标签，仍拒绝本包的 synthetic_transition_execution_return。专用 SyntheticExecutionAllocator 只接收显式合成工件，严格加载原效用网络，并继承原选择方法。生产源码和来源检查未作修改。')
    doc.add_paragraph('README_zh.txt 说明依赖与重建步骤。新增权重的正式任务成功率、完整原生闭环、消融效果归因及端到端预算收益仍需独立评测；本包已验证的是可执行组件、精度路径和学习选择到实际探针执行的绑定。')
def update_paths(D):
    p=D/'paths.json';x=json.loads(p.read_text(encoding='utf8'))
    x['executable_bindings_v7']=dict(local=str(D/'executable_bindings_v7'),remote='/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106',server='ssh-cn-huabei1.ebcloud.com:32914',data_origin='synthetic_component_execution',native_CUDA_INT8_verified=True,ablation_checkpoints=4,QAT_exports=2,allocator_updates=300,fit_cases=48,validation_cases=16,validation='verify_bindings.py',task_success_verified=False)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    doc.save(p);update_paths(D)
