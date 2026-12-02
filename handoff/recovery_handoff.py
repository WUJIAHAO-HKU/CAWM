from pathlib import Path
import json
from docx.shared import Pt
TITLE='训练快照与原生仿真恢复'
def add_section(doc,D):
    h=doc.add_heading(TITLE,1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('2026 年 11 月 6 日新增 v9 合成恢复包，补充逐步优化器快照、Isaac 原生状态和跨进程续跑验证。训练恢复与物理状态续跑逐值一致；RGB 重渲染仍有差异，单独保留未通过的图像误差检查。所有新增记录保留 synthetic 来源，formal=false。')
    doc.add_heading('每次训练更新都有可恢复快照',2)
    doc.add_paragraph('M0、A1、A2、A3、ordinary QAT、contact QAT 和学习式 allocator 共 7 个分支，各保存初始状态及两次更新后的状态：共 21 份 checkpoint、14 次新增更新。快照包括模型、AdamW moments 与参数组、计数与采样游标、随机数，以及适用的 CUDA RNG 和 GradScaler。常数学习率和空待累积梯度均显式记录。')
    doc.add_paragraph('重新启动解释器后，逐个恢复快照并执行下一次更新，模型、优化器、随机数、损失和适用的缩放器状态与不中断运行完全一致。模型与优化器采用原生 Torch 结构，恢复元数据由 v9 入口读取；原有推理导出保持独立。')
    doc.add_paragraph('本轮是新的合成数值训练段，优化器在段首初始化。旧曲线没有保存的历史 moments 不作倒填；新快照也不追认为此前任务训练的记录。QAT 运行两种 fake-quant 精度，分配器运行合成效用回归。')
    doc.add_heading('原生状态覆盖完整物理续跑',2)
    doc.add_paragraph('基准记录 4,662 个 120 Hz 场景步，保存 Isaac 原生机器人根状态、关节位置与速度、各刚体状态和方块根状态。外部接触求解器每个场景步积分 32,000 子步，保存全部 75 个状态量，包括摩擦历史、扭转、接触点、夹指弹性状态和脱黏事件。')
    doc.add_paragraph('第 0、1200、3000、3480 步保存完整快照，附控制进度、环境计数、随机数、相机、场景配置、单位及资产哈希。三个新 Isaac 进程共续跑 1,709 步；其中第 3000 步恢复后一直运行到脱黏、撤离和任务结束。恢复当刻及全部后续物理状态、针尖轨迹与接触输出逐值一致。')
    doc.add_heading('图像误差与验证范围',2)
    doc.add_paragraph('相机参数一致，RGB 重渲染的最大平均绝对差为 2.8393/255，部分图像未通过原定 2/255 门槛。报告保留 rgb_check_passed=false，不把物理续跑通过写成所有像素检查通过。渲染缓存没有序列化。')
    doc.add_paragraph('恢复验证针对最新视频实际使用的 v225 混合场景：Isaac 机器人和相机，加外部近场吸引与接触积分。它不等于任意 PhysX 动态场景内部缓存的完整导出。固定基座采用原 USD 重建并核对，避免将读回浮点位姿再次写入造成针尖漂移。')
    h=doc.add_heading('恢复包路径与复现入口',1);h.paragraph_format.page_break_before=True
    doc.add_paragraph('服务器为 EBCloud，沿用既有 SSH 连接。代码与完整状态位于 /root/qawm-recovery-v9-20261106；本地副本位于交接目录 recovery_v9。使用服务器已绑定的 Isaac SDK、v225 场景资产及 v7 模型源代码。')
    items=[('training','21 份快照与训练段报告；FRESH_TRAINING_REPLAY.json 记录独立进程的 14 次逐步恢复核对。'),
      ('baseline-r2','不中断基准；native_trace.npz、4 份 checkpoint、双 RGB 样图、根层 USD、资产绑定和 RESULT.json。'),
      ('restore-1200-r2 与 restore-3480-r2','分别恢复到接近抓取和切动阶段，各继续 24 步，保存即时与后续原生状态。'),
      ('restore-3000-r2','从放置前状态继续 1,661 步至完整任务结束，保存双 RGB 和全部后续状态。'),
      ('NATIVE_RECOVERY_VALIDATION.json','物理状态检查为 PASS_STATE_RESTORE；图像 MAE、PSNR 和未通过项单列。'),
      ('BACKEND_STATE_VALIDATION.json','完整接触状态恢复检查，以及清零摩擦/扭转历史的漏项对照。'),
      ('STATE_CONTRACT.json 与 FILES.json','字段、单位、75 维状态布局、适用范围及文件哈希；SERVER_SYNC.json 保存同步收据。')]
    for title,body in items:
        p=doc.add_paragraph();p.add_run(title+'。').bold=True;p.add_run(body)
    doc.add_heading('复核现有结果',2)
    for line in ['cd /root/qawm-recovery-v9-20261106','P=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python',
      '$P verify_recovery.py .','$P verify_backend_state.py','CUBLAS_WORKSPACE_CONFIG=:4096:8 $P replay_training_fresh.py']:
        p=doc.add_paragraph();p.paragraph_format.space_after=Pt(3);r=p.add_run(line);r.font.name='Consolas';r.font.size=Pt(8)
    doc.add_paragraph('新仿真续跑用 native_recovery.py 的 --restore 指向已存快照，并用 --output 指定新的目录。README_zh.txt 给出完整环境变量和命令。已有快照与原始回合不覆盖，原生生产代码不修改。')

def update_paths(D):
    p=D/'paths.json';x=json.loads(p.read_text(encoding='utf8'))
    x['recovery_v9']=dict(local=str(D/'recovery_v9'),server='ssh-cn-huabei1.ebcloud.com:32914',remote='/root/qawm-recovery-v9-20261106',
      origin='synthetic_training_execution / synthetic_native_isaac_recovery',checkpoints=21,new_training_updates=14,native_baseline_frames=4662,
      fresh_simulator_processes=3,continued_frames=1709,physics_status='PASS_STATE_RESTORE',rgb_check_passed=False,max_rgb_mae_255=2.8393033345540366,
      guide='README_zh.txt',contract='STATE_CONTRACT.json',formal_result=False,historical_optimizer_states_reconstructed=False)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':
    from docx import Document
    D=Path(__file__).resolve().parent;p=D/'QAWM_Contact_Project_Handoff.docx';doc=Document(p)
    if not any(x.text==TITLE for x in doc.paragraphs):add_section(doc,D)
    doc.save(p);update_paths(D)
