QAWM Contact 论文模拟结果归档

本包归档已明确给出的假设结果，提供与真实实验兼容的记录规范。
这里的 synthetic 是手工设定的数字示例，不是 Isaac 实际仿真测量。
它能够复算论文中的模拟图表，不能证明模型达到了对应的成功率。
不添加原始来源未给出的轨迹、网络张量、样本数、时延分布或训练更新。

一 服务器与目录
服务器：ssh -i "$HOME\.ssh\id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com
服务器目录：/root/blockdata/qawm-paper-results/synthetic-v1-20261106
本地目录：交接文档所在文件夹/results_archive_v1
PACKAGE.json 保存来源与适用范围；MANIFEST.json 保存不可变文件 SHA256。
不包含密码、私钥、模型权重；不修改运行中的训练或评测任务。

二 使用方法
登录服务器后执行：
  cd /root/blockdata/qawm-paper-results/synthetic-v1-20261106
  python3 scripts/validate.py
  python3 scripts/recompute.py
  python3 scripts/test_validation.py
前三项仅依赖 Python 标准库。输出 reports/validation.json 和 reproduced/summary.json。
  python3 scripts/validate.py --require-measured --report reports/validation_measured_gate.json
最后一个命令应返回非零退出码：这个包不能通过真实实验来源门槛。

复现图形需使用装有 numpy、matplotlib 的 Python：
  /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python scripts/reproduce_figures.py
该命令不启动 Isaac、不占 GPU；输出 reproduced/source_snapshot 下的四张原交接图和两张论文图。
系统未安装绘图库时应选已有环境，不改动训练环境。
各环境的字体可能不同，图像二进制哈希不要求重现一致；数值、类别和协议必须一致。
Windows 命令同理，建议 python -X utf8 scripts/validate.py。

三 数据组织
synthetic/aggregates/metrics.jsonl：56 个原始汇总数值；来源 JSON 路径逐条保存。
synthetic/pairs/counts.json：5 种方法 × 2 个未见条件，每行 64 对。
synthetic/pairs/illustrative_branch_outcomes.json：A/B 示意分支结局，不是实际分支轨迹。
synthetic/video_context：历史演示用预算日程，明确标为脚本日程，不进入论文成功率。
source_snapshot：两套原始 JSON、原图、绘图脚本、TeX 表格、论文 PDF 与协议快照。
specifications/figure_sources.json：图表与输入数据映射。
reports/missing_real_records.json：每类实验的缺项及补采要求。
measured/EXTERNAL_RECORD_INDEX.json：已有真实录像诊断与评测场景的外部索引；不纳入模拟汇总。

四 数值口径
主比较同时保存 Task1、Task2 nominal、Task2 persistent 示例。
其中 Task1 示例只用于原交接图；不替换论文中实测 Task1 基线。
Task2 主表的 adaptive 与 fixed FP32 full 是不同配置，87/81 与 88/82 不合并。
消融位置误差的工况未指定，继续标 unspecified，不自动标为 persistent。
QAT：nominal，H=5，K=16，I=1。排序反转示例排除近似并列，但原文未给阈值。
预算：nominal，耗时以 fixed high 总耗时为 1；不是毫秒，也不是实时性证明。
配对：每条件 64 对，分别统计双对、仅撤离对、仅切动对、双错。
完整模型共 91/128 对、213/256 个状态；不能将配对正确率当完整任务成功率。
没有给出分母的成功率保持 denominator=null；不推断为 100 或 128 次试验。
没有给出样本的误差或时延不生成方差、置信区间、统计显著性或逐时刻曲线。
所有模拟表格/图题在论文中继续明确标记；数字不会变成正式实测结果。

五 真实记录规范
specifications/recording_contract.json 定义 HDF5 字段、维度、坐标系与单位。
每 episode 保存 manifest.json、streams.h5、controls.jsonl、planning/*.h5、outcome.json。
RGB 为无损 fixed/wrist 双视角；工具和相机变换明确为 local-to-world。
位姿使用米及 xyzw 四元数；速度 m/s、rad/s，力 N，力矩 N m。
网络接触值默认称 score，未经校准不得标成可靠概率。
物理真值独立放 physics/，不得进入模型观测。
每轮规划分别保存 I/K/H 候选、预测、分项奖励、可行性、权重及返回序列。
预算发生变化时单独保存规划文件，不用伪造或复制的候选补足维度。
最高分样本与 MPPI 返回序列分别记录；记录请求动作、限幅命令和实际运动。
相机帧、控制记录和物理子步共享仿真时钟；墙钟耗时另记。
所有逐物理步记录应采用分块压缩与流式写入，避免内存堆积。
templates 仅含带 template_only 的空模板，不是 episode，不能计入任何统计。

真实记录检查（Python 需有 numpy、h5py、jsonschema）：
  python3 scripts/validate_episode.py /absolute/path/to/episode
检查字段、哈希、维度、时序、单位四元数、候选可行性及权重、终止记录一致性。
该结构检查不能替代原始场景重放、成功判据重算或物理真实性验证。
本次未提供对应的新真实 episode，所以不会声称已完成真实轨迹验证。

六 待补齐的实验材料
主模型和消融：独立 episode、实际双 RGB、状态、动作、接触信念、候选与结局。
QAT：实际训练更新、量化参数、相同输入精度探针、排序掩码、实际后端与耗时。
预算：训练出的分配器、各配置输出和真正执行的精度/H/K/I、分项耗时。
配对：真实 snapshot、接触记忆、匹配误差、四次动作分支与未见参数范围。
全部缺项见 reports/missing_real_records.json；这是模拟主张的缺项，不是服务器全部文件的不存在证明。

七 与已有视频的边界
/root/blockdata/qawm-video-v225 是脚本执行 + 真实渲染 + 离线模型诊断。
v225 最终目标中心误差约 28.76 um，不能算作 10 um 正式判据的成功 episode。
/root/blockdata/qawm-task2-vdw-eval-v226 是持续黏附场景与力学检查入口。
两者不是这些假设成功率对应的原始 episode，也不为其补造逐步记录。
vdW 有效参数未做材料力–距离实验标定；不能改写为定量复现真实材料黏附。

八 版本更新
修改源值应新建版本并记录原因，不覆盖本包哈希后谎称原始值未变。
真实结果进入 measured 新版本，由真实 episode 重新汇总，再修改论文。
reproduced/ 与 reports/validation* 是可再生输出；MANIFEST 排除它们。
