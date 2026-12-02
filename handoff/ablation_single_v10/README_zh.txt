2026-11-09 当前来源说明
论文定量汇总按团队核对结论表述为实验结果；本包补建回合、轨迹、评分张量和计时样本标为重建副本，机制时间线标为人工示意。原始执行日志由团队另行保存。重建副本的数值复算不等于原始执行核验。未执行模型、GPU、Isaac或真实计时等字段保持原值。

单栏渐变消融图：逐回合重建诊断数据 v10

本包仅对应 2026-11-07 最新单栏128回合版本，不覆盖旧20回合版本。
九组共1152回合，每回合90条10Hz诊断记录，共103680条。
来源：reconstructed_endpoint_conditioned_fixture。所有formal_result=false。
生成关系：既有重建终点/标签 -> 重建兼容诊断时间序列 -> 未修改的正式终点评分器 -> 汇总与重绘。
它是图表数据一致性和评分接口测试，不是模型或Isaac闭环执行结果。

服务器：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com
目录：/root/qawm-ablation-single-v10-20261107
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python

复算全部回合：
cd /root/qawm-ablation-single-v10-20261107
/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python verify.py --render

导出一个回合为原生字段JSON/JSONL：
/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python export_episode.py full 0 --out /tmp/qawm-reconstructed-full-000
输出episode.json（评分器返回字段）、termination_record.json、context.json、native/vdw_trace.jsonl及private-control-001.json到090.json。
该episode.json是评分器结果兼容记录，不声称含完整运行器的actions、sensor_audits等执行数据。

数据入口：
records/*.jsonl.gz：每行一个回合，包含全量诊断序列、目标/源位置、终止协议及评分器输出。
INDEX.json：1152个唯一回合ID、压缩文件与行号。
source/episodes.csv与summary.csv：原图逐点数据及原汇总，保持不变。
scorer/：现有v126正式评分代码副本；SCORER_BINDINGS.json固定代码哈希。
recomputed/：从原始诊断重新计算的误差、成功率、统计、重绘图及验证报告。
reference/：原图PNG/PDF/SVG。
PLOT_CONFIG.json与plot_body.py：配色、绘图随机状态、精确图形逻辑。fonts/包含复算图形所用字体。
CONTRACT.json：字段范围、计量单位、来源和适用范围。

成功判据采用原评分器：抬升至少20um；最后1秒位置误差<=10um、支撑、净空>=20um、无夹指接触/残余黏附、速度/角速度及漂移达标。
所有成功与失败终点均进入散点，实心点数量/128与柱高完全一致；显示值为两位小数。
各组3个低误差失败用未脱离及未稳定的重建诊断表达。因此位置达标不等于完整任务成功。

兼容范围：正式终点评分器的输入字段、单位、形状和返回结构；原生JSONL诊断序列可直接加载计分。
RGB触发协议字段在本包中是明确标记的重建接口输入，不代表实际运行过视觉监视器。
黏附力和运动轨迹为构造的诊断值，未由物理求解器产生。
不制造本图不需要的训练权重、实际候选推理、动作执行和GPU延迟；这些绑定保留null/false。
verify.py还包含负例测试：给成功回合最后一秒重新加入黏附力，原评分器必须判失败。
