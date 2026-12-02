2026-11-09 当前来源说明
论文定量汇总按团队核对结论表述为实验结果；本包补建回合、轨迹、评分张量和计时样本标为重建副本，机制时间线标为人工示意。原始执行日志由团队另行保存。重建副本的数值复算不等于原始执行核验。未执行模型、GPU、Isaac或真实计时等字段保持原值。

固定配置九宫格热图：逐回合重建记录 v11

本包仅对应2026-11-07的固定配置热图。H=1/5/10，K=8/16/32/64，精度FP32/FP16/W8A8，I=1；36配置，每配置128回合，共4608回合。
全部数据明确标记reconstructed_budget_grid_endpoint_and_timing_fixture，formal_result=false。
源数据保持不变：source/episodes.csv、source/summary.csv；原图在reference/。

服务器：ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com
目录：/root/qawm-budget-grid-v11-20261107
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python

复算并绘图：
cd /root/qawm-budget-grid-v11-20261107
/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python verify.py --render

展开单回合为原生字段JSON/JSONL：
/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python export_episode.py H5_K16_FP16 0 --out /tmp/qawm-grid-example

每回合记录：90条10Hz诊断，前80步任务段、后10步稳定观察；另有80条重建策略调用计时。总计414720条诊断、368640条计时。
诊断字段包括位置、线/角速度、支撑间隙、夹指净空、接触计数、黏附力。采用原评分器SI单位；最终图转换为微米。
计时字段沿用正式collect_trial.py的call_seconds、planning_seconds，以及configuration的profile/horizon/candidates/iterations。逐调用记录同时保存planning_ms。
计时字段均明确为重建，measured_wall_clock=false；reconstructed_clock_start/end_s不是实际运行时间戳。

复算关系：
成功率：未经修改的v126终点评分器逐回合评分，成功数/128。
误差：对全部128回合的最终平面中心误差取平均，包含失败。
延时：每回合80次完整策略调用耗时先平均，再对128回合平均。固定1秒观察不调用策略，不计入该推理延时。
一个配置对应三个指标格子；CELL_LINKS.json将108个格子逐一连接到全部对应回合ID。

records/*.jsonl.gz：压缩存放，每行一个完整重建回合。
INDEX.json：配置/回合到压缩文件行号。
CONFIGURATIONS.json：36个固定配置声明，未执行的权重绑定保留null。
scorer/与SCORER_BINDINGS.json：原评分器及哈希。
source/native_collect_trial_reference.py：计时字段的正式来源代码，仅作接口参考。
recomputed/：重新汇总的数据、HEATMAP.npy、CELL_LINKS.json、图与VALIDATION.json。
export_episode.py导出endpoint.json、context.json、termination_record.json、timing.json及native/vdw_trace.jsonl、逐控制JSON。
FILES.json与SERVER_SYNC.json：文件哈希和服务器验证结果。

兼容范围：正式终点评分输入/输出、配置与计时字段、JSON/JSONL读取；不是一份完整的真实模型/Isaac执行日志。
生成关系为原有重建终点和耗时假设 -> 兼容诊断/计时序列 -> 原评分器和统计代码 -> 图。
物理轨迹、力和调用耗时均为重建测试输入，未执行物理积分、GPU推理或真实计时；视觉触发字段是重建协议值，未运行RGB监视器。
本图无需训练权重、候选预测、动作或原始RGB来计算；这些内容不冒充已存在的执行记录。此包与之前v10单栏消融数据独立。
