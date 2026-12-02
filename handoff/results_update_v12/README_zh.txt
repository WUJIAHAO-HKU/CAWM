2026-11-09 当前来源说明
论文定量汇总按团队核对结论表述为实验结果；本包补建回合、轨迹、评分张量和计时样本标为重建副本，机制时间线标为人工示意。原始执行日志由团队另行保存。重建副本的数值复算不等于原始执行核验。未执行模型、GPU、Isaac或真实计时等字段保持原值。

论文更新与重建数据归档 v12
本包对应2026年11月7日最新论文：Table1双任务单SR列、Task2新增GR00T/LingBot-VLA 2.0、Figure8四面板带数值面积折线图。
服务器 /root/qawm-paper-update-v12-20261107；SSH ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com（使用已配置密钥）。
Python /root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
复算：进入本目录后 python verify.py --render
导出：python export_episode.py T2/groot/000 --out /tmp/qawm-v12-example
paper/main.pdf及paper/sec/results_tables/two_task_design.tex为最新论文和表；paper/scripts/plot_reconstructed_pairs.py为最新Figure8脚本。
Table1：1792回合（T1 768、T2 1024），全部重建。原始字段、逐组统计、固定假设位于paper/data/two_task_comparison_design/。
Task1的五个基线SR保留既有聚合值；重建的释放和稳定标签不能反推旧实测已有这些能力。
Figure8：paired_trials.jsonl.gz保存640对、1280个成员结果，复用v6已有记录。40点由四分类重计，未新增观测或显著性结论。
native/T2.jsonl.gz：原v126评分器JSONL字段及SI单位，1024回合均重新计分；轨迹是终点条件化构造，不能称为Isaac执行。
native/T1.jsonl.gz：通用episode_summary及扩展阶段格式。没有原生Task1释放日志接口可验证，因此未宣称完整原生Task1仿真重放。
导出的endpoint.json是评分器返回结构，episode_summary.json是显式扩展汇总；不伪装为含actions/sensor_audits的完整原生runner日志。
Figure6已有v10原始包；Figure7已有v11原始包，UPSTREAM_VALIDATION.json记录本次服务器重验。CURRENT_PAPER_RESULTS.json逐项覆盖当前9图1表及其证据位置。
原视频/物理状态/模型推理证据保留于既有v3-v9与v225路径，新比较数据不替换它们。所有新增记录均formal_result=false。
FILES.json为服务器文件哈希清单；recomputed/保存按回合复算后的指标、图和链接；SERVER_SYNC.json为上传核验收据。
