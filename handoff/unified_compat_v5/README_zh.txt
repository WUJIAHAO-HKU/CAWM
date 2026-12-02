QAWM 论文数据与可视化统一格式核对 v5

核对入口
服务器：ssh-cn-huabei1.ebcloud.com，SSH 端口 32914，使用既有 id_rsa。
目录：/root/blockdata/qawm-paper-results/unified-compat-v5-20261106
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
运行：进入上述目录后，执行 $PY audit.py。
添加 --build 会重新生成本目录的合成兼容样例；原论文和原视频不改动。

当前覆盖
论文正文与附录的 10 图、11 表逐项登记；56 个模拟指标和 10 行配对计数由已有来源与校验器复算。
5 个 v225 视频已核对原生数据与文件哈希。frame_data_index.jsonl 给出 2331 个显示帧与 RGB、trace、belief、候选、QAT probe 和预算请求的对应关系。
3 个合成回合共 303 帧观测、300 条动作转移，转换成实际 PublicJointEpisodes 读取的 torch shard 与绑定 manifest。
H1/H5/H10 的窗口和三回合批处理通过实际 batch_windows。转换保留 synthetic 来源，未知视觉监督用 mask 表示。
3 回合共 303 行 belief、303 份候选预测、303 行预算记录，全部控制时刻都有导出。
6 个完整 QAWM QAT 数值探针含原始输入与输出张量，可复算热图和误差，字段匹配 v225 probe.json。
6 个历史合成训练标签共 3600 条日志导出为原标量曲线读取器能处理的格式，并逐条保持原 loss 和参数。
完整主模型和 QAT checkpoint 使用 v4 兼容包，保留其 27 项加载及恢复检查。

本次修正
1. 旧观测格式为 T,V,H,W,C，原训练器要求 T,V,C,H,W；已转换 RGB 轴序。
2. 原训练器要求 T-1 个动作和奖励，并要求 previous_action[t+1] 等于 actions[t]；已统一。
3. 原 v3 导出仅一个回合的七个候选时刻；已扩展为三回合全部 303 个时刻。
4. 旧转换器将微米位置误差放入 rms_px；现按双相机重投影计算像素误差。
5. 预算记录对齐原 MPPIBudget 字段并调用原 features；示例日程的来源字段保持原意。
6. 视频逐帧关联同时保留搜索用 schedule 和热图视频内部的预算算法，避免混用两个消费者的请求。
7. 六张数值图在原 Matplotlib 3.11.2 环境逐像素一致。服务器 Matplotlib 3.10.3 的数值文字一致，但边距可不同；环境和字体哈希已保存。

主要文件
CURRENT_PAPER.json：当前 LaTeX 输入文件哈希与全部图表标签。
PAPER_COVERAGE.json：每张图、每个表的来源文件与数据用途。
FORMAT_COVERAGE.json：按实际消费者列出的格式兼容范围。
native_dataset：dataset/labels/quality/events manifest 及压缩 torch shard。
OBSERVATION_MAPPING.json：字段映射、轴序、动作记忆和先验来源。
native_visual/<episode>：belief.jsonl、m0-*.json、budget.jsonl。
precision/probe-tensors.pt 与 probe.json：完整模型数值探针的原张量和统计。
training_log_exports：3600 条历史标量日志转换；原对象仍是其声明的 32 维数值模型。
video/VIDEO_COVERAGE.json：当前五个视频的帧数、帧率、路径和哈希。
video/frame_data_index.jsonl：逐帧对应关系，尚未出现的诊断记录标为 null。
video/QAT_SNAPSHOT_INDEX.json：原视频精度探针所用输入快照及权重来源。
reports/SUMMARY.json：413 项统一检查结果。
reports/figure_raster_comparison.json：服务器重绘数值检查与栅格差异。
LOCAL_RENDER_CHECK.json：原渲染环境六张图逐像素一致的记录。
FILES.json：本版本文件哈希。

格式边界
数据按其实际消费端对标：汇总用于论文绘图，观测 shard 用于数据读取，原生视频记录用于叠加显示，checkpoint 用于模型恢复。示意图保留设计和场景说明。
NativeEpisodeDataset 的采集策略准入检查未被改写；合成数据仍声明 synthetic_generator。实际联合训练读取器 PublicJointEpisodes 已完成加载检查。
完整仿真恢复、GPU RNG、各消融专用 checkpoint 和 CUDA INT8 执行不属于本次文件格式核对；具体执行范围列在 FORMAT_COVERAGE.json。
