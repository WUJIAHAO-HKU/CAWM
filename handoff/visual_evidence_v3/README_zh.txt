论文图表与可视化来源核对 v3

核对范围
当前 main.tex 和 supplementary.tex 递归引用的 10 个图、11 个表，以及 v225 的四个视频文件。
所有图表均列入 PAPER_ASSET_REGISTRY.json，保留文件哈希、输入数据、代码与来源说明。
论文只增加外部来源索引 data/paper_visual_provenance_20261106.json，没有改动数值或图形。

不能合并的来源
1 手工模拟结果：56 个汇总数字、配对计数，支持论文明确标记的示例图表。
2 历史实测汇总：Task1 原报告与 CSV，支持历史图表；没有原逐回合数据的仍只称报告汇总。
3 录像与离线诊断：v225 脚本动作、真实渲染、离线模型预测、配对精度探针；不是完整模型控制的成功试验。
4 说明性插图：封面、架构和黏附示意，来源为设计、场景参数、提示词或参考帧；不是数据绘制的测量结果。
插图不需要伪造轨迹或力来“支撑”。其参数与用途单独记录。

本地镜像在交接文档旁 visual_evidence_v3。
服务器目录 /root/blockdata/qawm-paper-results/visual-evidence-v3-20261106。
实际 v225 大视频与原帧继续保留原路径，不复制为合成数据。
VIDEO_REGISTRY.json 记录各视频哈希、帧数、帧率及输入；remote_video_check.json 记录服务器检查结果。

复核命令
cd /root/blockdata/qawm-paper-results/visual-evidence-v3-20261106
PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
$PY scripts/validate_evidence.py
$PY scripts/reproduce_all_numeric_figures.py
生成副本仅写入 reproduced，不改正式论文和原始来源。
图 8 使用从原视频按确定帧号提取的无损 PNG，裁剪坐标、帧号及原视频哈希均已保存。
原合成图表的完整数值/LaTeX 核对仍由 synthetic-v2-20261106/scripts/validate.py 提供。

真实接口兼容性
EP=/root/blockdata/qawm-paper-results/synthetic-v2-20261106/synthetic/full_records/episodes/stable_release
$PY scripts/export_native_compatible.py "$EP"
输出 native_compatible_synthetic/belief.jsonl 与 m0-*.json。
该适配器读取现有合成 HDF5，按真实 v225 belief 和 m0 预测 JSON 的字段、类型及维度导出。
关键修正：规范 HDF5 使用 xyzw 四元数，而实际 m0 导出使用 wxyz，适配器显式换序并检查单位长度。
附加 synthetic 来源字段始终保留，原真实日志不被覆盖。
这些测试确认的是指定的可视化接口，不是完整训练/机器人运行的端到端兼容。

尚不能声称完全等价的部分
真实训练器的 checkpoint/优化器、机器人原始观测接口、CUDA 导出、场景恢复状态未被本包全部覆盖。
v2 训练记录是 32 维优化器样例，不能替代真实 QAWM 训练日志。
v2 力与轨迹是代理生成量，不能替代真实物理求解；关节状态未绑定实际机器人 FK。
原始模拟成功率缺少独立逐回合证据，新增示例不补造这些证据。
probe.json 保存误差图和统计；该数据足够重绘现有热图，但完整输出张量若未保存，不能反推。
本次保证所有展示项都有明确来源，不保证未记录的真实原始数据已经存在。
