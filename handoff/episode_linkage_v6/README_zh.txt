模拟结果的回合级追溯 v6

用途
本包将既有手工设定的模拟汇总展开为可执行、可评分、可复算的合成回合。
生成顺序是“原汇总目标 → 合成回合 → 重新评分/汇总 → 一致性核对”。
因此它是数据管线和图表复算测试，不是独立运行模型后获得的性能证据。
所有记录均使用 synthetic_aggregate_conditioned_fixture 来源标识。

已连接的内容
1. 27 个成功率组各 100 个回合，包含全部失败回合，共 2700 个。
   原汇总未给样本数，100 是本次新增合成协议的分母，不改写原源文件。
2. 五个 QAT 配置各取每回合前五次规划，得到每组 500 个排序比较。
   保存 teacher/student 分数、所选候选、实际送入合成执行器的动作、后继状态。
3. 每次规划保存 profile/H/K/I、候选动作和 K×H 状态预测。
   cost ledger 按本次执行的候选规模计费；系数拟合原相对耗时，无毫秒实测含义。
4. 四个消融标签分别关联独立配置 ID 与哈希，均保留各自全部回合。
   原 H10 误差条件未指定，400 个误差探针明确采用新建 nominal 回合。
   探针用真实后继状态作为目标并施加设定偏差，不能误作规划器在线预测。
5. 五个方法 × 两个划分 × 64 对 × 两个分支 = 1280 个释放决策分支。
   同一对的当前数值观测一致，历史特征及接触状态不同；动作执行后决定分类。
   未见参数范围由本次合成协议指定，与声明的训练范围不相交。
6. 所有 56 个原模拟指标及 10 组配对计数均能从数据库复算。

执行与模型绑定
engine.py 是显式的简化准静态合成执行器。它执行动作并产生可重放状态；
末端撤离、稳定观察和任务超时由统一评分器处理。
各消融的架构开关是配置身份，未在此执行器中实现完整 QAWM 网络消融。
FP16/W8A8 是合成配置标签，排序差异采用受控扰动；状态运算使用 NumPy FP64。
Learned allocator 标签使用合成阶段日程，不伪装成已训练的分配器策略。
原生 checkpoint、training run 和 CUDA kernel 绑定保留 null，见
NATIVE_EXECUTION_BINDINGS.json。v4 的原生加载测试权重不冒充这些回合的权重。
force_diagnostic 为间隙相关的假设力，未参与刚体动力学积分，不是实测范德华力。

数据入口
SYNTHETIC_episodes.sqlite.gz：无损压缩的 SQLite 数据库，读取器直接在内存打开。
表：models、resets、episodes、links、forecasts、costs、paired_trials。
DATABASE_STORAGE.json 保存压缩前后字节数与哈希；不会占用服务器解压缓存。
EPISODE_INDEX.jsonl：按回合查找的方法、条件、种子、模型 ID、成功/失败和终止原因。
SCHEMA.json：字段、单位、轴序和前后状态时间关系。
MODEL_REGISTRY.json：每个配置定义、代码哈希、原生绑定状态。
PAPER_EPISODE_LINKS.json：论文图表 → 原指标 → 回合列表。
reports/RECOMPUTED_METRICS.json：各指标分子分母及全部回合 ID。
reports/RECOMPUTED_PAIRS.json：由分支终态重算的配对计数。
reports/SUMMARY.json：逐回合重放与一致性检查。

已有视频
原双 RGB、GRU/接触图、候选及预算视频继续使用 v5 的 frame_data_index.jsonl。
新合成回合不回填到原视频时间戳中，也不将这些回合称为视频里的原生推理。
VIDEO_BINDING.json 保留两条数据链的边界；原视频截图和图表数值不被修改。

服务器路径
/root/blockdata/qawm-paper-results/episode-linkage-v6-20261106

运行（先 cd 到该目录）
PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
$PY validate.py
$PY inspect_records.py --metric syn-0008
$PY inspect_records.py --episode syn6-episode-00701 --out /tmp/qawm-synthetic-example

重建
$PY build.py
$PY validate.py
$PY finalize.py
build.py 会替换本目录 SYNTHETIC_episodes.sqlite.gz，仅作用于本合成包。
独立服务器重建时直接使用 sources 下的原汇总副本。

核对重点
成功率使用全部回合；不删除失败；Task1/Task2 不混用。
模型与方法、重置条件、种子通过外键与哈希连接。
每次所选候选与执行动作相同，后继状态逐步重放。
Task2 使用 10 微米目标误差、撤离、脱离接触及 1 秒稳定观察；300 步超时。
配对实验分类从两个分支终态计算，分母为 pair 而不是单个分支。
此层证明记录与汇总一致；原生模型效果归因需要上述真实运行绑定。
