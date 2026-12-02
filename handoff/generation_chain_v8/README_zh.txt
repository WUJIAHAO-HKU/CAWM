QAWM 合成闭环生成链 v8

用途
从已有 v7 测试权重启动新的闭环演示，保存真实发生的组件调用、候选预测、动作执行和最终评分。所有新回合的 data_origin 均为 synthetic_closed_loop_execution，formal_result=false。没有输入目标成功率，没有按旧图表的百分比安排成功或失败。

服务器
SSH：ssh -i "$HOME/.ssh/id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com
代码：/root/blockdata/qawm-paper-results/generation-chain-v8-20261106
完整回合：/root/qawm-synthetic-generation-v8-20261106
数据采用独立的 /root 路径，因为 /root/blockdata 存储接近容量上限。
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
依赖：同级 executable-bindings-v7-20261106、episode-linkage-v6-20261106 以及 v7 SOURCE_BINDINGS.json 所列原生模型代码。
本地副本：交接目录 generation_chain_v8/runs。scripts 位于 generation_chain_v8 根目录。

执行范围
原生网络对象和权重通过原加载器恢复。运行 CNN、后验 GRU、接触图、想象 GRU、节点/边转移、残差与奖励头；QAT 使用原生 QATExecutor，预算分配使用学习式 UtilityRegressor/select。没有修改生产源文件。
控制器是本包 synthetic_policy.py：已知阶段目标生成候选，显式合成任务代价与 0.05 倍原生奖励头输出评分，softmax 加权候选序列后执行首动作。阶段目标仍由合成任务状态机提供。
几何和接触状态来自合成状态传感器，RGB 为两个投影方向的示意渲染。没有运行原生 RGB 三角化、完整物理接触求解器或 Isaac。转移使用 v6 准静态代理，并在预测中加入有界网络残差。该代理不是力–距离积分的范德华模型。
因此本包检验组件到闭环轨迹的可执行生成关系，不将此状态机的成功解释为正式完整模型的学习效果。训练记录沿用 v7 中实际执行的测试更新；本轮只做冻结权重推理。

评测覆盖和实际结果
8 配置：M0_fp32、A1_fp32（无历史携带）、A2_fp32（pooled relation）、A3_fp32（无残差）、contact_fp16、ordinary_int8、contact_int8、adaptive_contact。
每配置 6 回合：nominal、persistent、heldout_attraction、heldout_friction、pair_free、pair_sticky。前四个是完整抓放，后两个是配对释放子任务，统计分母分开。
共 48 回合、1,694 个控制步、1,214 次规划。32/32 完整抓放和 16/16 配对释放通过合成评分。每配置分别为 4/4、2/2。
全部配置成功，故该小型演示未测出消融或 QAT 成功率差异。每条件只有一个共享初始实例；没有将这些计数作为正式泛化率。
学习分配器在全部 150 次选择中均选 W8A8/H10/K16/I1，原生 W8A8 路径执行 55,500 次计数算子调用。网络确实参与选择，但本批没有发生配置切换，不据此声称切换收益或加速比。
heldout_attraction 的执行环境强度为 1.6、预测强度固定 1；heldout_friction 的执行摩擦为 0.85、预测摩擦固定 0.5。它们是相对预测先验的扰动条件，不是从任务训练集中严格划分的未知条件。
配对场景的接触状态直接提供给网络和代理转移；不能以配对成功证明视觉历史辨识隐含接触的能力。

逐回合文件
manifest.json：起始状态、任务、环境参数、模型/分配器/源代码哈希、数值模式、评分协议。
events.jsonl：追加式 SHA256 链，含 run_created、loaded_model、public_observation、posterior_belief、world_model_rollout、policy_decision、environment_transition、endpoint_scoring、run_end。
payload-*.npz：无损张量，含 dtype、shape、逐数组 SHA256；RGB、GRU/图特征、候选动作、预测状态、奖励、事件概率、残差、评分、权重、执行序列均可恢复。
trajectory.npz：完整执行 state/action/phase/time_s。state 单位为 µm，依次为物体 xyz、夹爪中心 xyz、开度、抓持、黏附、接触片比例、支撑、累计剪切量。action 是五维归一化指令。
result.json：终止原因、全部执行步数、稳定观察判据、是否曾抓取/抬升、最终误差和成功值。所有完成回合均进入分母。
CHAIN_VALIDATION.json：哈希链、父事件关系、动作一致性和权重冻结检查。
没有把准静态代理状态解释为逐物理步力或六自由度刚体轨迹；这些量不由该代理产生。

复算和回放
在服务器代码目录：
PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
DATA=/root/qawm-synthetic-generation-v8-20261106
$PY audit_generation.py "$DATA"
$PY replay_neural.py "$DATA"

audit_generation.py 全量核对 48 回合、36,966 个数组，逐步重算候选生成、代理预测、分数、softmax、执行首动作、环境后继、轨迹及终点评分；输出 RECOMPUTED_RESULTS.json 与 GENERATION_BINDINGS.json。
replay_neural.py 重新加载所有 8 配置并回放 15 个代表性完整回合，覆盖 556 次观察、406 次规划和全部 adaptive 条件。NEURAL_REPLAY.json 记录最大绝对差为 0；包含学习分配器效用和选择、QAT 调用计数的比对。
本地无 Torch 的复算方式：
python audit_generation.py runs --engine ../episode_linkage_v6/engine.py
新建另一批合成回合（使用新的输出目录，保留旧回合）：
$PY run_synthetic.py --root /root/qawm-synthetic-generation-v8-another-attempt

与旧论文图表的关系
v6 的 3,980 个回合按旧模拟汇总值构造；v7 是其后的独立数值组件测试；v8 则是从 v7 权重实际运行的新合成闭环。v8 没有倒填为 v6 的生成模型，也没有把旧 56 项汇总数字伪装成本轮重算结果。
新结果以 RECOMPUTED_RESULTS.json 为唯一汇总入口，GENERATION_BINDINGS.json 列出每个统计分母及模型→观测→候选→动作→后继→评分的链接。旧图表仍使用其原有合成数据源。本轮没有改写论文图表。

运行环境与跨平台校验
服务器 Python 3.11.15、NumPy 1.26.0、Torch 2.7.0+cu128。Windows 复算使用 NumPy 2.5.2。校验器显式保留原 NumPy 1 标量乘法提升规则，逐步转移允许的跨平台 float64 误差为 1e-9 µm，终点布尔判定必须一致；原始数组及动作哈希仍要求完全一致。LOCAL_REPLAY_VALIDATION.json 保存本地复算报告。
