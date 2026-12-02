可执行合成组件绑定 v7

本包把消融权重、QAT 内核和学习式分配器落实为实际可加载和执行的测试工件。
数据来源是 synthetic_component_execution；记录来自程序运行，不手写内核调用日志。
v6 的成功率与回合保持原生成来源，不追认本次新权重为旧回合的生成模型。

一 消融权重
ablations/M0.pt、A1.pt、A2.pt、A3.pt 是四份独立 checkpoint。
直接使用原 variants.build_variant 与 restore_variant，并核对源码和 runtime 哈希。
A1 的历史状态不影响 posterior；A2 使用 PooledRelationMLP；A3 删除残差模块。
每个变体从 v4 数值夹具的兼容权重开始，执行两次参数数值目标更新。
各 checkpoint、训练记录、更新计数与参数数量见 ABLATION_BINDINGS.json。
这是原生架构权重的数值测试，不是微装配任务训练或对应的消融成功率。

二 QAT 与原生内核
qat/ordinary.pt 和 contact.pt 保存两套原生可加载的量化权重。
在 v4 的两次更新基础上，每套新增两次真实 fake-quant 反向更新。
训练输入是合成算子输入；ordinary 使用输出蒸馏，contact 另加合成输出差分损失。
更新并未使用 Task2 接触监督或完整任务窗口。
使用原 qat_export.load_qat 和 QATExecutor 在 CUDA 上执行 FP16 与 W8A8。
整数路径是 int8×int8→int32 的 torch._int_mm，再按训练尺度还原。
*-kernel-calls.json 保存算子、设备、输入输出类型、形状及整数张量哈希。
*-probe-tensors.pt 保存每层输入、整数输出、fake-quant 输出和 FP16 输出。
*-layer-comparison.json 保存误差；verify_bindings.py 会用权重重新执行并核对张量。

三 学习式预算分配器
allocator/utility.pt 是原 UtilityRegressor 的训练权重，完成 300 次优化。
六种配置为 FP16/W8A8 × (H3,K8)、(H5,K16)、(H10,K16)，I=1。
384 个匹配试验来自 64 个状态；48 个状态用于拟合，16 个用于独立验证。
标签由实际执行的受限测试产生：原生 imagination/reward 子图预测候选评分，
所选动作进入 v6 合成状态转移，记录后继状态、回报及本次探针计时。
这些试验不是完整的原生视觉、物理求解和 MPC 闭环。
分配器用预测效用 argmax 选配置，不使用阶段规则进行在线选择。
decisions.json 记录权重哈希、六项效用、所选配置、实际内核调用、动作和后继状态。
生产 LearnedAllocator 要求原生仿真标签，因此原入口仍拒绝本包合成标签。
synthetic_allocator_loader.py 是明确命名的测试加载器，继承原选择方法，
不修改或绕过生产源码的标签检查。原生目录未作修改。

四 路径与操作
服务器：ssh-cn-huabei1.ebcloud.com:32914
目录：/root/blockdata/qawm-paper-results/executable-bindings-v7-20261106
PY=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
cd /root/blockdata/qawm-paper-results/executable-bindings-v7-20261106
$PY verify_bindings.py

重建本测试包（会覆盖 v7 自己的测试权重，使用短时 GPU 计算）
$PY run_bindings.py
$PY verify_bindings.py
$PY finalize.py

依赖
SOURCE_BINDINGS.json 绑定原模型、物理 runtime、framework、package 的路径及哈希。
同级 v4 提供数值初始化，v6 提供回合状态样例。sources 保存本次所用模块快照。
REPORT.json 是构建检查；REPLAY_VALIDATION.json 是独立重新加载后的回放检查。
FILES.json 校验文件；V6_COMPONENT_LINKS.json 给出配置到新测试绑定的关联。
该关联不改变 v6 的 native_task_evaluation_binding，也不修改论文既有图表数值。
