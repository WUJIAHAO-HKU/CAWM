QAWM 训练侧原生格式兼容包 v4

用途：让合成测试记录直接对接当前 QAWM 模型恢复、训练断点恢复、QAT 导出和曲线读取接口。
全部记录保留 data_origin=synthetic。使用完整 1,098,888 参数模型和真实 AdamW 状态；数值更新目标是全参数测试函数。

服务器：ssh -i "$HOME\.ssh\id_rsa" -p 32914 root@ssh-cn-huabei1.ebcloud.com
目录：/root/blockdata/qawm-paper-results/training-compat-v4-20261106
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python

服务器验证命令（不修改 checkpoint）：
cd /root/blockdata/qawm-paper-results/training-compat-v4-20261106
/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python verify_training.py

重新生成测试样例：在上面的命令末尾添加 --build。只覆盖本 v4 目录的合成样例。
Windows 发起验证：使用本机已有的 SSH key 执行 python remote_io.py run。

目录说明
float/checkpoint.pt：原生完整模型 state_dict、AdamW 两组状态、阶段计数、采样 RNG、torch RNG、数据顺序与游标、未提交梯度。
float/training.jsonl、protocol.json、status.json：主模型日志、配方、状态，区分已提交更新和梯度累积。
qat/paired-resume.pt：ordinary/contact 两配方模型、优化器、未提交梯度、组件游标、共享候选、loss scale、各精度计数、随机数状态。
qat/ordinary-checkpoint.pt 与 contact-checkpoint.pt：可由原 qat_export.load_qat 加载的导出权重。
qat/*-binding.json：checkpoint 哈希、profile 源码哈希、更新数和 teacher 绑定。
qat/training.jsonl、protocol.json、status.json：QAT 原生结构记录。
contract.json：字段、张量形状、dtype、源代码版本及外部运行时绑定。
continuous_expected.json：保存前继续运行所得的下一步模型和优化器摘要。
parsed_curves.json：原训练曲线解析逻辑直接读取上述日志的输出。
validation.json：27 项加载与续训检查结果。
files.json：文件大小与 SHA256。
sources：核对和执行恢复逻辑所用的训练器、学习率配方与曲线解析源码。

已验证
1. 主模型原恢复函数 strict load；完整张量键、形状与 dtype。
2. 原生训练器断点恢复代码片段；AdamW moments、累积梯度、RNG、阶段计数和游标。
3. 主模型及两种 QAT 配方恢复后的下一次更新，与保存前连续执行逐张量一致。
4. 原生阶段学习率应用函数；切换学习率后 Adam moments 保留。当前训练器没有独立 scheduler 对象。
5. QAT 双配方恢复代码片段，以及原生 qat_export.load_qat；每种配方覆盖全部量化算子。
6. FP16 与 W8A8 CPU fake-quant 前向输出有限；原训练曲线提取代码成功读取两种日志。

运行范围
本包是训练记录和加载接口的数值夹具。完整物理任务训练 CLI、数据集 reader、GPU RNG 恢复与 CUDA INT8 kernel 不属于本次 CPU 加载检查。
QAT 恢复代码来自已保存的 v195 训练器快照；其哈希与 contact178 导出中记录的训练器哈希分别保存在 qat/protocol.json 的 fixture_source_reference，不视为同一源码版本。
M0 已实测加载；A1/A2/A3 共用日志约定，但各自专用模型权重与 variant builder 需分别验证，本包不宣称已完成这些加载。
v4 补齐训练侧接口样例，不改写 v1/v2 的论文模拟汇总或 v3 的图表与视频来源；v2 的小型优化器样例仍保留。
