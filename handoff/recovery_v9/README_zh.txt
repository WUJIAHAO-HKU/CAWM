QAWM 合成训练快照与原生仿真恢复 v9

本包新增合成运行，补充每步优化器快照、Isaac 原生状态和跨进程续跑验证。数据来源分别标为 synthetic_training_execution 与 synthetic_native_isaac_recovery，formal=false。
服务器：ssh-cn-huabei1.ebcloud.com:32914
代码与数据：/root/qawm-recovery-v9-20261106
Python：/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
本地：交接目录 recovery_v9。

一 训练快照
7 个分支为 M0、A1、A2、A3、ordinary QAT、contact QAT、学习式 allocator。
每分支保存初始状态与两次已提交更新后的状态，共 21 份 checkpoint、14 次新增更新。
保存模型 state_dict、AdamW 一阶/二阶矩和参数组、提交计数、数据游标、Python/NumPy/Torch RNG、使用 CUDA 时的 CUDA RNG、使用混合精度时的 GradScaler。学习率为常数，因此显式记录 scheduler=None。提交边界无待累积梯度，并记录 pending=0。
模型和优化器状态使用原生 Torch 数据结构，加载模型沿用已有原生构造器。resume 与 recovery_state 是本包的恢复扩展；它们不是旧训练器产生的历史文件，也不取代 v7 的推理导出。快照中保留的父训练协议记录初始化来源，新提交步数见 synthetic_segment。
v7 未保存优化器状态，因此本轮明确初始化新的优化器段；没有把新 moments 倒填为旧训练历史。原有 3600 条历史模拟曲线仍保持原数据来源。
训练目标为数值测试目标；QAT 分支同时执行 FP16 和 W8A8 fake-quant 路径，allocator 使用合成效用回归。
TRAINING_RECOVERY.json 与 ALLOCATOR_RECOVERY.json 记录不中断运行和恢复运行的对照。FRESH_TRAINING_REPLAY.json 在另一个解释器中重新加载全部快照，14 次下一步更新的模型、优化器、随机数、损失和适用的 GradScaler 状态完全一致。
这些更新验证格式和恢复，不是新增论文任务训练结果。

二 原生 Isaac 状态
采用最新 v225 视频所用混合场景：Isaac Lab 机器人与相机，外部近场吸引/接触求解器控制方块和弹性夹指。
baseline-r2 记录 4662 个场景步，每秒 120 步，每步接触积分 32000 子步。每个场景步读取原生 Articulation.data 和 RigidObject.data，保存 robot_root、joint_pos、joint_vel、body_state、cube_root；native_trace.npz 同时保存针尖位置、接触输出和全部 75 个外部求解器状态量。
完整快照在第 0、1200、3000、3480 步保存。除上述状态，还包含关节目标、控制器内部关节量与进度、环境计数、表面键状态、随机数、相机内参与 ROS 光学位姿、模型与资产绑定、场景配置和物理单位换算。
外部求解器的 75 个字段见 STATE_CONTRACT.json，覆盖物体位置/速度/四元数/角速度、10 组切向摩擦历史、扭转、原接触点、夹指弹性位置和速度、上次指令、时间步及脱黏事件状态。export_backend.cpp 只增加序列化接口，包含的原 contact.cpp/backend.cpp 动力学代码不改动。
scene.usda 保存根层，ASSET_BINDINGS.json 记录资产和已使用图层的路径及哈希。运行仍依赖服务器上绑定的 Isaac SDK 和资产；不是独立打包整个 SDK。

三 恢复结果
三个全新 Isaac 进程分别加载第 1200、3000、3480 步快照。两条续跑 24 步；第 3000 步恢复后续跑 1661 步至完整任务结束，总计 1709 步。
恢复当刻和所有后续步的原生状态、针尖轨迹、求解器内部状态、接触输出均与不中断基准逐值一致。相机内参和对应后续帧的外参也一致。完整续跑的最终位姿、支撑、吸引力和脱黏时刻与基准一致。
BACKEND_STATE_VALIDATION.json 额外验证：完整状态恢复可逐值重现；故意清零摩擦/扭转历史后，接触阶段出现可检出的偏差。
最初直接写回固定机械臂基座的读回位姿，会产生浮点变换往返误差。修复为核对原 USD 重建的固定基座完全一致，再恢复可动状态；原始失败回合仍保留在服务器 restore-1200、restore-3000、restore-3480。

RGB 检查单列，未伪装成通过
物理状态恢复通过，状态为 PASS_STATE_RESTORE。重渲染图像不逐像素一致，最大平均绝对差为 2.8393033345540366/255，部分图像未通过事先设置的 2/255 门槛。NATIVE_RECOVERY_VALIDATION.json 保留 rgb_check_passed=false、每张图的 MAE/PSNR 和原门槛；没有提高门槛。
渲染缓存未序列化。本包也没有宣称能恢复任意 PhysX 动态场景的内部热启动缓存；已验证的是上述实际 v225 混合场景的完整物理续跑。

四 使用方法
cd /root/qawm-recovery-v9-20261106
P=/root/blockdata/fruit-picking/runtime/conda_envs/isaacsim51/bin/python
$P verify_recovery.py .
$P verify_backend_state.py
CUBLAS_WORKSPACE_CONFIG=:4096:8 $P replay_training_fresh.py

前两项只读已有记录/运行 CPU 接触求解器；第三项需要空闲 CUDA 设备，不改写快照。
新进程仿真续跑使用新的输出目录，不覆盖现有结果：
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y CUDA_VISIBLE_DEVICES=0 $P native_recovery.py --output "$PWD/replay-new" --restore "$PWD/baseline-r2/checkpoint-3000.pt"

恢复入口保留共享锁及其他 GPU 任务检查，不停止其他任务。boot_recovery.py 仅排除自身初始化产生的 GPU PID，使用原生桥接与场景代码。
STATE_CONTRACT.json 为字段和范围索引；FILES.json 为服务器/本地副本的哈希清单；SERVER_SYNC.json 为同步收据。各 `.pt`、`.npz` 和 PNG 的合成来源由本目录契约及对应 RESULT/manifest 共同绑定。
