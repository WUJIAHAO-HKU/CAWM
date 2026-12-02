# Task2 双 RGB 基线评测

英博云 RTX 4090D 上的策略入口为 `/root/blockdata/qawm-task2-vdw-eval-v226`。从 Windows PowerShell 运行 `ssh -p 32914 root@ssh-cn-huabei1.ebcloud.com`，登录后执行以下 Bash 命令。

```bash
cd /root/blockdata/qawm-task2-vdw-eval-v226
POLICY=/absolute/path/to/your_policy.py
bash launch.sh --development --seed 2026112101 --policy "$POLICY" --output "$PWD/runs/dev-$(date +%s)"
# 正式单次试验。正式种子清单为 2026114601 至 2026114632。
bash launch.sh --seed 2026114601 --policy "$POLICY" --output "$PWD/runs/test-2026114601-$(date +%s)"
```

策略文件导出 `make_policy()`，返回实现 `reset(seed)` 和 `act(obs)` 的对象。`act` 返回 `(action, {})`。归一化动作是长度为 5 的有限向量，顺序为 x、y、z、yaw、双指开度速度，范围为 [-1,1]，正开度表示张开。`obs.rgb` 形状为 (1,2,3,512,512)，第 0 路是固定相机，第 1 路是腕部相机。策略可读取公开机器人状态。按相同种子、权重适配条件和成功判据比较各方法。

**场景与计分。** 原生场景位于英博云 `/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1/native-scene-r3`。控制频率为 10 Hz。动作经 v225 的运动学夹爪驱动后，每个控制步调用 12 次接触转移，每次再执行 32000 个积分子步。方块状态由接触求解器和实际指端位置共同决定。输入动作来自策略回调。评测采用 300 步超时、公共双 RGB 撤离触发、1 秒固定观察，以及独立终点评分器的 10 µm 目标中心容差。v225 视频的“中心在框内”属于演示判据。

**模型适用范围。** `backend.so` 与 v225 使用相同的二进制文件。模型将指端表示为顺应性球形接触垫，包含立方体转动、支撑、滑动和间隙增大后的吸引衰减。采用经验有效参数，包括 Hamaker 常数 6×10⁻²⁰ J、有效作用半径 2.5 µm、距离偏置 1 nm 和光滑截断 20 nm。夹爪使用规定运动学，方块动力学由独立求解器积分。这是空气工况假设下的范德华近场仿真；夹指和铁块的实测力–距离曲线尚缺。旧 v1.2 入口使用可拉伸的连接，适用于不同的压力测试。

**结果与自检。** 每次使用一个新输出目录。`episode.json` 包含成功标记、终止原因和控制步数；`native/vdw_trace.jsonl` 是独立的物理记录。公开策略不能读取该记录。开发测试策略 `smoke_policy.py` 用于验证调用与超时路径。`probe_contact.py` 单独验证新入口所载二进制的张指跟随，验收值见 `mechanics-check.json`。GPU 须空闲，启动程序使用共享场景锁。模型权重由接手同学提供。

接口验收见 `QUALIFICATION.json`。开发种子 2026112101 运行 300 个控制步，触发 3600 次求解器调用，301 次相机检查全部通过，测试策略按预期超时。独立张指探针中，右垫移动 7.020 µm，方块中心跟随 7.019 µm。

## 2026-11-08：ACT 解析校准与独立首批结果

新增评测目录为英博云 `/dev/shm/qawm-act-independent-batch-20261108-v3`。本批将初始针尖高度和开度固定为训练示范中位数（108.774 µm、81.563 µm），采用四个新初始状态 2026118801–2026118804，保留原黏附后端和完整任务判据。该批与上方原始 32 种子协议的初始条件不同，不能混合统计。

模型为 **ACT＋解析 z 动作头校准**：完整 ACT 结构，原始 200k checkpoint 的主干及其他动作维度不变；通过闭式参数编辑校准抓持高度，优化器更新为 0。最终采用 z-head 修正增益 2、chunk100 执行。该编辑版应单独命名，不能标成未经改动的原始 ACT。完整权重位于信延服务器 `/media/rae/Fuwei/qawm-convergence-20261106/runs/ACT-contact-height-gain2-20261108-v4/ACT-height-gain2.pt`。

首批独立结果为 **0/4（0%）**，四轮均在 300 步超时，Wilson 95% 区间为 [0%, 48.99%]。四轮中心峰值抬升分别为 17.766、11.262、15.120、0.009 µm；对应物理底部最大净空约 6.547、1.565、5.646、0 µm。公开触发规则的 20 µm 抬升要求指 RGB 估计的物体底部净空，不是中心升高；此处物理数值仅作事后诊断。前两轮末步仍接触右指。四轮末步公共 RGB 物体估计均无效，最终视觉误差保留为缺失值，并未删除失败回合。开发回合曾实现抬升和搬运，但完整任务仍失败，开发结果未计入上述分母。

本地记录位于 `outputs/act-feedback-eval-20261108`。逐步动作、接触记录、校验结果和代码的持久归档位于信延服务器 `/media/rae/Fuwei/qawm-convergence-20261106/runs/ACT-independent-first-batch-20261108`，文件为 `EVIDENCE_COMPLETE.zip`、`VERIFIED_RESULT.json` 和 `README_zh.txt`。实际执行绑定以 `SELECTION.json`、`EXECUTION_BINDING.json` 及回合内 `call_records` 为准；原候选协议继承的 temporal/v2 字段已在绑定说明中注明，未追改实验结果。

## 2026-11-08：短执行窗口与实测速度反馈配对测试

完整 ACT＋解析 z 动作头校准权重保持冻结，没有训练更新。模型每次仍预测 100 步，分别执行前 10 步或前 5 步后读取新观测重新预测。两种窗口都使用开发初始状态 2026112101 和 2026112102。原速度反馈组位于英博云 `/dev/shm/qawm-act-short-window-20261108-v6`；速度反馈修复组位于 `/dev/shm/qawm-act-short-window-velocity-20261108-v7`。

**八轮全部完成，均在 300 步超时。** 原速度反馈下，10 步和 5 步各 0/2；速度修复后，10 步和 5 步也各 0/2。预测次数分别为每轮 30 次和 60 次。模型张量哈希、调度、回合步数和相机审计均通过。这些是配对开发测试，不与上节独立首批 0/4 混合，不写成原始未编辑 ACT 的正式成功率。

发现并独立测试的输入问题是：运动学驱动将原生关节速度写为零，而训练公开状态包含非零速度。修复版通过相邻 1/120 秒物理时刻的实测关节位置差分得到速度，臂关节使用 rad/s，手指使用 m/s，仅替换两项公开速度输入。修复不直接写回关节或物体的物理状态，接触求解器保持不变；`velocity-audit.jsonl` 同时记录原生零读数和修复值。该接口修复生效，但尚未改善完整任务成功率。

仍需优先对齐两项环境差异。第一，十条训练轨迹中指令开度首次达到 40 µm 时，实测关节开度之和仍为 75.04–75.08 µm，三个控制步后才到 50.5 µm 以下；当前场景直接设置关节位置。第二，训练为细长夹指碰撞几何，当前黏附求解器为局部球形顺应接触垫。参考高度对齐不能代替实际接触几何对齐。本轮保持这两项不变完成对照。

本地完整记录：`C:/Users/吴家豪/Documents/ChatGPT/正在进行的科研项目/outputs/act-short-window-20261108`。持久归档目录：信延服务器 `/media/rae/Fuwei/qawm-convergence-20261106/runs/ACT-short-window-20261108-v6-v7`。查看 `RESULTS.json`、`README_zh.md` 和 `TRAINING_ACTUATOR_RESPONSE_AUDIT.json`；解压 `EVIDENCE_COMPLETE.zip` 后执行 `python3 validate_bundle.py`，可复核全部回合、数据哈希、动作调度和底部净空。下一步先恢复训练一致的执行器响应与接触几何，再用冻结权重复测。
