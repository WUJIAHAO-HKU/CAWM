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
