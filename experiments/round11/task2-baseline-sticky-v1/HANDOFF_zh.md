# Task2 持续黏附场景 · 基线交接

AIMAX 4090 上的目录为 `/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1`。环境 ID 为 `task2-persistent-right-pad-v1.2`，`CONDITION.json` 记录独立场景和母场景的哈希。

## 任务与物理

将 50 µm 方块从起点搬到 350 µm 支撑台上的目标标记，松爪后撤离。模拟以 600 Hz 积分，控制频率 10 Hz，使用原任务的相机标定、重置目录、五维动作和评分器。位置容差 10 µm，确认到位和撤离后固定观察 1 秒，总上限 300 步。独立评分器同时检查抬升、支撑、撤离和稳定性。

右指设有持续黏附区，左指和支撑面沿用普通短程吸引。右指与方块实际接触后，连接的两个接触点分别保存在指尖和方块的局部坐标系，张爪后仍可受力。拉开 48 µm 或切向错移 38 µm 时连接断裂，力上限 30 nN。断开后需连续 0.15 秒无接触且原连接两端分开至少 4 µm，之后再接触才可重新形成连接。每次重置清空连接。参数用于合成压力测试，未由材料实验标定。

## 已完成的整机验收

英博云 RTX 4090D 上的 Isaac 双 RGB 开发回放使用种子 2026112101。第 42 至 44 步，两指实际相距约 69 µm，方块随右指上移 17.26 µm。横移并撤离后，第 64 步连接已断，方块留在支撑面。最后 1 秒方块中心相对观察起点的最大漂移约 0.001 µm。条目 `QUALIFICATION.json` 绑定场景哈希，`evidence/eb-qualification-r3/private-physics.jsonl` 保存逐步记录。这项检验衡量黏附行为，未评估策略到目标的任务成功率。

## 接入自己的策略

训练沿用双 A100 上的十条标称示范清单 `/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/SNAPSHOT10.json`。已有示范没有持续连接标签。将已训练权重封装为 Python 文件，导出无参函数 `make_policy()`，返回带 `reset(seed)` 和 `act(obs)` 的对象。`act` 返回二元组 `(action, {})`。动作是有限的五维向量，分量依次为 x、y、z、yaw 和对称开度速度，取值范围均为 [-1, 1]。正开度表示张开。若返回张量，形状为 `(5,)`。

`obs.rgb` 的形状为 `(1, 2, 3, 512, 512)`。索引 0 是固定全局相机，索引 1 是腕部相机。其他可用字段包括相机内外参、关节、手指和末端状态、上一动作以及声明的支撑标定。策略只接收公开观测。物体真值、连接状态及接触力写入独立诊断文件。

```bash
D=/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/task2-baseline-sticky-v1
cd "$D"
# 只使用 CPU，验证黏附形成、跟随和剪切断开
/opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python mechanics_test.py
# 带双 RGB 的 Isaac 机械验收；每次指定新的输出目录
bash launch.sh --probe --seed 2026112101 --output "$D/runs/probe-$(date +%s)"
# 将 POLICY 指向自己的策略入口
POLICY=/absolute/path/to/baseline_policy.py
bash launch.sh --development --policy "$POLICY" --seed 2026112101 --output "$D/runs/dev-$(date +%s)"
```

启动器等待共享 GPU 锁。机械回放使用开发轨迹接近和抓持，再执行张开、撤离和施加切向位移的诊断动作。`probe.json` 记录跟随与断裂检查，`private-physics.jsonl` 每控制步保存方块、指尖和左右连接状态。机械回放没有策略成功率。

正式评测时去掉 `--development`，选择母任务正式重置目录中的种子（2026114601 至 2026114632），每个策略、种子和尝试使用独立输出目录。`episode.json` 给出试验结局及终止原因，`condition.json` 指明所属场景。正式结果汇总按条件分别统计；与其他模型比较持续黏附性能时应采用同场景、同种子、同成功判据。

