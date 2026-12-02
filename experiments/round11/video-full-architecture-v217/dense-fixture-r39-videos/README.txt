QAWM-Contact 连续物理采样演示

本地成片和完整记录目录：C:\Users\吴家豪\Documents\ChatGPT\正在进行的科研项目\outputs\qawm-contact-paper-cvpr2026\round11\video-full-architecture-v217\dense-fixture-r39-videos

性质：脚本控制的 Isaac 物理仿真；不是训练后主模型的闭环评测结果。
RGB、位姿、速度、接触力来自仿真逐步记录。
历史编码、接触信念概率、候选未来以及预算配置的图层为说明性可视化，不是神经网络或预算分配器的实测输出。

视频：
00_physics_realtime.mp4：正常速度，60 fps；从120 Hz RGB源记录每隔一张取一张。
01_dualRGB_history_contact.mp4：双 RGB、说明性历史编码及接触图。
02_candidate_futures.mp4：说明性候选动作与回顾式实际轨迹。
03_budget_allocation.mp4：说明性精度、候选数量与预测时域配置。
后三个视频以30 fps播放120 Hz源图像，四倍慢放，每个输出帧对应不同的采样时间。
没有通过重复帧、光流或生成式补帧制作慢动作。
旧版v216脚本演示存在低采样率及运动跳变问题，保留供溯源，不再作为连续物理运动演示。此前v192真实模型可视化的来源与性质不因本演示而改变。

场景与控制：
沿用50 µm立方体和350 µm支撑台，目标由场景标记确定。
1200 Hz物理步长，120 Hz双RGB采样，0次速度求解迭代；位置求解迭代保留。
采用连续加减速的五次多项式动作与实际指尖位置反馈。
物体在初始化后不被脚本重新设置位姿；机械臂使用限速及限加速度的直接关节参考。
夹指保留原始碰撞几何、物理关节和黏附反作用力，没有启用理想前馈补偿。
接收台增加了可见的针尖避让槽：宽24 µm、深100 µm，槽位于目标两侧。目标位置、物体尺寸和黏附参数不变。
这是带被动释放夹具的演示场景变体，不是原平面接收台的正式评测。针尖中点标记比真实末端高50 µm，避让槽允许针尖下移而不撞台面。
夹指约束的CFM稳定参数恢复为0.025。准确的独立演示设置见DEMO_SOLVER_OVERRIDE.json。
保留原始SDF夹指碰撞面；夹指质量、质心与惯性按缩放后的原始夹指和针尖网格复合计算。
其他连杆的惯性矩阵按整体相对误差校验，允许SDK浮点读回误差，不修改物体的质量与惯性。
黏附参数为该仿真场景的合成参数，不代表实测铁质材料参数。
这些独立演示设置没有替换论文正式评测的场景或训练配置。

结果：
{
  "follow_after_open_um": 0.15608384273946285,
  "detached": true,
  "goal_error_um": 0.007671365430980868,
  "stable_drift_um": 4.348876814219693e-05,
  "support_gap_um": -5.4075362429902496e-05,
  "passed": true,
  "physics_ticks": 34640,
  "frames": 3465,
  "simulated_seconds": 28.866666666666667
}

逐步运动检查：
最大物体单物理步位移：0.0981117 µm
最大指尖单物理步位移：0.245141 µm
最小支撑间隙：-0.00154453 µm
上述步间最大值针对已记录物理步之间的差分，不含重置到第一个物理步的过渡。
重置帧到首个物理步的位置变化：4.5757 µm。该初始化过渡保留在原视频和记录中，没有剪掉、平滑或插帧。
初始帧为重置后的 t=0 快照，此后按120 Hz从物理子步取帧。初始调整不用于证明脱黏段的运动连续性。
详细结果以MOTION_AUDIT.json为准；检查不能替代真实材料标定。

原始记录：
physics_ticks.jsonl.gz：逐1200 Hz物理步的时间戳、位姿、速度、接触/摩擦力与力矩、黏附力、动作、接触事件及关节状态。
timeline.jsonl.gz：120 Hz RGB的帧号、物理步号、标定、状态和阶段。
VIDEO_MANIFEST.json：视频与记录的SHA-256、采样率及服务器原始RGB目录。
script_snapshot.py / demo_bridge_snapshot.py / release_fixture_snapshot.py：本次录制的准确脚本与场景快照。
source/：检查、导出和下载工具。

复现流程：
1. launch.sh <全新运行名> 120 启动录制。
2. finalize.py <运行名> 等待完整任务结果、运行逐步检查并导出视频。
3. package_records.py <运行名> 打包压缩记录及仿真设置。
4. download_videos.py <运行名> 下载并校验SHA-256。

源代码服务器目录：
/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-full-architecture-v217
原始采集目录：
/root/blockdata/qawm-video-v217/dense-fixture-r39
