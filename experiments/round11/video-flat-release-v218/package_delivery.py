from pathlib import Path
import json,zipfile,sys,shutil
D=Path(__file__).resolve().parent;name=sys.argv[1];O=D/(name+'-videos')
r=json.loads((O/'RESULT.json').read_text());a=json.loads((O/'MOTION_AUDIT.json').read_text())
m=json.loads((O/'VIDEO_MANIFEST.json').read_text());assert r['passed']
text=f'''QAWM-Contact：平面接收台上的分段抓放与脱黏演示

性质：脚本反馈控制的物理仿真，不是训练后QAWM-Contact的闭环评测或正式论文结果。
脚本使用仿真状态反馈计算动作，没有运行双RGB感知网络、学习世界模型或MPPI。
真实记录：Isaac渲染RGB、物体位姿/速度、接触与黏附力、黏附键事件、执行动作。
说明性图层：128维历史特征、接触信念概率、候选未来和精度/H/K预算。没有调用训练后GRU或预算分配器。

场景：50 µm立方体、350 µm原平面接收台、原目标区域。没有槽、孔或辅助释放夹具。
动作：分段接近、抓取抬升、带反馈修正的搬运、放置松爪、黏附跟随、前下方切动、撤离与1秒稳定观察。
每0.1秒更新脚本反馈动作，段内限制速度变化。没有添加随机抖动，也不人为修改物体的运动轨迹。
松爪时保持手腕指令位姿不变，两指对称张开；不再补偿手腕位移来固定右指。实际两指位移见OPENING_AUDIT.json。
放置指令在原目标前作固定的微小位置预补偿，用于抵消先前短诊断观察到的释放滑移；没有修改目标或直接设置物体位置。
持续黏附材料仍设置在右指，左指保留短程吸引；这是独立的材料分布设定，不是单边驱动机构。
试探后的倾斜、滑移、残留偏差由物理求解产生；不强制回正或精确居中。
最终要求：目标XY偏差小于10 µm、黏附断开、物体留台、1秒内位置漂移小于2 µm。

接触参数在运行前固定，见ADHESION_PARAMETERS.json与DEMO_SOLVER_OVERRIDE.json。
它们是合成演示材料参数，不是铁质材料实测参数，也未改写正式基线评测场景。
针尖间隙按真实末端计算：原tip标记位于末端上方50 µm；下移动作受末端与台面距离约束。
1200 Hz物理步长，120 Hz双RGB采样；每个物理步均有状态与力记录。
开始阶段保留物理初始化过程，不将物理步前的重置快照插入成片。
没有重复帧慢放、光流插帧或生成式画面修补。

00_physics_realtime.mp4：60 fps正常速度，约{r['simulated_seconds']:.2f}秒。
01_dualRGB_history_contact.mp4：双RGB及历史/接触图示意。
02_candidate_futures.mp4：候选运动与未来轨迹示意。
03_budget_allocation.mp4：精度、候选数量、预测步数的说明性配置。
后三个视频以30 fps播放120 Hz源图像，四倍慢放。

本次实际结果：
{json.dumps(r,ensure_ascii=False,indent=2)}

运动检查：
最大相邻物理步物体位移：{a['max_tick_displacement_um']:.6g} µm。
最小真实针尖台面间隙：{a['minimum_true_needle_clearance_um']:.6g} µm。
最小物体支撑间隙：{a['minimum_support_gap_um']:.6g} µm。
逐阶段及脱黏前后检查见MOTION_AUDIT.json。

physics_ticks.jsonl.gz：每步位姿、线/角速度、接触/摩擦/黏附力与力矩、接触间隙、动作、关节状态。
timeline.jsonl.gz：RGB帧号、物理时间戳、相机标定、状态与阶段。
control_segments.jsonl.gz：0.1秒动作段的速度与开度指令。
script_snapshot.py、demo_bridge_snapshot.py：此次运行的代码快照。
source/：采集、检查、编码和下载工具。VIDEO_MANIFEST.json含文件校验值。

服务器代码：/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/video-flat-release-v218
服务器原始RGB：{m['original_RGB_directory']}
本地成片：{O.resolve()}

入口：bash launch.sh <新名称> 120 release（短诊断）；bash launch.sh <新名称> 120（全过程）。
finalize_full.py等待全过程结果、检查运动、编码并打包记录。
'''
(O/'README.txt').write_text(text,encoding='utf-8-sig')
plan_file=D/name/'PLACEMENT_PLAN.json'
if plan_file.is_file() and not (O/'PLACEMENT_PLAN.json').is_file():shutil.copy2(plan_file,O/plan_file.name)
for f in ['release_closeup_4x.mp4','CLOSEUP_MANIFEST.json','CLOSEUP_LOCAL_QA.json']:
 if (D/name/f).exists():shutil.copy2(D/name/f,O/f)
S=O/'source';S.mkdir(exist_ok=True)
for f in ['capture_continuous.py','demo_bridge.py','static_cache.py','launch.sh','render_plain.py','render_substeps.py','viz_layout.py',
          'audit_motion.py','opening_audit.py','stage_report.py','render_release_closeup.py','wait_short.py','finalize_full.py','download_full.py','verify_delivery.py','package_delivery.py','complete_delivery.py']:
 shutil.copy2(D/f,S/f)
archive=D/(name+'-flat-platform-delivery.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
 for p in O.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(O))
print(archive)
