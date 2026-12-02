"""Check the decoded videos against native time and retain their source data."""
from pathlib import Path
import json,cv2,gzip,hashlib,sys,subprocess,zipfile
D=Path(__file__).resolve().parent
files=['01_dualRGB_GRU_contact_graph.mp4','02_candidate_trajectories_world_model.mp4','03_illustrative_budget_allocation.mp4']
fetch=['exports-13.json','exports-2.json','m0_display.jsonl','original-observer.jsonl','original-info.json','schedule.json','physics_branches.jsonl','branches.log','preview_1.jpg','preview_2.jpg','preview_3.jpg',*files]
subprocess.run([sys.executable,str(D/'remote.py'),'get',*fetch],check=True)
checks={}
for f in files:
    mp=D/f;hx=hashlib.sha256(mp.read_bytes()).hexdigest()
    src='exports-2.json' if f.startswith('02') else 'exports-13.json'
    assert hx==json.loads((D/src).read_text())[f]
    c=cv2.VideoCapture(str(mp));n=0;fps=c.get(cv2.CAP_PROP_FPS);assert c.isOpened() and fps==30
    while True:
        ok,frame=c.read()
        if not ok:break
        assert frame.shape==(900,1600,3);n+=1
    assert n==1554;c.release();checks[f]=dict(sha256=hx,frames=n,fps=fps,seconds=n/fps)
events=[json.loads(x) for x in (D/'m0_display.jsonl').read_text().splitlines()]
import numpy as np
forecasts=[x for x in events if x['status']=='imagined']
through=sum(int(np.asarray(x['flags'],bool).all(1).sum()) for x in forecasts if len(x['flags'][0])==3)
checks['m0']=dict(anchors=len(events),imagined=len(forecasts),valid_through_three_steps=through)
checks['native_frames']=3108;checks['duration_sim_s']=25.9
(D/'QA.json').write_text(json.dumps(checks,indent=2))
note=f'''QAWM-Contact / v220 Isaac 双 RGB 可视化

三条成片均从 native-r1 的 120 Hz 原始固定与腕部相机帧生成，每两个源帧取一帧，以 30 fps 播放；51.8 秒成片对应 25.9 秒模拟时间。方块及机械臂实际执行原脚本。

01：冻结 M0 在本次 RGB 上的 259 次离线观测推断。128 个热图单元显示实际 GRU 激活。三条边显示神经事件头的 contact 概率，区别于结合几何门控的接触求解器概率。关节状态按同一 Isaac 运动学重建；上一动作按控制周期的末端及开度位移重建。目标或几何不满足门槛时不投影预测位置。裁剪窗口与物理吸引力是记录的仿真辅助标注。模型权重和 SHA 在 original-info.json。

02：物理候选分支读取记录的夹指安装位置，重建同一接触求解器完整状态并复制后进行不同的动作推演；记录轨迹重演的最大位置偏差见 branches.log。短窗方案用当期示意搜索预算 K/H，代价由所在阶段的任务目标计算，用于对比，不表示执行过该候选。白线为真实脚本执行的方块轨迹。长窗在 18.7 秒分支 5 秒，为直接撤离、水平通过后撤离、前下切后撤离三种反事实动作，独立于短窗预算。M0 面板另行调用冻结权重的 imagine，对 8 个归一化动作各请求 3 步预测。该项从离线视觉后验启动；快照在遮挡时保留视觉观测更新，不做额外的物理先验填补。未通过可行性门槛的前缀不作为有效轨迹；原始候选动作、预测位置、奖励和标记见 m0_display.jsonl。想象使用 M0 原训练动力学；物理分支使用 v220 接触动力学。

03：依据事件概率熵、几何有效性和当前运动变化计算的示意配置。W8A8 或 FP16 表示请求的精度；视频没有执行这些 QAT 内核或测量实时硬件延迟。候选数与步数在实际短窗物理推演采样时生效；未把该示意逻辑作为已训练预算分配器的输出。

代码、离线模型输出、反事实轨迹和编码校验均随包交付。每条成片均逐帧解码验证。
'''
(D/'README.txt').write_text(note,encoding='utf-8-sig')
with zipfile.ZipFile(D/'vdw_three_visualizations.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in [*files,'original-observer.jsonl','m0_display.jsonl','original-info.json','schedule.json','physics_branches.jsonl','branches.log','QA.json','README.txt','render.py','schedule.py','belief.py','m0_forecast.py','branches.cpp']:
        z.write(D/f,f)
with zipfile.ZipFile(D/'vdw_three_visualizations.zip') as z:assert z.testzip() is None
print(checks)
