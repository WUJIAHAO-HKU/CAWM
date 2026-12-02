import sys,time,subprocess,json,hashlib,zipfile
from pathlib import Path
import cv2,numpy as np
D=Path(__file__).resolve().parent
for _ in range(900):
    cmd='if test -e export-1.json && test -e export-2.json && test -e export-3.json; then echo READY; else tail -2 renders.log; fi'
    p=subprocess.run([sys.executable,str(D/'remote.py'),'exec',cmd],capture_output=True,text=True)
    if 'READY' in p.stdout:break
    if 'Traceback' in p.stdout:raise RuntimeError(p.stdout)
    time.sleep(8)
else:raise TimeoutError('Render not ready')
models=[f'm0-{t}.json' for t in [55,95,140,187,209,245]]
files=['01_contact_graph.mp4','02_candidate_futures.mp4','03_budget.mp4','native-r1/full_dual_rgb.mp4']
support=['belief.jsonl','model_info.json','search.jsonl','search.log','schedule.json','native-r1/result.json','native-r1/motion.json','native-r1/exports.json','export-1.json','export-2.json','export-3.json',*models]
subprocess.run([sys.executable,str(D/'remote.py'),'get',*files,*support],check=True)
checks={}
for i,name in enumerate(files):
    fp=D/name;digest=hashlib.sha256(fp.read_bytes()).hexdigest();n=1554
    hz=60 if i==3 else 30
    manifest=D/'native-r1/exports.json' if i==3 else D/f'export-{i+1}.json'
    receipt=json.loads(manifest.read_text());expected=receipt['sha256']['full_dual_rgb.mp4'] if i==3 else receipt['sha256']
    assert digest==expected
    cap=cv2.VideoCapture(str(fp));assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==hz
    decoded=0
    while True:
        ok,im=cap.read()
        if not ok:break
        decoded+=1
    cap.release();assert decoded==n
    checks[name]=dict(decoded=n,sha256=digest,seconds=n/hz)
b=[json.loads(l) for l in (D/'belief.jsonl').read_text().splitlines()];assert len(b)==259
s=[json.loads(l) for l in (D/'search.jsonl').read_text().splitlines()]
assert len(s)==sum(x['anchor'] for x in json.loads((D/'schedule.json').read_text()))
for r in s:
    candidates=[(x['score'],i) for i,x in enumerate(r['paths']) if x['valid']]
    if candidates:assert np.isclose(r['paths'][r['best']]['score'],max(candidates)[0])
    else:assert r['best']==-1
checks['sample_12s']=dict(raw_contact_head=b[119]['events'][2][0],geometry_gated_platform=b[119]['contact'][2])
checks['search']=dict(local_anchors=len(s),m0_anchors=len(models),m0_qualified=[json.loads((D/f).read_text())['t'] for f in models if json.loads((D/f).read_text())['best']>=0])
(D/'QA.json').write_text(json.dumps(checks,indent=2))
note='''v222 / Isaac 范德华抓放演示
25.9 秒的新录制在动作指令中加入了固定种子的平滑横向扰动和时变速度。开爪保持中心不动，仅改变两个夹指张开的速度曲线；最后稳定观察时指令固定。物体通过完整物理积分运动，原目标不变。材料为未在实际夹具上标定的空气中色散吸引参考参数。原速视频与三条半速可视化使用同一组新双 RGB 帧。

01 采用冻结 M0 的物理状态字段 contact_probability 绘制图边，显示模型结合估计间隙的接触估计。events 则为未经几何门控的事件头输出，两者都保留在 belief.jsonl。节点下方信息独立来自仿真几何接触/台面法向力；感知无有效几何时不报告边值。GRU 热图为实际 128 维激活。

02 遵循给定视频的并排双 RGB、局部放大、3D 框和双侧评分柱排版。白框是由当前仿真方块位姿投影的三维定位框。Frozen M0 表示真实权重离线评估的候选；Local contact model 表示从当前仿真完整接触状态分支，使用任务代理回报的离线搜索。时间锚点间显示上一次的方案。青线是可行预测；灰线是被排除的候选；橙线和同色评分柱对应最高分可行样本；白线为对加权控制序列再次推演后通过可行性检查的轨迹。重算了初始状态、候选和加权序列，没有在屏幕坐标中拉长线条。候选离线评估，实际夹指由脚本驱动。原 M0 动力学与新的局部范德华接触求解器各有标记。

03 表示根据本次动作速度变化给出的示意精度请求、候选数及预测时域，后两项用于对应的局部接触搜索。精度请求不代表实测 QAT 内核切换或硬件时延。
'''
(D/'README.txt').write_text(note,encoding='utf-8-sig')
with zipfile.ZipFile(D/'revised_visualizations.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in [*files,*support,'QA.json','README.txt','design.py','reference_layout.py','belief.py','m0_forecast.py','schedule.py','search.cpp','capture.py','contact.cpp','backend.cpp','inputs.json','jaw_motion.dat','boot.py','demo_bridge.py']:
        z.write(D/f,f)
with zipfile.ZipFile(D/'revised_visualizations.zip') as z:assert z.testzip() is None
print(checks,flush=True)
