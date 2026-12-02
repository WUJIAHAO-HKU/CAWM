from pathlib import Path
import json,hashlib,subprocess,sys,zipfile,time,cv2,numpy as np
D=Path(__file__).resolve().parent
for _ in range(700):
    r=subprocess.run([sys.executable,str(D/'remote.py'),'exec','if test -e DONE; then echo READY; else tail -3 run_views.log; fi'],capture_output=True,text=True)
    if 'READY' in r.stdout:break
    if 'Traceback' in r.stdout:raise RuntimeError(r.stdout)
    time.sleep(6)
else:raise TimeoutError('candidate export pending')
names=['01_contact_graph.mp4','02_candidate_futures.mp4','03_QAT_precision_atlas.mp4','native-r1/full_dual_rgb.mp4']
m0=[f'm0-{k}.json' for k in [80,145,210,280,315,365]]
records=['belief.jsonl','model_info.json','schedule.json','search.jsonl','search.log','placement.json','provenance.json','native-r1/marker.json','probe.json','export-1.json','export-2.json','export.json','native-r1/exports.json','native-r1/binding.json','native-r1/result.json','native-r1/motion.json','native-r1/trace.jsonl',*m0]
preload=D/'early_download.json'
ready=json.loads(preload.read_text()) if preload.exists() else []
remaining=[f for f in names+records if f not in ready]
subprocess.run([sys.executable,str(D/'remote.py'),'get',*remaining],check=True)
checks={}
for name,hz,receipt in zip(names,[30,30,30,60],['export-1.json','export-2.json','export.json','native-r1/exports.json']):
    h=hashlib.sha256((D/name).read_bytes()).hexdigest()
    rr=json.loads((D/receipt).read_text())['sha256']
    assert h==(rr['full_dual_rgb.mp4'] if name.startswith('native') else rr)
    cap=cv2.VideoCapture(str(D/name));n=0
    assert cap.isOpened() and cap.get(cv2.CAP_PROP_FPS)==hz
    while True:
        ok,f=cap.read()
        if not ok:break
        n+=1
    cap.release();assert n==2331
    checks[name]=dict(sha256=h,decoded=n,seconds=n/hz)
    if not name.startswith('native'):
        receipt_json=json.loads((D/receipt).read_text());receipt_json['frames']=n
        (D/receipt).write_text(json.dumps(receipt_json,indent=2))
b=[json.loads(l) for l in (D/'belief.jsonl').read_text().splitlines()]
rows=[json.loads(l) for l in (D/'native-r1/trace.jsonl').read_text().splitlines()]
assert len(rows)==4662 and len(b)==388
y=np.array([rows[x['i']]['y'] for x in b]);t=np.array([x['t'] for x in b]);p=np.array([x['contact'][2] for x in b])
v=np.array([x['valid'][0] for x in b]);s=y[:,23]>.01
def metrics(m):
    return dict(n=int(m.sum()),known=int(sum(m&v)),TP=int(sum(m&v&s&(p>=.5))),FN=int(sum(m&v&s&(p<.5))),
        FP=int(sum(m&v&~s&(p>=.5))),TN=int(sum(m&v&~s&(p<.5))))
checks['support']={k:metrics(m) for k,m in dict(all=t>0,initial=t<9,clear_lift=y[:,24]>10,last=t>=37.85).items()}
checks['support']['fit_accepted']=sum(x['support_factor']['valid'] for x in b)
checks['anchors']=dict(local=len((D/'search.jsonl').read_text().splitlines()),M0=len(m0),QAT=len(json.loads((D/'probe.json').read_text())))
(D/'QA.json').write_text(json.dumps(checks,indent=2))
note='''v225 / 减速及持续水平扰动的抓放演示
三条视频来自同一次 38.85 s 的 Isaac 录制，以 30 fps 半速播放，每条 77.7 s。另附原速 60 fps 双 RGB。动作指令按 1.5 倍时长执行，并从开始至撤离后观察持续叠加独立的前后及左右平滑扰动。左右夹指的扰动为共同平移，因此双边开合仍对称。沿用 v223 的有限斑抗扭接触；其有效半径与色散参数均未用夹具实测标定。机器人实际执行脚本。

01 支撑观测在模型内部更新。提取两个标定相机中微立方体的可见轮廓，用已知尺寸拟合自由位姿以及贴合已知台面的位姿。底面间隙和支撑假设增加的重投影误差共同决定观测分数。轮廓欠佳时回退到原有观测路径。修正被写回 estimated physical state 与 history/graph；没有重训 M0。节点的 simulator state 以及 QA 混淆矩阵独立使用仿真支撑力 (>0.01 nN)。模型输入不含接触力或精确物体位姿。支撑边值是观测分数，没有经实物校准。统计是单个模拟过程按 10 Hz 采样，非跨试验成功率。

02 白框为当前仿真方块位姿的投影，青色可行、灰色无效、橙色最高分样本；验证过的加权序列以白线表示。Frozen M0 与 Local contact model 两种离线预测均使用新观测或新物理分支，评分栏分别标明。少数关键时刻采用冻结权重实际运行，其他时刻显示局部接触求解器的候选。候选评分与脚本执行分开。

03 修正支撑后的 QAT 权重视觉后验用于配对一步神经算子测试。同一组候选动作和相同权重下，分别测量 FP32、实际 FP16 GEMM、CUDA W8A8 GEMM。热图每格是 8 个 hidden 通道的平均绝对误差。预算面板为根据夹指运动生成的示意请求。物理和观测保持高精度，未用该图测量闭环成功率。
'''
m=json.loads((D/'native-r1/result.json').read_text())['edge_placement']
assert m['passed'] and m['min_inset_after_touch_um']>0
checks['edge_placement']=m
(D/'QA.json').write_text(json.dumps(checks,indent=2))
note+='\nPlacement distances in um to the INNER edge of the native cyan outline. Positive means inside. Physics trace = '+json.dumps(m)+'\n'
(D/'README.txt').write_text(note,encoding='utf8')
with zipfile.ZipFile(D/'three_videos_v225.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in [*names,*records,'README.txt','QA.json','capture.py','edge_metrics.py','support_rgb.py','support_factor.py','belief.py','qat_belief.py','film.py','qat_probe.py','design.py','schedule.py','search.cpp','m0_forecast.py','contact.cpp','backend.cpp','boot.py','demo_bridge.py','inputs.json','jaw_motion.dat','reference_layout.py']:z.write(D/f,f)
with zipfile.ZipFile(D/'three_videos_v225.zip') as z:assert z.testzip() is None
print(checks)
