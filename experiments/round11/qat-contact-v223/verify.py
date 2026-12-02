from pathlib import Path
import hashlib,json,subprocess,sys,zipfile,time
import cv2,numpy as np,imageio_ffmpeg
D=Path(__file__).resolve().parent;old=D.parent/'vdw-revised-v222'
def remote(*args):return subprocess.run([sys.executable,str(D/'remote.py'),*args],check=True)
remote('get','export.json','03_QAT_precision_atlas.mp4','precision_preview.jpg','native-r1/result.json','native-r1/exports.json','native-r1/full_dual_rgb.mp4','provenance.json','probe.json')
def qa(file,receipt,rate,length):
 f=D/file;assert hashlib.sha256(f.read_bytes()).hexdigest()==receipt
 c=cv2.VideoCapture(str(f));assert c.isOpened() and c.get(cv2.CAP_PROP_FPS)==rate
 n=0
 while True:
    ok,frame=c.read()
    if not ok:break
    n+=1
 c.release();assert n==length
 return dict(frames=n,fps=rate,sha256=receipt)
receipt=json.loads((D/'export.json').read_text())
checks={'qat_video':qa(receipt['file'],receipt['sha256'],30,1554),
        'raw_video':qa('native-r1/full_dual_rgb.mp4',json.loads((D/'native-r1/exports.json').read_text())['sha256']['full_dual_rgb.mp4'],60,1554)}
def trace(d):return np.array([json.loads(l)['y'] for l in (d/'native-r1/trace.jsonl').read_text().splitlines()])
a,b=trace(old),trace(D)
win=np.arange(1,3109)/120;mask=(win>=11.4)&(win<15.1)
checks['transport_peak_rad_s']={k:float(np.linalg.norm(z[mask,10:13],axis=1).max()) for k,z in [('original',a),('finite_patch',b)]}
controls={}
for f in sorted(D.glob('spin-*.dat')):
    t=np.loadtxt(f);controls[f.stem]=dict(peak_rad_s=float(np.linalg.norm(t[mask,4:7],axis=1).max()),
        cumulative_revolutions=float(np.linalg.norm(t[mask,4:7],axis=1).sum()/120/(2*np.pi)),
        final_xy_um=float(np.linalg.norm(t[-1,1:3])),terminal_right_attraction_nN=float(t[-1,7]))
checks['controls']=controls
probes=json.loads((D/'probe.json').read_text())
checks['mean_hidden_absolute_error']={key:float(np.mean([p[key]['h_mae'] for p in probes])) for key in ('FP16','W8A8')}
file=D/'spin_comparison.mp4'
proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1024x590','-r','30','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','17','-movflags','+faststart',str(file)],stdin=subprocess.PIPE)
caps=[cv2.VideoCapture(str(folder/'native-r1/full_dual_rgb.mp4')) for folder in [old,D]]
start=int(10.2*60);end=int(15.1*60)
for c in caps:c.set(cv2.CAP_PROP_POS_FRAMES,start)
for i in range(start,end):
    im=np.full((590,1024,3),(34,29,23),np.uint8)
    for j,(c,z,name) in enumerate(zip(caps,[a,b],['Original point contact','Finite contact patch'])):
        ok,x=c.read();assert ok
        im[:512,j*512:(j+1)*512]=x[:512,512:1024]
        w=np.linalg.norm(z[2*i,10:13])
        cv2.putText(im,name,(10+512*j,541),cv2.FONT_HERSHEY_SIMPLEX,.65,(242,242,230),1,cv2.LINE_AA)
        cv2.putText(im,f'{(2*i+1)/120:.2f} s     |omega| = {w:.2f} rad/s',(10+j*512,574),cv2.FONT_HERSHEY_SIMPLEX,.57,(165,220,224),1,cv2.LINE_AA)
    proc.stdin.write(im.tobytes())
for c in caps:c.release()
proc.stdin.close();assert proc.wait()==0
checks['spin_clip']=qa(file.name,hashlib.sha256(file.read_bytes()).hexdigest(),30,end-start)
(D/'QA.json').write_text(json.dumps(checks,indent=2))
note='''QAT precision atlas / v223
底片为 v223 校正后的真实 Isaac 相机输出（脚本控制仿真）。有限接触斑试验使用假设半径 0.05 µm，在受压接触中根据可用摩擦力矩抵抗自旋；没有直接修改物体姿态。support.json 解释被问到的上一版 v222 接触图。无效几何时记录中的零坐标是占位值，此时不能解释中心高度或表面间隙。
热图来自 178 次更新的冻结 QAT 权重，新的 RGB 视觉后验在 FP32 下重算，包括双 RGB 与同一运动学的机器人遥测。局部配对探针在每个采样时刻固定后验、图节点和几何，用相同 16 条动作运行一次 imagination GRU、接触头、奖励头及残差读出。遮挡时采样使用视觉后验，不叠加额外物理想象补全。没有把此测量解释为闭环抓放成功率、任务级性能损失或完整多步收益。FP16 是半精度 GEMM，W8A8 使用冻结标尺、实际 CUDA int8 GEMM 和反量化。两幅热图使用同一对数压缩绝对误差色标。顶端网络图为计算路径示意；节点着色为分组后的实测误差。分配器的精度和 K/H 由运动变化示意请求，并非训练后分配器的决策。各档始终用同一 QAT master FP32 为参考。
热图指标为逐元素绝对误差，每格汇总 8 个隐藏通道。最佳 probe 指当前几何与 16 个固定动作下奖励头排序，不能替代 MPPI 轨迹排序。原始探针、参数、视频检查、旋转对照结果和可复现代码在包内。'''
(D/'README.txt').write_text(note,encoding='utf-8-sig')
with zipfile.ZipFile(D/'QAT_and_contact_revision.zip','w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in ['03_QAT_precision_atlas.mp4','spin_comparison.mp4','native-r1/full_dual_rgb.mp4','native-r1/result.json','support.json','QA.json','probe.json','provenance.json','README.txt','spin_trial.py','contact.cpp','backend.cpp','qat_probe.py','film.py','belief.py','capture.py','inputs.json','jaw_motion.dat']:
        z.write(D/f,f)
with zipfile.ZipFile(D/'QAT_and_contact_revision.zip') as z:assert z.testzip() is None
print(checks['mean_hidden_absolute_error'],checks['transport_peak_rad_s'])
