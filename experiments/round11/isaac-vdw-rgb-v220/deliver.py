from pathlib import Path
import subprocess,sys,gzip,shutil,json,zipfile
D=Path(__file__).resolve().parent;name=sys.argv[1];C=D/name
def remote(*args):
    subprocess.run([sys.executable,str(D/'remote.py'),*args],check=True)
remote('get',*[name+'/'+f for f in ['result.json','binding.json','exports.json','trace.jsonl.gz','full_dual_rgb.mp4','release_dual_rgb_4x.mp4']])
with gzip.open(C/'trace.jsonl.gz','rb') as src,(C/'trace.jsonl').open('wb') as dst:shutil.copyfileobj(src,dst)
subprocess.run([sys.executable,str(D/'review.py'),str(C)],check=True)
result=json.loads((C/'result.json').read_text())
note=f'''空气中局部范德华吸引：原 Isaac 场景双 RGB 录制

原场景保留无槽平台、机器人、方块、目标标记、固定和腕部相机。右、左针尖均增加可见的球形局部接触垫，对应模型中的 3.9 µm 几何半径。机械臂使用规定运动学，两指做对称开合。通过 Isaac 关节与安装位置读数驱动接触求解器，后者是方块和接触垫动力学的唯一来源；同一物体没有由 PhysX 再积分一次。方块每个 RGB 时刻的位姿同步到场景并读回验证。新录制不读取旧方块轨迹或旧 RGB，只读取脚本夹指参考。动作包括根据上一轮开发仿真选定的 46 µm 上游落点补偿。

本演示使用脚本指令。A=6e-20 J，有效曲率半径 2.5 µm，d0=1 nm，无夹具实测校准。最近间隙决定色散吸引，接触及台面支撑、摩擦和力矩决定方块运动。每幅图对应 32000 个局部积分子步 (0.2604 µs)，每模拟秒采集 120 对不同时间戳的 512×512 RGB。双相机图像来自原生 Isaac 渲染。

full_dual_rgb.mp4 为原速 60 fps 全过程。release_dual_rgb_4x.mp4 为 30 fps 四倍慢放，标环为最初接触的方块材料点在各相机中的投影（即使被遮挡也会显示）。显示的力来自仿真求解。毛细液桥及静电未计入。

本次运行记录：
{json.dumps(result,ensure_ascii=False,indent=2)}

远程目录：/root/blockdata/qawm-video-v220/{name}
原始同步双 RGB 位于该目录的 frames/。trace.jsonl.gz 记录时间、立方体状态、夹指和局部表面运动、力、相机标定和场景回读误差。脚本与接触内核位于 source/。夹指输入 jaw_motion.dat 在 source/inputs.json 中有 SHA-256，来自 v219。
复现入口：在该项目的 Isaac Python 环境内，先 g++ -O3 -std=c++17 -shared -fPIC backend.cpp -o backend.so，再运行 capture.py --root <原 task2-baseline-sticky-v1 目录> --output <新目录>。用 encode.py <新目录> 从原始帧导出视频。
'''
(C/'README.txt').write_text(note,encoding='utf-8-sig')
archive=D/(name+'-isaac-dual-rgb.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for f in ['README.txt','result.json','binding.json','exports.json','video_QA.json','keyframes.jpg','trace.jsonl.gz','full_dual_rgb.mp4','release_dual_rgb_4x.mp4']:z.write(C/f,f)
    for f in ['backend.cpp','contact.cpp','capture.py','boot.py','demo_bridge.py','encode.py','review.py','finalize.py','inputs.json','jaw_motion.dat']:z.write(D/f,'source/'+f)
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('Ready',archive)
