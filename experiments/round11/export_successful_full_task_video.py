"""Export a genuinely successful complete training trajectory, including final RGB."""
from pathlib import Path
import hashlib, json, shlex, subprocess
import cv2, imageio_ffmpeg, numpy as np
from PIL import Image, ImageDraw, ImageFont
from transfer_public_targets import connection
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
OUT=HERE/'complete-grasp-place-video-20261102'
REMOTE='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/full-task-RGB-servo-cohort-v3'
OUT.mkdir(exist_ok=True)

def export(physics_hz=None):
    c=connection('219.223.181.7',25118);s=c.open_sftp()
    try:
        code=r'''from pathlib import Path
import hashlib,json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,torch
torch.set_num_threads(1)
D=Path(ROOT);results=[];requested_rate=RATE
paths=list(D.glob('worker*/episodes/*/RESULT.json'))+list((D.parent/'full-task-60substep-data-v1').glob('episodes/*/RESULT.json'))+list((D.parent/'full-task-60substep-cohort-v2').glob('worker*/episodes/*/RESULT.json'))
for p in paths:
 r=json.loads(p.read_text())
 if r.get('success') and r.get('endpoint',{}).get('success') and r.get('complete_grasp_place_stages_attempted') and (requested_rate is None or r.get('physics_hz')==requested_rate):
  results.append((r,p.parent))
if not results:print(json.dumps(dict(available=False,reason='No actual successful full grasp/place trajectory yet')))
else:
 r,root=min(results,key=lambda x:x[0]['ended_epoch']);shard=Path(r['shard'])
 assert hashlib.sha256(shard.read_bytes()).hexdigest()==r['shard_sha256']
 data=torch.load(shard,map_location='cpu',weights_only=True)
 rgb=data['observations']['rgb'].numpy();actions=data['actions'].numpy();T=len(actions)
 assert T==r['actual_controls'] and rgb.shape==(T+1,2,3,512,512) and rgb.dtype==np.uint8
 target=D/'video-export';target.mkdir(exist_ok=True);path=target/(r['episode_id']+'.npz')
 if not path.exists():np.savez_compressed(path,rgb=rgb,actions=actions)
 record=dict(available=True,episode=r,exported_file=str(path),exported_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
  actual_frames=T+1,actual_actions=T,simulation_duration_s=T/10,control_hz=10,
  original_RGB_preserved=True,AI_rendering_or_interpolation=False,not_learned_QAWM_SR=True)
 print(json.dumps(record))
'''.replace('ROOT',repr(REMOTE)).replace('RATE',repr(physics_hz))
        response=execute(c,"env CUDA_VISIBLE_DEVICES='' /opt/data/private/qawm_assembly/envs/isaac-glibc235/bin/python -c "+shlex.quote(code),timeout=90)
        (OUT/'last-native-export-response.log').write_text(response,encoding='utf-8')
        records=[]
        for line in response.splitlines():
            if line.lstrip().startswith('{'):
                try:records.append(json.loads(line))
                except json.JSONDecodeError:pass
        if len(records)!=1:raise RuntimeError('Native export did not return one JSON record; see last-native-export-response.log')
        record=records[0]
        if not record['available']:
            print(json.dumps(record));return False
        source=OUT/Path(record['exported_file']).name
        if not source.exists():s.get(record['exported_file'],str(source))
        assert hashlib.sha256(source.read_bytes()).hexdigest()==record['exported_sha256']
    finally:s.close();c.close()
    raw=np.load(source,allow_pickle=False)['rgb'];seed=record['episode']['episode_id']
    W,H=1064,682
    font=lambda size:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',size)
    def frame(i):
        image=Image.new('RGB',(W,H),'#F5F7FA');draw=ImageDraw.Draw(image)
        draw.text((16,10),'完整抓放采集：抓起 → 搬运 → 放置 → 松爪撤离 → 稳定',font=font(22),fill='#17384A')
        draw.text((16,45),f'真实仿真 RGB · {record["episode"]["physics_hz"]} Hz 物理 · 10 Hz 控制 · 采集教师 · 回合 {seed}',font=font(16),fill='#526875')
        for j,(x,label) in enumerate([(16,'全局视角 / Global RGB'),(536,'腕部视角 / Wrist RGB')]):
            draw.rounded_rectangle((x,80,x+512,112),radius=4,fill='#17384A' if j==0 else '#167F80')
            draw.text((x+10,84),label,font=font(17),fill='white')
            image.paste(Image.fromarray(raw[i,j].transpose(1,2,0)),(x,118))
        draw.text((16,640),f'仿真时间 {i/10:.1f}/{record["simulation_duration_s"]:.1f} s  |  原始帧 {i+1}/{len(raw)}  |  方块 50 µm',font=font(16),fill='#526875')
        return np.asarray(image)
    target=OUT/('task2_complete_grasp_place_'+seed+'.mp4');log=target.with_suffix('.encoding.log')
    args=[imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','warning','-y','-f','rawvideo',
        '-pixel_format','rgb24','-video_size',f'{W}x{H}','-framerate','10','-i','pipe:0','-an',
        '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p','-threads','2','-movflags','+faststart',str(target)]
    with log.open('wb') as errors:
        p=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=errors)
        try:
            for i in range(len(raw)):p.stdin.write(frame(i).tobytes())
        finally:p.stdin.close()
        assert p.wait(timeout=90)==0,log.read_text(errors='replace')
    cap=cv2.VideoCapture(str(target));count=0
    while cap.read()[0]:count+=1
    cap.release();assert count==len(raw)
    record.update(video=str(target.resolve()),decoded_frames=count,video_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    (OUT/(seed+'.manifest.json')).write_text(json.dumps(record,indent=2),encoding='utf-8')
    if not (OUT/'VIDEO_MANIFEST.json').exists():(OUT/'VIDEO_MANIFEST.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    Image.fromarray(frame(0)).save(OUT/('preview-'+seed+'.png'))
    print(json.dumps(dict(video=str(target.resolve()),episode=seed,actual_actions=record['actual_actions'],success=True)))
    return True

if __name__=='__main__':export()
