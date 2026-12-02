"""Encode complete recorded RGB episodes with synchronized camera panels."""
from pathlib import Path
import hashlib,json,subprocess
import cv2,imageio_ffmpeg,numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).resolve().parent;D=HERE/'collection-video-20261102'
FONT=Path('C:/Windows/Fonts/msyh.ttc');BOLD=Path('C:/Windows/Fonts/msyhbd.ttc')
font=lambda size,bold=False:ImageFont.truetype(str(BOLD if bold else FONT),size)
FFMPEG=imageio_ffmpeg.get_ffmpeg_exe();W,H=1064,666
sources=json.loads((D/'sources.json').read_text(encoding='utf-8'))
colors=dict(background='#F5F7FA',ink='#17384A',muted='#5B6D79',teal='#167F80',line='#DBE3E9')

def compose(rgb,record,index,slow):
    canvas=Image.new('RGB',(W,H),colors['background']);draw=ImageDraw.Draw(canvas)
    draw.text((20,12),'QAWM-Contact  真实数据采集',font=font(24,True),fill=colors['ink'])
    name='接触运动探索' if record['episode_id']==2026112004 else '宽开度接触探索'
    subtitle=f"{name}  ·  完整回合 {record['episode_id']}  ·  {'0.25× 慢放' if slow else '1× 仿真原速'}"
    draw.text((20,48),subtitle,font=font(17),fill=colors['muted'])
    for view,(x,label) in enumerate([(16,'全局视角 / Global RGB'),(536,'腕部视角 / Wrist RGB')]):
        draw.rounded_rectangle((x,83,x+512,113),radius=5,fill=colors['ink'] if view==0 else colors['teal'])
        draw.text((x+12,86),label,font=font(17,True),fill='white')
        raw=rgb[index,view].transpose(1,2,0)
        # One source pixel maps to one panel pixel. No smoothing or rendering.
        canvas.paste(Image.fromarray(raw),(x,118))
    t=index/record['control_hz'];total=record['simulation_elapsed_s']
    draw.text((18,638),f"仿真时间 {t:.1f} / {total:.1f} s   |   RGB {index+1:02d}/{record['original_frames']}   |   方块边长 50 µm",font=font(15),fill=colors['muted'])
    x0,x1=718,1048;y=649
    draw.rounded_rectangle((x0,y-3,x1,y+3),radius=3,fill=colors['line'])
    draw.rounded_rectangle((x0,y-3,x0+max(6,int((x1-x0)*index/(record['original_frames']-1))),y+3),radius=3,fill=colors['teal'])
    return np.asarray(canvas)

def encode(path,frames,fps):
    log=path.with_suffix('.encoding.log')
    args=[FFMPEG,'-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pixel_format','rgb24',
        '-video_size',f'{W}x{H}','-framerate',str(fps),'-i','pipe:0','-an',
        '-c:v','libx264','-preset','medium','-crf','18','-pix_fmt','yuv420p','-threads','2',
        '-movflags','+faststart',str(path)]
    with log.open('wb') as errors:
        process=subprocess.Popen(args,stdin=subprocess.PIPE,stderr=errors,stdout=subprocess.DEVNULL)
        count=0
        try:
            for frame in frames:
                assert frame.shape==(H,W,3) and frame.dtype==np.uint8
                process.stdin.write(frame.tobytes());count+=1
        finally:process.stdin.close()
        assert process.wait(timeout=90)==0,log.read_text(errors='replace')
    cap=cv2.VideoCapture(str(path));decoded=0;first=last=None
    while True:
        ok,frame=cap.read()
        if not ok:break
        if first is None:first=frame.copy()
        last=frame.copy();decoded+=1
    actual_fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    assert decoded==count and first is not None and last is not None
    assert first.shape==last.shape==(H,W,3)
    return dict(path=str(path.resolve()),encoded_frames=count,decoded_frames=decoded,fps=actual_fps,
        duration_s=decoded/actual_fps,codec='H264',pixel_format='yuv420p',faststart=True,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())

outputs=[]
for record in sources:
    payload=np.load(D/Path(record['exported_file']).name,allow_pickle=False);rgb=payload['rgb']
    assert rgb.shape==(33,2,3,512,512)
    for slow in [True,False]:
        fps=20 if slow else 10;repeats=8 if slow else 1
        def frames():
            for i in range(len(rgb)):
                frame=compose(rgb,record,i,slow)
                for _ in range(repeats):yield frame
        path=D/(f"task2_collection_{record['episode_id']}_"+('quarter_speed' if slow else 'original_speed')+'.mp4')
        result=encode(path,frames(),fps);result.update(episode_id=record['episode_id'],playback_speed=.25 if slow else 1,
            original_sample_frames=len(rgb),frame_indices_preserved_in_order=True,original_frames_omitted=0,
            simulated_elapsed_s=record['simulation_elapsed_s'],interpolated_frames=0,complete_pick_place_success_claimed=False)
        outputs.append(result)
    preview=Image.fromarray(compose(rgb,record,0,True));preview.save(D/(str(record['episode_id'])+'-preview.png'))
    thumbs=Image.new('RGB',(1064*3,666))
    for j,i in enumerate([0,16,32]):thumbs.paste(Image.fromarray(compose(rgb,record,i,True)),(1064*j,0))
    thumbs.resize((1596,333)).save(D/(str(record['episode_id'])+'-contact-sheet.jpg'),quality=94)
report=dict(schema='qawm-faithful-complete-collection-episode-videos-v1',sources=sources,videos=outputs,
    description='Actual original training collection episodes, from initial sample to recorded terminal sample. These are short contact exploration, not a completed successful pick-and-place demonstration.',
    generation='Offline CPU video encoding only; no GPU training or simulator worker interrupted; no generated frames or state replacement')
(D/'video_manifest.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps([dict(path=r['path'],seconds=r['duration_s'],decoded_frames=r['decoded_frames']) for r in outputs],ensure_ascii=False))
