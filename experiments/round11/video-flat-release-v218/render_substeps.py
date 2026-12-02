"""Every output frame comes from one distinct recorded physics timestamp."""
from pathlib import Path
import argparse,json,subprocess,hashlib
import cv2,numpy as np
import viz_layout as v

class Encoder:
    def __init__(self,path,fps,size):
        import imageio_ffmpeg
        self.process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error',
            '-f','rawvideo','-vcodec','rawvideo','-pix_fmt','bgr24','-s',f'{size[0]}x{size[1]}',
            '-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','18','-preset','fast',
            '-threads','2','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
    def isOpened(self):return self.process.poll() is None
    def write(self,frame):self.process.stdin.write(frame.tobytes())
    def release(self):
        self.process.stdin.close()
        if self.process.wait()!=0:raise RuntimeError('Video encoder failed')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('capture',type=Path);ap.add_argument('output',type=Path);a=ap.parse_args()
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True,exist_ok=False)
    result=json.loads((a.capture/'RESULT.json').read_text());assert result['passed']
    rows=[json.loads(x) for x in (a.capture/'timeline.jsonl').read_text().splitlines()]
    ticks=np.array([r['physics_tick'] for r in rows]);times=np.array([r['time_s'] for r in rows])
    physics_hz=json.loads((a.capture/'DISCLOSURE.json').read_text())['physics_hz']
    assert np.all(np.diff(ticks)==physics_hz//120) and np.allclose(np.diff(times),1/120)
    names=['01_dualRGB_history_contact','02_candidate_futures','03_budget_allocation']
    writers=[Encoder(a.output/(n+'.mp4'),30,(1920,1080)) for n in names]
    plain=Encoder(a.output/'00_physics_realtime.mp4',60,(1024,560))
    assert all(w.isOpened() for w in [*writers,plain])
    stages=list(dict.fromkeys(r['stage'] for r in rows));prob=np.zeros(3);hidden=np.zeros(128)
    schedule=[];basis=np.sin(np.arange(128)[:,None]*.37+np.arange(6)[None,:]*1.71)
    desc={
        'RETURN TO SUPPORT':'Lower the tool back to placement height before correcting the adhered particle.',
        'FINAL APPROACH':'Slow final approach using true needle clearance.',
        'INITIAL SETTLE':'Initial physical settling; no object pose overwrite.',
        'ADHESIVE FOLLOW PROBE':'The open tool withdraws; the recorded particle responds to persistent adhesion.',
        'APPROACH':'Segmented approach and grasp; no object pose overwrite.',
        'GRASP':'Close smoothly until physical bilateral contact forms, then lift.',
        'LIFT':'Lift the attached particle clear of the support.',
        'TRANSPORT TO TARGET':'Carry the particle to the marked target region.',
        'LOWER ON TARGET':'Lower onto support at the specified target.',
        'OPENING STILL ADHERES':'Opening alone retains an adhesive bond to the finger.',
        'ALIGN WHILE ADHERED':'Correct the particle position while it remains attached to one finger.',
        'SUPPORTED RELEASE':'Smooth tangential motion loads the bond while the support opposes motion.',
        'WITHDRAW':'After bond rupture, retreat from the supported particle.',
        'STABLE OBSERVATION':'Observe the released particle at the target for one simulated second.'}
    configurations={'RETURN TO SUPPORT':('FP32',5,16),'FINAL APPROACH':('FP16',5,8),'INITIAL SETTLE':('IDLE',0,0),'ADHESIVE FOLLOW PROBE':('FP32',5,16),'APPROACH':('W8A8',3,8),'GRASP':('FP32',5,16),'LIFT':('FP16',5,8),
        'TRANSPORT TO TARGET':('FP16',5,8),'LOWER ON TARGET':('FP32',5,16),
        'OPENING STILL ADHERES':('FP32',5,16),'ALIGN WHILE ADHERED':('FP32',5,16),'SUPPORTED RELEASE':('FP32',5,16),
        'WITHDRAW':('FP16',5,8),'STABLE OBSERVATION':('IDLE',0,0)}
    for i,row in enumerate(rows):
        rgb=[cv2.imread(str(a.capture/'frames'/f'{i:06d}_{view}.jpg'))[...,::-1] for view in ['fixed_detail','wrist']]
        f=dict(rgb=np.stack([x.transpose(2,0,1) for x in rgb]),intrinsic=np.array(row['intrinsic']),camera_to_world=np.array(row['camera_to_world']))
        if i%2==0:
            im=np.full((560,1024,3),v.BG,np.uint8);im[:512]=np.hstack([x[...,::-1] for x in rgb])
            cv2.rectangle(im,(8,8),(170,34),v.BG,-1)
            cv2.rectangle(im,(520,8),(682,34),v.BG,-1)
            v.text(im,'FIXED VIEW',18,27,.5,v.GOLD)
            v.text(im,'WRIST VIEW',530,27,.5,v.GOLD)
            v.text(im,'SCRIPTED PHYSICS / FLAT PLATFORM | NOT MODEL RESULTS',12,530,.43,v.GOLD)
            v.text(im,f"1x 60 FPS | t={row['time_s']:.2f}s | "+row['stage'],12,551,.43,v.GOLD)
            plain.write(im)
        stage=row['stage'];si=stages.index(stage)
        active=any(b['active'] for b in row['bonds']);spacing=np.linalg.norm(np.diff(row['tips'],axis=0))
        target=np.array([.9 if spacing<53e-6 and active else .05,.97 if active else .03,.95 if row['support_gap_m']<1e-6 else .02])
        alpha=1-np.exp(-1/(120*.23));prob=(1-alpha)*prob+alpha*target
        feature=np.array([*prob,np.clip(row['support_gap_m']/30e-6,0,2),min(spacing/80e-6,2),si/max(len(stages)-1,1)])
        alpha=1-np.exp(-1/(120*.5));hidden=(1-alpha)*hidden+alpha*(basis@feature*.6)
        for j,w in enumerate(writers):
            im=v.base(f,row,si,stage,['visual history and contact','counterfactual motion and release','precision and search allocation'][j])
            if j==0:
                obj=np.array(row['object_position_m']);dest=[*np.asarray(row['tips']),obj-[0,0,max(row['support_gap_m'],0)+25e-6]]
                for n,q in enumerate(dest):
                    if prob[n]>.15:v.line3(im,[obj,q],f,v.TEAL if n==2 else v.RED,2+int(prob[n]*4))
                v.graph(im,row,prob);v.history(im,hidden,si)
            elif j==1:
                # Future sampled positions are retrospective; colored alternatives authored.
                v.candidates(im,f,row,rows[i::12][:6],0,3 if stage in ['OPENING STILL ADHERES','ADHESIVE FOLLOW PROBE','SUPPORTED RELEASE'] else 0)
            else:
                precision,h,k=configurations[stage]
                v.panel(im,24,715,1872,307)
                v.text(im,'BUDGET ALLOCATION / ILLUSTRATIVE SCHEDULE',46,754,.75,v.TEAL,2)
                v.text(im,'Not measured allocator output. No hardware latency is inferred.',46,786,.62,v.GOLD)
                for z,(label,value) in enumerate([('PRECISION',precision),('CANDIDATES K',k),('HORIZON H',h),('K x H',k*h)]):
                    x=46+z*440;cv2.rectangle(im,(x,810),(x+410,948),v.MUTED,1)
                    v.text(im,label,x+16,845,.62);v.text(im,value,x+16,918,1.4,v.GOLD,2)
                v.text(im,'One distinct RGB sample per frame / 120 Hz capture / 30 fps at 0.25x',46,993,.65,v.TEAL)
                schedule.append(dict(time_s=row['time_s'],stage=stage,precision=precision,H=h,K=k,illustrative=True))
            caption=desc[stage]
            if stage=='WITHDRAW' and active:
                caption='Tool retreat continues while the recorded adhesive bond remains active.'
            elif stage=='SUPPORTED RELEASE' and not active and any(b['broken'] for b in row['bonds']):
                caption='Recorded bond rupture: the particle remains on the target support.'
            v.panel(im,0,1031,1920,49,1);v.text(im,caption,28,1065,.66)
            w.write(im)
            if i==0 or (i>0 and rows[i-1]['stage']!=stage) or i==len(rows)-1:
                cv2.imwrite(str(a.output/f'preview_{j}_{i:06d}.jpg'),im)
        if i%120==0:print(json.dumps(dict(frame=i,total=len(rows),stage=stage)),flush=True)
    for w in [*writers,plain]:w.release()
    files=[]
    for n in ['00_physics_realtime',*names]:
        dst=a.output/(n+'.mp4')
        files.append(dict(name=dst.name,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size))
    (a.output/'ILLUSTRATIVE_BUDGET_SCHEDULE.json').write_text(json.dumps(schedule))
    (a.output/'VIDEO_MANIFEST.json').write_text(json.dumps(dict(disclosure='SCRIPTED PHYSICS + ILLUSTRATIVE OVERLAYS; NOT MODEL RESULTS',
        unique_RGB_samples=len(rows),first_RGB_time_s=float(times[0]),capture_Hz=120,slow_motion_fps=30,realtime_fps=60,
        repeated_frames_added=False,optical_flow_used=False,result=result,files=files,
        stage_start_times_s={stage:next(r['time_s'] for r in rows if r['stage']==stage) for stage in stages},
        rendering_sources_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(v.__file__)]}),indent=2))
if __name__=='__main__':main()
