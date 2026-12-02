"""Actual RGB frame recording only; no synthetic interpolation or truth overlays."""
from pathlib import Path
import datetime
import errno
import fcntl
import hashlib
import json
import re
import subprocess
import time
import numpy as np


def _safe(value):
    return re.sub(r'[^A-Za-z0-9_.-]+','-',str(value)).strip('-')[:100]


class TestVideoRecorder:
    def __init__(self,root,run_id,source_hashes,scene_manifest,view_labels=None):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.run_id=_safe(run_id);self.source_hashes=source_hashes;self.scene_manifest=scene_manifest
        self.view_labels=tuple(view_labels or ('WRIST','FIXED OBLIQUE'))
        if len(self.view_labels)!=2:raise ValueError('Exactly two camera labels required')
        self.counter=0;self.current=None;self.process=None;self.stream=None;self.stderr=None
        self.frames=0;self.records=[];self.phase=None

    def start(self,phase,sample_hz=10.,playback_fps=10.):
        self.close_clip()
        self.counter+=1;self.phase=str(phase);self.frames=0
        name=f'{self.run_id}--{self.counter:02d}--{_safe(phase)}'
        self.current=dict(run_id=self.run_id,phase=self.phase,name=name,
            video=str(self.root/(name+'.mp4')),frames_metadata=str(self.root/(name+'.frames.jsonl')),
            metadata=str(self.root/(name+'.json')),frames=0,status='recording',
            source='actual Isaac RTX RGB camera captures; no interpolation',
            layout='left: '+self.view_labels[0]+'; right: '+self.view_labels[1],
            sample_hz=float(sample_hz),playback_fps=float(playback_fps),
            declared_slowdown=float(sample_hz/playback_fps),
            source_hashes=self.source_hashes,scene_manifest=self.scene_manifest,
            started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        if Path(self.current['metadata']).exists() or Path(self.current['video']).exists():
            raise FileExistsError('Preserve previous recording: '+name)
        self._metadata()

    def _metadata(self):
        if self.current:
            self.current['frames']=self.frames
            path=Path(self.current['metadata']);tmp=path.with_suffix('.json.tmp')
            tmp.write_text(json.dumps(self.current,indent=2))
            for attempt,delay in enumerate((0.,.25,.75,1.5)):
                if delay:time.sleep(delay)
                try:
                    tmp.replace(path)
                    return
                except OSError as exc:
                    if exc.errno not in (errno.EIO,errno.ESTALE,errno.ETIMEDOUT) or attempt==3:
                        raise

    def capture(self,rgb,*,episode_id,step,physics_tick,sim_time_s):
        if self.current is None:self.start('unlabeled-test')
        rgb=np.asarray(rgb)
        if rgb.ndim!=4 or rgb.shape[0]!=2 or rgb.shape[-1]!=3 or rgb.dtype!=np.uint8:
            raise ValueError('Recorder requires two actual uint8 RGB views')
        frame=np.ascontiguousarray(np.concatenate([rgb[0],rgb[1]],axis=1))
        # Visible labels are metadata overlays, never synthetic scene pixels.
        from PIL import Image,ImageDraw
        canvas=Image.fromarray(frame);draw=ImageDraw.Draw(canvas)
        draw.rectangle((0,0,frame.shape[1],38),fill=(0,0,0))
        draw.text((6,3),self.view_labels[0]+' | '+self.phase,fill=(255,255,255))
        draw.text((rgb.shape[2]+6,3),self.view_labels[1],fill=(255,255,255))
        draw.text((6,20),f'sim {sim_time_s:.6f}s | playback {self.current["declared_slowdown"]:g}x slower | actual rendered frames',fill=(255,255,255))
        frame=np.ascontiguousarray(np.asarray(canvas))
        if self.process is None:
            import imageio_ffmpeg
            height,width=frame.shape[:2]
            self.current.update(width=width,height=height,camera_view_shape=list(rgb.shape[1:]))
            self.stderr=open(self.root/(self.current['name']+'.ffmpeg.log'),'wb')
            self.process=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-loglevel','warning',
                '-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}',
                '-r',str(self.current['playback_fps']),'-i','pipe:0','-an','-c:v','libx264',
                '-preset','ultrafast','-crf','20','-pix_fmt','yuv420p','-g','10',
                '-movflags','+frag_keyframe+empty_moov+default_base_moof',self.current['video']],
                stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=self.stderr)
            self.stream=open(self.current['frames_metadata'],'x',buffering=1)
        if self.process.poll() is not None:raise RuntimeError('Video encoder exited before capture')
        self.process.stdin.write(frame.tobytes());self.process.stdin.flush()
        stamp=dict(frame=self.frames,episode_id=int(episode_id),control_step=int(step),
            physics_tick=int(physics_tick),sim_time_s=float(sim_time_s),phase=self.phase,
            captured_wall_time=time.time(),raw_rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
        self.stream.write(json.dumps(stamp)+'\n');self.frames+=1

    def close_clip(self,error=None):
        if self.current is None:return
        encoder_error=None
        if self.process is not None:
            try:
                self.process.stdin.close()
                code=self.process.wait(timeout=45)
                if code:encoder_error=f'ffmpeg exit {code}'
            except Exception as exc:
                encoder_error=repr(exc)
                if self.process.poll() is None:self.process.terminate();self.process.wait(timeout=10)
            finally:
                self.stream.close();self.stderr.close()
                self.process=self.stream=self.stderr=None
        self.current.update(status='partial_failure' if error or encoder_error else ('complete' if self.frames else 'no_frames'),
            error=error or encoder_error,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        self._metadata();self.records.append(self.current.copy())
        lock_root=Path('/tmp/qawm-video-index-locks');lock_root.mkdir(exist_ok=True)
        lock_path=lock_root/(hashlib.sha256(str(self.root.resolve()).encode()).hexdigest()+'.lock')
        with lock_path.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            with (self.root/'index.jsonl').open('a') as index:
                index.write(json.dumps(self.current)+'\n');index.flush()
            fcntl.flock(lock,fcntl.LOCK_UN)
        index_md=self.root/'INDEX.md'
        with lock_path.open('a') as lock, index_md.open('a') as markdown:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if markdown.tell()==0:markdown.write('# Contact scene test videos\n\nAll clips use actual rendered frames. Left=wrist; right=fixed oblique. Fast physics is explicitly slowed, without interpolation. Earlier tests only have still images, not retrospective video.\n\n| Run / probe | Video | Frames | Playback slowdown | Status |\n|---|---|---:|---:|---|\n')
            markdown.write(f'| {self.run_id} / {self.phase} | [{self.current["name"]}.mp4]({self.current["name"]}.mp4) | {self.frames} | {self.current["declared_slowdown"]:g}x | {self.current["status"]} |\n')
            markdown.flush();fcntl.flock(lock,fcntl.LOCK_UN)
        self.current=None

    def close(self,error=None):self.close_clip(error)
