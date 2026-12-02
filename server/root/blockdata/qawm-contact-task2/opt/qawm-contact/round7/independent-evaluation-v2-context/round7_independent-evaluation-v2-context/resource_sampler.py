"""Separate resource-worker samples; never enabled in primary latency mode."""
import os,subprocess,threading,time
from pathlib import Path


class ResourceSampler:
    def __init__(self,gpu_uuid,interval_s=.1):
        self.uuid=gpu_uuid;self.interval=interval_s;self.samples=[]
        self.stop_event=threading.Event();self.thread=threading.Thread(target=self._run,daemon=True)

    def start(self):self.thread.start();return self

    def _run(self):
        while not self.stop_event.is_set():
            row=dict(epoch=time.time(),PID=os.getpid())
            try:
                status=Path('/proc/self/status').read_text().splitlines()
                row['host_RSS_bytes']=int(next(x.split()[1] for x in status if x.startswith('VmRSS:')))*1024
                value=subprocess.check_output(['nvidia-smi','-i',self.uuid,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5).strip()
                row['NVML_total_device_used_bytes']=int(value)*1024*1024
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True,timeout=5)
                own=[x for x in apps.splitlines() if x.split(',')[0].strip()==self.uuid and x.split(',')[1].strip()==str(os.getpid())]
                row['NVML_own_process_bytes']=int(own[0].split(',')[2])*1024*1024 if own else 0
            except Exception as error:row['sampling_error']=repr(error)
            self.samples.append(row);self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set();self.thread.join(timeout=12)
        if self.thread.is_alive():raise RuntimeError('Resource sampler did not terminate')
        fields=['host_RSS_bytes','NVML_total_device_used_bytes','NVML_own_process_bytes']
        return dict(interval_seconds=self.interval,raw_samples=self.samples,
            observed_peaks={k:max((r[k] for r in self.samples if k in r),default=None) for k in fields},
            sampling_errors=sum('sampling_error' in r for r in self.samples))
