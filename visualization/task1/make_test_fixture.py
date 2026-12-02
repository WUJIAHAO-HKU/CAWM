"""Generate a tiny, explicitly synthetic I/O fixture. Not experimental data."""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import cv2
from task1_visualize import InferenceRecorder
from recording_helpers import contact_belief, candidate_rollout, matched_precision_probe

def create(directory):
    checkpoint=hashlib.sha256(b'TEST FIXTURE - no model checkpoint').hexdigest()
    meta={'run_id':'synthetic-io-test','data_origin':'test_fixture','checkpoint_sha256':checkpoint,
          'latency_ms_scope':'Synthetic test number, not measured','peak_memory_mib_scope':'Synthetic test number, not measured'}
    k=np.repeat(np.array([[[450.,0,240.],[0,450.,160.],[0,0,1.]]]),2,axis=0)
    c=np.repeat(np.eye(4)[None],2,axis=0);c[1,0,3]=1e-4
    with InferenceRecorder(directory,meta) as log:
        for i in range(13):
            t=i/10
            rgb=np.zeros((2,320,480,3),np.uint8)
            for v in range(2):
                rgb[v]=[44,56,67]
                cv2.rectangle(rgb[v],(10,235),(470,290),(80,95,105),-1)
                x=240-45*v;cv2.rectangle(rgb[v],(x-6,70+i*3),(x+6,200+i*3),(200,210,210),-1)
                cv2.ellipse(rgb[v],(x,245),(27,10),0,0,360,(20,25,30),-1)
                cv2.putText(rgb[v],'TEST FIXTURE',(20,30),cv2.FONT_HERSHEY_SIMPLEX,.6,(245,200,120),1)
            fid=log.frame(t,rgb,k,c)
            if i not in (0,6):continue
            start=np.array([0.,0.,.001]);nodes=np.array([start,[-30e-6,0,.001],[30e-6,0,.001],[0,80e-6,.001]])
            b=contact_belief(np.sin(np.arange(128)/10+t),[.8,.6,.1+i*.1],nodes)
            paths=np.zeros((4,5,3))
            for n in range(4):paths[n]=start+np.arange(1,6)[:,None]*[(-1.5+n)*2e-6,4e-6,0]
            r=candidate_rollout(object_paths_m=paths,object_start_m=start,scores=[2.,4.,-np.inf,1.],
                feasible=[True,True,False,True],selected_index=1,prediction_dt_s=.1,
                tool_paths_m=paths+[0,-50e-6,0],tool_start_m=start+[0,-50e-6,0],
                weighted_object_path_m=paths[1]*.8+paths[0]*.2,weighted_feasible=True,
                candidate_actions=np.zeros((4,5,5)))
            configs=[{'precision':'FP32','H':5,'K':4},{'precision':'FP16','H':5,'K':4},{'precision':'W8A8','H':5,'K':4}]
            budget={**configs[1],'source':'fixed_config','latency_ms':12.3,'peak_memory_mib':256.,
                    'utilities':[.2,.8,.3],'configs':configs,'feasible':[True,True,False],'selected_config':1}
            hidden=np.sin(np.arange(16*128).reshape(16,128)/83+t)
            probe=matched_precision_probe(outputs={'FP32':hidden,'FP16':hidden+np.cos(hidden)*.0001,'W8A8':hidden+np.sin(hidden+.2)*.01},
                matched_inputs={'fixture_inputs':np.zeros((16,5))},weights_sha256=checkpoint,
                backends={'FP16':'SYNTHETIC TEST ARRAY','W8A8':'SYNTHETIC TEST ARRAY'})
            log.inference(frame_id=fid,t_s=t,available_t_s=t+.2,executed_action=np.zeros(5),belief=b,rollout=r,budget=budget,probe=probe)
    return Path(directory)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();create(a.output);print('TEST fixture created:',a.output)
