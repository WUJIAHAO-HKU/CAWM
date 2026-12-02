"""QA images from an unfinished actual control; never a success video."""
from pathlib import Path
import json
import cv2,torch,numpy as np
from render_model_visualization_v129 import (rgb_canvas,points_from_belief,rgb_graph,
    graph_panel,hidden_panel,contact_inset,arr,path,label,plate,GOLD,TEAL,GRAY,WHITE)
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
root=S/'jobs/M0-public-stop-recorded-v128-development-H10/seed2026112101'
out=Path(__file__).parent/'actual-overlay-preview-v129';out.mkdir(exist_ok=True)
control=2
obs=torch.load(root/('public-observation-%03d.pt'%control),weights_only=True,map_location='cpu')
trace=torch.load(root/'model-visualization'/('model-%03d.pt'%control),weights_only=True,map_location='cpu')
belief=trace['belief'];obj=points_from_belief(belief)['object_position_m']
im,k,pose,size=rgb_canvas(obs,control,'DEVELOPMENT PREVIEW / visual contact belief')
rgb_graph(im,obs,belief,k,pose,size);contact_inset(im,obj,k,pose,size)
graph_panel(im,belief);hidden_panel(im,belief,'actual posterior update')
cv2.imwrite(str(out/'actual-belief-preview.png'),im)
im,k,pose,size=rgb_canvas(obs,control,'DEVELOPMENT PREVIEW / imagined trajectories')
bank=[r for r in trace['rollouts'] if r['actions'].shape[0]>1][-1]
planner=trace['planner_record']['planner'];entry=planner['iterations'][-1];score=np.array(entry['scores']);best=int(np.argmax(score))
for index,points in enumerate(arr(bank['object_position_m'])):
 color=GOLD if index==best else TEAL if arr(bank['step_validity'])[index].all() else GRAY
 for v in range(2):path(im,np.vstack(([obj],points)),k[v],pose[v],size,(v*960,80),color,4 if index==best else 2)
chosen=np.array(planner['returned_sequence'])
selected=[r for r in trace['rollouts'] if r['actions'].shape[0]==1 and tuple(r['actions'].shape[1:])==chosen.shape and np.allclose(arr(r['actions'])[0],chosen,atol=1e-7,rtol=0)]
if selected:
 for v in range(2):path(im,np.vstack(([obj],arr(selected[-1]['object_position_m'])[0])),k[v],pose[v],size,(v*960,80),WHITE,5)
contact_inset(im,obj,k,pose,size)
for v in range(2):
 plate(im,(v*960+20,800,900,180));label(im,'Gold: highest-score sample | White: returned MPPI sequence',(v*960+40,840),.52)
 label(im,'Actual recorded model futures, +0.1 to +0.5 s',(v*960+40,880),.58,TEAL,2)
 label(im,'Incomplete development trial; success still pending',(v*960+40,922),.55)
cv2.imwrite(str(out/'actual-imagination-preview.png'),im)
result=dict(control=control,actual_GRU_shape=list(belief['hidden'].shape),
 contact_probability=arr(belief['physical']['contact_probability']).tolist(),
 graph_nodes_shape=list(belief['graph_nodes'].shape),graph_edges_shape=list(belief['graph_edges'].shape),
 actual_rollout_calls=len(trace['rollouts']),candidate_shape=list(bank['object_position_m'].shape),
 world_projection_camera_order=['fixed_detail','wrist'],task_success_claimed=False)
(out/'ACTUAL_OVERLAY_QA.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
