"""CPU-only QAT construction/profile audit with the actual interim400 teacher.

This is not the registered600-teacher calibration and commits no optimizer step.
"""
from pathlib import Path
import argparse,hashlib,json,sys,time,traceback
D=Path(__file__).resolve().parent;B=Path('/opt/qawm-contact');F=D.parent/'rigid-position600-v182'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 q=p.with_suffix('.pending');q.write_text(json.dumps(v,indent=2));q.replace(p)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);a,_=parser.parse_known_args()
 out=Path(a.output);out.mkdir(parents=True,exist_ok=True);started=time.time()
 cfg=json.loads((F/'PROTOCOL.json').read_text());export=json.loads((F/'exports/M0/H1/EXPORT.json').read_text())
 cp=Path(export['checkpoint']['path']);assert sha(cp)==export['checkpoint']['sha256']
 parent=json.loads((D.parent/'fixed10-grasp-repaired-v2/QAT-fixed10-v44/PREPARED_CHAIN_CONTRACT_V56.json').read_text())
 source=Path(parent['source']);manifest=json.loads((source/'source-manifest.json').read_text())
 for name,digest in manifest['files'].items():assert sha(source/name)==digest,name
 sys.path.insert(0,str(source))
 import torch
 torch.set_num_threads(1);torch.manual_seed(0)
 assert not torch.cuda.is_initialized()
 from full_model import restore_full_model,InvalidPhysicalTrainingChain
 from profiles import prepare_switchable,set_precision_profile,calibration_mode,scale_report,master_digest
 from matched_contact_observer_install import install as install_observer
 from objectives import bind_formal_score
 bind_formal_score(str(source/'planning_score.py'),sha(source/'planning_score.py'))
 payload=torch.load(cp,map_location='cpu',weights_only=True)
 assert payload['resume']['phase_updates']==dict(grounding=0,H1=200,H5=100,H10=100)
 def make(observe=True):
  m=restore_full_model(payload,runtime_path=parent['runtime'],runtime_sha256=parent['runtime_sha256'],device='cpu',backend='tensor')
  if observe:install_observer(m)
  return m.eval()
 teacher=make()
 for p in teacher.parameters():p.requires_grad_(False)
 before={k:v.clone() for k,v in teacher.state_dict().items()}
 student=make(observe=False);prepare_switchable(student);install_observer(student);student.eval()
 assert all(p.device.type=='cpu' for p in student.parameters())
 original_digest=master_digest(student)
 names={name:sum(p.numel() for p in m.parameters()) for name,m in [('teacher',teacher),('student',student)]}
 assert names['teacher']==names['student']==1098888
 from joint_data import PublicJointEpisodes
 from joint_objective import batch_windows
 from training import teacher_bundle,CommonBatchRejected
 data_cfg=cfg['data']['manifests']
 data=PublicJointEpisodes(data_cfg['dataset']['path'],data_cfg['dataset']['sha256'],data_cfg['labels']['path'],data_cfg['labels']['sha256'],data_cfg['quality']['path'],data_cfg['quality']['sha256'],events=data_cfg['events']['path'],event_sha=data_cfg['events']['sha256'])
 index={e['entry']['episode_id']:e for e in data.episodes}
 cases=[('202611040002',17),('202611040020',33),('202611040006',19),('202611040001',11)]
 batch=batch_windows([(index[e],i) for e,i in cases],3,1)
 save(out/'status.json',dict(phase='teacher_CPU_H1_preflight',epoch=time.time(),actual_optimizer_updates=0))
 reference=teacher_bundle(teacher,batch,3,1,'cpu',InvalidPhysicalTrainingChain)
 set_precision_profile(student,'W8A8');calibration_mode(student,True)
 calibrated=teacher_bundle(student,batch,3,1,'cpu',InvalidPhysicalTrainingChain)
 calibration_mode(student,False)
 scales=scale_report(student,require_calibrated=True)
 profiles={}
 for profile in ['FP16','W8A8']:
  set_precision_profile(student,profile)
  save(out/'status.json',dict(phase='student_CPU_H1_preflight',profile=profile,epoch=time.time(),actual_optimizer_updates=0))
  try:
   result=teacher_bundle(student,batch,3,1,'cpu',InvalidPhysicalTrainingChain)
   profiles[profile]=dict(passed=True,validity=result['prediction'].step_validity.tolist(),
    maximum_position_difference_m=float((result['prediction'].object_position_m-reference['prediction'].object_position_m).abs().max()),
    geometry_valid=result['belief'].geometry_valid.tolist(),velocity_valid=result['belief'].velocity_valid.tolist())
  except CommonBatchRejected as error:
   profiles[profile]=dict(passed=False,reason=str(error),details=error.details)
 assert original_digest==master_digest(student),'Calibration/profile checks changed master weights'
 assert all(torch.equal(v,teacher.state_dict()[k]) for k,v in before.items()),'Frozen teacher changed'
 assert int(student.qat_optimizer_steps)==0 and not torch.cuda.is_initialized()
 report=dict(schema='qawm-repaired400-QAT-CPU-startup-preflight-v195-r2',phase='complete',checkpoint=export['checkpoint'],
  actual_teacher_counts=payload['resume']['phase_updates'],registered600_teacher_substituted=False,
  profiles=profiles,all_profiles_valid=all(v['passed'] for v in profiles.values()),logical_parameters=names,
  teacher_and_master_weights_unchanged=True,actual_optimizer_updates=0,CUDA_initialized=False,
  physical_solver_type=type(teacher.physics).__name__,quantized_operators=student._qat_metadata['quantized_operators'],
  calibration_scope='One existing B4 H1 training window, CPU engineering audit only; not final600-teacher calibration',
  cases=cases,scale_report=scales,source_manifest_sha256=sha(source/'source-manifest.json'),
  numerical_protocol_sha256=sha(F/'PROTOCOL.json'),elapsed_s=time.time()-started)
 save(out/'REPORT.json',report);save(out/'status.json',dict(phase='complete',all_profiles_valid=report['all_profiles_valid'],actual_optimizer_updates=0,epoch=time.time()))
 print(json.dumps({k:v for k,v in report.items() if k not in ['scale_report','quantized_operators']}),flush=True)

if __name__=='__main__':main()
