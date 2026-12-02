"""Repair SDK launch and add read-only development video capture."""
from pathlib import Path
import hashlib,json,os,shlex,shutil,signal,subprocess,sys,time,traceback
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
OLD=S/'public-stop-v126';F=S/'public-stop-recorded-v128'
P=S/'package-public-stop-recorded-v128';ROOT=Path('/opt/data/private/qawm_assembly')
PY=str(ROOT/'envs/isaac-glibc235/bin/python')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,x):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(x,indent=2));q.replace(p)
def stop_cpu(pid,token):
 proc=Path('/proc')/str(pid)
 if not proc.exists():return
 command=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
 if not command:return
 assert token in command,command
 assert not (proc/'task'/str(pid)/'children').read_text().strip(),'Unexpected active child'
 os.kill(pid,signal.SIGTERM)
def rebind(value):
 if isinstance(value,dict):
  if set(value)=={'path','sha256'}:
   if not value['path']:return value
   path=Path(value['path']);new=Path(str(path).replace(str(OLD),str(F)).replace(str(S/'package-public-stop-v126'),str(P)))
   if new!=path and new.exists():return dict(path=str(new),sha256=sha(new/'source-manifest.json')) if new.is_dir() else bind(new)
   return value
  return {k:rebind(v) for k,v in value.items()}
 if isinstance(value,list):return [rebind(v) for v in value]
 return value
def main():
 F.mkdir(exist_ok=True)
 if (F/'START.json').exists():print(json.dumps(read(F/'START.json')));return
 active=read(S/'ACTIVE_EVALUATION_FAMILY.json');assert active['path']==str(OLD)
 assert not read(OLD/'PUBLISHER_STATUS.json')['published']
 for seed in [2026112101,2026112102]:
  record=read(S/'jobs/M0-public-stop-v126-development-H10'/('seed'+str(seed))/'PAIRED_ATTEMPT.json')
  assert record['executed_controls']==0 and record['worker_exit_code']==1
 if (F/'ACTIVATION_ERROR.json').exists():(F/'ACTIVATION_ERROR.json').rename(F/('ACTIVATION_ERROR_PREVIOUS_%d.json'%time.time()))
 if P.exists():
  assert active['package']['path']!=str(P),'Never rebuild an assigned package'
  P.rename(P.with_name(P.name+'-unactivated-%d'%time.time()))
 shutil.copytree(S/'package-public-stop-v126',P,ignore=shutil.ignore_patterns('__pycache__'))
 for name in ['record_model_visualization_v128.py','render_model_visualization_v128.py']:
  shutil.copy2(F/name,P/name)
 source=(P/'run_diagnostic_native.py').read_text()
 source=source.replace("        import torch\n","        recorder=None\n        if plan['split']=='development':\n            from record_model_visualization_v128 import install as install_visual_receipts\n            recorder=install_visual_receipts(package,out/'model-visualization')\n        import torch\n",1)
 source=source.replace('            try:\n                action,record=real_act(observation)',"            if recorder is not None:recorder['begin'](bridge.control)\n            try:\n                action,record=real_act(observation)",1)
 source=source.replace('                return action,record',"                if recorder is not None:recorder['finish'](record)\n                return action,record",1)
 source=source.replace('            except Exception as error:\n',"            except Exception as error:\n                if recorder is not None:recorder['finish'](error=repr(error))\n",1)
 source=source.replace('standalone_deployment_latency_claim=True','standalone_deployment_latency_claim=recorder is None,visualization_tensor_capture_enabled=recorder is not None')
 anchor="            trigger_control=record['termination']['trigger_control'])"
 assert source.count(anchor)==1
 source=source.replace(anchor,anchor+"\n        if recorder is not None and record['success']:\n            env=dict(os.environ,CUDA_VISIBLE_DEVICES='')\n            renderer=subprocess.Popen([sys.executable,str(Path(__file__).parent/'render_model_visualization_v128.py'),'--episode',str(out)],env=env,stdout=(out/'video-render.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True)\n            atomic(out/'VIDEO_RENDER_QUEUED.json',dict(pid=renderer.pid,actual_success=True,CPU_only=True))")
 compile(source,str(P/'run_diagnostic_native.py'),'exec');(P/'run_diagnostic_native.py').write_text(source)
 manifest=read(P/'source-manifest.json')
 manifest['files']={p.name:sha(p) for p in sorted(P.glob('*.py'))}
 save(P/'source-manifest.json',manifest);package=dict(path=str(P),sha256=sha(P/'source-manifest.json'))
 # Metrics and public monitor are unchanged. Rebind the immutable family
 # before assigning any of the independent32seeds.
 for name in ['PUBLIC_COMPLETION_CONTRACT.json','CONSTRAINT_CONTRACT.json','INFERENCE_EXECUTOR_CONTRACT.json','final-reset-catalogue.json','final-reset-contract.json']:
  shutil.copy2(OLD/name,F/name)
 metric=rebind(read(OLD/'EVALUATION_ENDPOINT_CONTRACT.json'));metric['engineering_parent']=bind(OLD/'EVALUATION_ENDPOINT_CONTRACT.json');save(F/'EVALUATION_ENDPOINT_CONTRACT.json',metric)
 campaign=rebind(read(OLD/'CAMPAIGN_CONTRACT.json'));save(F/'CAMPAIGN_CONTRACT.json',campaign)
 base=rebind(read(OLD/'BASE_PLAN.json'));base.update(package=package,development_source=package)
 save(F/'BASE_PLAN.json',base)
 # Repeat the actual full-model CPU integration with this exact saved package.
 cpu=rebind(read(OLD/'CPU_TEST_PLAN.json'));cpu.update(package=package,development_source=package)
 save(F/'CPU_TEST_PLAN.json',cpu)
 source=(OLD/'full_model_cpu_integration.py').read_text();(F/'full_model_cpu_integration.py').write_text(source)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
 check=subprocess.run([PY,str(F/'full_model_cpu_integration.py')],env=env,cwd=str(ROOT),stdout=(F/'full-model-cpu.log').open('w'),stderr=subprocess.STDOUT,timeout=240)
 assert check.returncode==0,(F/'full-model-cpu.log').read_text()[-4500:]
 base['static_constraint_integration_proof']=bind(F/'FULL_MODEL_CPU_INTEGRATION.json');save(F/'BASE_PLAN.json',base)
 pilot='M0-public-stop-recorded-v128-development-H10';tags={v:v+'-public-stop-xy10-v128-H10' for v in ['M0','A1','A2','A3']}
 protocol=rebind(read(OLD/'PROTOCOL.json'));protocol.update(development_job=pilot,formal_job_names=tags,source_package=package,engineering_repair='Restore standard SDK shell environment; development-only read-only tensor video capture',previous_zero_control_infrastructure_failures_retained=True)
 save(F/'PROTOCOL.json',protocol)
 for name in ['dual_xy_endpoint_metrics_public_stop_v126.py','public_stop_evaluation_publisher_v126.py']:shutil.copy2(OLD/name,F/name)
 job=S/'jobs'/pilot;job.mkdir()
 previous=S/'jobs/M0-public-stop-v126-development-H10';oldplan=read(previous/'plan.json')
 for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
  if (previous/name).exists():shutil.copy2(previous/name,job/name)
 plan=rebind(oldplan)
 for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol','endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop','static_constraint_integration_proof']:
  plan[key]=base[key]
 for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=bind(job/name)
 plan['executor_agreement_receipt']=str(job/'FIRST_EXECUTOR_AGREEMENT.json');save(job/'plan.json',plan)
 save(job/'DEVELOPMENT_SUPERSEDED.json',dict(reason='Atomic launch preparation'))
 prior=read(OLD/'START.json');stop_cpu(prior['publisher_pid'],'public_stop_evaluation_publisher_v126.py');stop_cpu(prior['native_owner_pid'],'fixed10_native_evaluation_owner_public_stop_v126.py');stop_cpu(prior['quant_followup_pid'],'native_qat_followup_public_stop_v126.py')
 save(previous/'DEVELOPMENT_SUPERSEDED.json',dict(reason='SDK EULA bootstrap EOF before scene/control0; not a measured task failure',all_original_files_and_attempts_retained=True,success=False))
 for name in ['fixed10_native_evaluation_owner_public_stop_v126.py','qat_native_evaluation_owner_public_stop_v126.py']:
  text=(S/name).read_text();text=text.replace("if not current or current.get('phase')=='diagnostic_failure':","if child.returncode!=0 or not current or current.get('phase')=='diagnostic_failure':")
  new=name.replace('v126','v128');compile(text,new,'exec');(S/new).write_text(text)
 text=(S/'native_qat_followup_public_stop_v126.py').read_text().replace('qat_native_evaluation_owner_public_stop_v126.py','qat_native_evaluation_owner_public_stop_v128.py');(S/'native_qat_followup_public_stop_v128.py').write_text(text)
 for quant in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
  assert not list(quant.glob('ASSIGNED-*.json'))
  doc=read(quant/'plan.json');save(quant/'PLAN_BEFORE_RECORDED_V128.json',doc)
  for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol','endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop','static_constraint_integration_proof']:doc[key]=base[key]
  doc.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'));save(quant/'plan.json',doc)
 active.update(path=str(F),package=package,development_job=pilot,formal_job_names=tags,
  endpoint_metric_contract=base['endpoint_metric_contract'],public_completion_contract=base['public_completion_contract'],epoch=time.time())
 save(S/'ACTIVE_EVALUATION_FAMILY.json',active);save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=package,formal_test_requires_repaired_training_provenance=True,reason='Maximum300,public completion+fixed1s; SDK launch repaired; formal timing recording disabled'))
 # Match the established, previously functioning Isaac graphics/runtime shell.
 def launch(script,log):
  command='\n'.join(['cd '+shlex.quote(str(ROOT)),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
   'export LD_LIBRARY_PATH="'+str(ROOT)+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
   'export PYTHONPATH="'+str(ROOT)+':'+str(ROOT)+'/Mini:'+str(ROOT)+'/src"',
   'export QAWM_NATIVE_PYTHON='+shlex.quote(PY),'export OMNI_KIT_ACCEPT_EULA=YES',
   'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
   'unset QAWM_DEVELOPMENT_LEASE_FD TORCH_COMPILE_DISABLE CUDA_VISIBLE_DEVICES',
   'exec '+shlex.quote(PY)+' -u '+shlex.quote(str(script))])
  return subprocess.Popen(['bash','-lc',command],stdout=Path(log).open('ab'),stderr=subprocess.STDOUT,start_new_session=True).pid
 publisher=launch(F/'public_stop_evaluation_publisher_v126.py',F/'publisher.log')
 follow=launch(S/'native_qat_followup_public_stop_v128.py',F/'quant-followup.log')
 (job/'DEVELOPMENT_SUPERSEDED.json').unlink()
 owner=launch(S/'fixed10_native_evaluation_owner_public_stop_v128.py',F/'native-owner.log')
 result=dict(epoch=time.time(),publisher_pid=publisher,native_owner_pid=owner,quant_followup_pid=follow,
  active_family=active,development_video_enabled=True,formal_video_capture_disabled_for_latency=True,
  actual_success_still_pending=True,old_two_zero_control_bootstrap_failures_preserved=True,A100_training_untouched=True)
 save(F/'START.json',result);print(json.dumps(result))
if __name__=='__main__':
 try:main()
 except BaseException as error:
  F.mkdir(exist_ok=True);save(F/'ACTIVATION_ERROR.json',dict(epoch=time.time(),error=repr(error),traceback=traceback.format_exc()));raise
