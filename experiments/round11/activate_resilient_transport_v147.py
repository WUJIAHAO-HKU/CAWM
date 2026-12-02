"""Engineering IO repair after the current complete development run; same model."""
from pathlib import Path
import hashlib,json,os,shlex,shutil,signal,subprocess,time,traceback,sys
sys.path.insert(0,str(Path(__file__).parent.parent/'package-transport-contactgate-v142'))
from native_output_io import install as install_output_resilience
install_output_resilience(Path(__file__).parent.parent)
ROOT=Path('/opt/data/private/qawm_assembly')
S=ROOT/'Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance'
OLD=S/'transport-contactgate-v142';OP=S/'package-transport-contactgate-v142'
F=S/'resilient-transport-v147';P=S/'package-resilient-transport-v147'
PY=str(ROOT/'envs/isaac-glibc235/bin/python')
read=lambda p:json.loads(Path(p).read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
bind=lambda p:dict(path=str(p),sha256=sha(p))
def save(p,x):
 p=Path(p);q=p.with_suffix('.pending');q.write_text(json.dumps(x,indent=2));q.replace(p)
def progress(phase,**kw):save(F/'ACTIVATION_STATUS.json',dict(pid=os.getpid(),phase=phase,epoch=time.time(),**kw))
def stop_cpu(pid,token):
 proc=Path('/proc')/str(pid)
 if not proc.exists():return
 cmd=(proc/'cmdline').read_bytes().replace(b'\0',b' ').decode()
 if not cmd:return
 if token not in cmd:return
 assert not (proc/'task'/str(pid)/'children').read_text().strip(),'Unexpected active child'
 os.kill(pid,signal.SIGTERM)
def rebind(value):
 if isinstance(value,dict):
  if set(value)=={'path','sha256'} and value.get('path'):
   old=Path(value['path']);new=Path(str(old).replace(str(OP),str(P)).replace(str(OLD),str(F)))
   if new!=old and new.exists():return dict(path=str(new),sha256=sha(new/'source-manifest.json')) if new.is_dir() else bind(new)
  return {k:rebind(v) for k,v in value.items()}
 if isinstance(value,list):return [rebind(v) for v in value]
 return value
def launch(script,log):
 command='\n'.join(['cd '+shlex.quote(str(ROOT)),'source scripts/local_runtime.sh','source scripts/activate_graphics.sh',
  'export LD_LIBRARY_PATH="'+str(ROOT)+'/Mini/training/graphics:${LD_LIBRARY_PATH:-}"',
  'export PYTHONPATH="'+str(ROOT)+':'+str(ROOT)+'/Mini:'+str(ROOT)+'/src"',
  'export QAWM_NATIVE_PYTHON='+shlex.quote(PY),'export OMNI_KIT_ACCEPT_EULA=YES',
  'export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1',
  'unset QAWM_DEVELOPMENT_LEASE_FD TORCH_COMPILE_DISABLE CUDA_VISIBLE_DEVICES',
  'exec '+shlex.quote(PY)+' -u '+shlex.quote(str(script))])
 return subprocess.Popen(['bash','-lc',command],stdout=Path(log).open('ab'),stderr=subprocess.STDOUT,start_new_session=True).pid
def main():
 F.mkdir(exist_ok=True)
 if (F/'START.json').exists():print(json.dumps(read(F/'START.json')));return
 active=read(S/'ACTIVE_EVALUATION_FAMILY.json');assert active['path']==str(OLD)
 assert not read(OLD/'PUBLISHER_STATUS.json').get('published',[])
 for tag in active['formal_job_names'].values():
  assert not list((S/'jobs'/tag).glob('ASSIGNED-*.json')),'A formal seed has already been assigned'
 if P.exists():
  assert active['package']['path']!=str(P),'Never overwrite an active frozen package'
  P.rename(P.with_name(P.name+'-unactivated-%d'%time.time()))
 shutil.copytree(OP,P,ignore=shutil.ignore_patterns('__pycache__'))
 shutil.copy2(F/'transport_retention_cost_v137.py',P/'transport_retention_cost_v137.py')
 shutil.copy2(F/'transport_horizon_allocator_v140.py',P/'transport_horizon_allocator_v140.py')
 shutil.copy2(F/'planner_transient_io_v146.py',P/'planner_transient_io_v146.py')
 source=(P/'diagnostic_policy.py').read_text()
 anchor="        install_first_check(self,self._reference_physics,plan['executor_agreement_receipt'])"
 assert source.count(anchor)==1
 insertion="        from planner_transient_io_v146 import install as planning_IO_resilience\n        io_spec=json.loads(verify_file(plan['planning_io_contract']).read_text())\n        self._planning_IO_resilience=planning_IO_resilience(self.planner,maximum_retries=io_spec['maximum_retries'])\n"
 source=source.replace(anchor,insertion+anchor,1)
 compile(source,str(P/'diagnostic_policy.py'),'exec');(P/'diagnostic_policy.py').write_text(source)
 # The approved CPU renderer already checks real success and correct camera
 # order. Avoid simultaneously launching the superseded v128 renderer.
 source=(P/'run_diagnostic_native.py').read_text()
 source=source.replace("render_model_visualization_v128.py","render_model_visualization_v129.py")
 source=source.replace("if recorder is not None and record['success']:","if recorder is not None and record['success'] and plan.get('runner_render_enabled',False):")
 (P/'run_diagnostic_native.py').write_text(source)
 shutil.copy2(F/'render_model_visualization_v129.py',P/'render_model_visualization_v129.py')
 # Storage/OS failures remain technical errors, not learned-policy failures.
 episode=(P/'episode_runner_public_stop_v126.py').read_text()
 episode=episode.replace("                except Exception as error:","                except OSError:\n                    raise\n                except Exception as error:",1)
 episode=episode.replace("\n    except Exception as error:","\n    except OSError as error:\n        record.update(outcome='infrastructure_IO_failure',error=repr(error),failure_traceback=__import__('traceback').format_exc())\n        termination['termination_reason']='infrastructure_IO_failure'\n        raise\n    except Exception as error:",1)
 compile(episode,str(P/'episode_runner_public_stop_v126.py'),'exec');(P/'episode_runner_public_stop_v126.py').write_text(episode)
 runner=(P/'run_diagnostic_native.py').read_text()
 runner=runner.replace("failed=True,error=repr(error),","failed=True,error=repr(error),failure_traceback=traceback.format_exc(),",1)
 compile(runner,str(P/'run_diagnostic_native.py'),'exec');(P/'run_diagnostic_native.py').write_text(runner)

 manifest=read(P/'source-manifest.json');manifest['files']={p.name:sha(p) for p in sorted(P.glob('*.py'))}
 manifest['prospective_revision']='Unchanged v142 model/cost/H5-H3rule; bounded pre-action planning IO retry with exact RNG/warm restoration; technical OS error classification'
 save(P/'source-manifest.json',manifest);package=dict(path=str(P),sha256=sha(P/'source-manifest.json'))
 for name in ['PUBLIC_COMPLETION_CONTRACT.json','CONSTRAINT_CONTRACT.json','INFERENCE_EXECUTOR_CONTRACT.json',
              'final-reset-catalogue.json','final-reset-contract.json','EVALUATION_ENDPOINT_CONTRACT.json',
              'dual_xy_endpoint_metrics_public_stop_v126.py','public_stop_evaluation_publisher_v126.py','full_model_cpu_integration.py']:
  shutil.copy2(OLD/name,F/name)
 save(F/'TRANSPORT_RETENTION_CONTRACT.json',dict(schema='qawm-contact-gated-transport-retention-v142',
  settings=dict(weight=10.,height_scale_m=5e-6,transport_xy_scale_m=25e-6,near_contact_scale_m=5e-6,minimum_lift_m=5e-6),
  source=bind(P/'transport_retention_cost_v137.py'),actual_actions_overridden=False,
  architecture_and_checkpoint_unchanged=True,training_and_QAT_objectives_unchanged=True,
  QAT_analysis_requires_base_and_deployed_score=True,all_models_use_common_cost=True,
  inspected_development_only=True,unconsumed_test_seeds=True))
 from planner_transient_io_v146 import unit_checks as IO_checks
 save(F/'PLANNING_IO_CPU_CHECKS.json',IO_checks())
 save(F/'PLANNING_IO_CONTRACT.json',dict(schema='qawm-bounded-planning-IO-v146',maximum_retries=2,
  source=bind(P/'planner_transient_io_v146.py'),policy_and_weights_unchanged=True,all_profiles_same_retry=True,
  errors_journaled_locally=True,all_extra_attempt_time_and_work_reported=True))
 from transport_retention_cost_v137 import unit_checks as cost_checks
 save(F/'CONTACT_GATED_COST_CPU_CHECKS.json',cost_checks())
 from transport_horizon_allocator_v140 import unit_checks,HorizonSettings
 from dataclasses import asdict
 checks=unit_checks();save(F/'HORIZON_ALLOCATION_CPU_CHECKS.json',checks)
 save(F/'HORIZON_ALLOCATOR_CONTRACT.json',dict(schema='qawm-development-horizon-allocation-v140',
  settings=asdict(HorizonSettings()),source=bind(P/'transport_horizon_allocator_v140.py'),
  learned_or_PPO_allocator=False,common_all_models=True,task_actions_overridden=False))
 campaign=rebind(read(OLD/'CAMPAIGN_CONTRACT.json'))
 campaign.update(evaluation_budget=dict(H=5,K=16,I=1,profile='FP32',transport_H=3),execution_revision='original-qualified-executor-v114',
  task_score_amendment='Additional soft predicted unsupported-opening cost; no action script; common across all float/ablation/precision profiles',
  transport_retention_contract=bind(F/'TRANSPORT_RETENTION_CONTRACT.json'),epoch=time.time())
 save(F/'CAMPAIGN_CONTRACT.json',campaign)
 base=rebind(read(OLD/'BASE_PLAN.json'))
 base.update(package=package,development_source=package,transport_retention_contract=bind(F/'TRANSPORT_RETENTION_CONTRACT.json'),
  fixed10_campaign_contract=bind(F/'CAMPAIGN_CONTRACT.json'),intermediate_checkpoint=False,
  full_training_curriculum_completed=True,full_training_stage_complete=True,interim_training_progress=False)
 base['budget']['horizon']=5
 base['horizon_allocator_contract']=bind(F/'HORIZON_ALLOCATOR_CONTRACT.json')
 base['planning_io_contract']=bind(F/'PLANNING_IO_CONTRACT.json')
 base['user_budget_amendment']=dict(horizon=5,transport_horizon=3,candidates=16,iterations=1,architecture_unchanged=True,
  reason='H5 for reach/release; H3 only for predicted held unsupported transport; explicit deterministic development rule, not trainedPPO')
 if 'intermediate_training_export' in base:base['historical_intermediate_training_export']=base.pop('intermediate_training_export')
 save(F/'BASE_PLAN.json',base)
 cpu=rebind(read(OLD/'CPU_TEST_PLAN.json'));cpu.update(package=package,development_source=package,
  transport_retention_contract=base['transport_retention_contract'],fixed10_campaign_contract=base['fixed10_campaign_contract'])
 cpu['planning_io_contract']=base['planning_io_contract'];cpu['horizon_allocator_contract']=base['horizon_allocator_contract'];cpu['budget']['horizon']=5;save(F/'CPU_TEST_PLAN.json',cpu)
 progress('checking_saved_full_model_CPU_integration',package=package)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TORCH_COMPILE_DISABLE='1')
 check=subprocess.run([PY,str(F/'full_model_cpu_integration.py')],cwd=str(ROOT),env=env,
  stdout=(F/'full-model-cpu.log').open('w'),stderr=subprocess.STDOUT,timeout=240)
 assert check.returncode==0,(F/'full-model-cpu.log').read_text()[-4500:]
 base['static_constraint_integration_proof']=bind(F/'FULL_MODEL_CPU_INTEGRATION.json');save(F/'BASE_PLAN.json',base)
 deadline=time.time()+2100
 while time.time()<deadline:
  proof=read(S/'transport-retention-v139/BUDGET_CHECK.json')
  if proof.get('phase')=='requires_repair':raise RuntimeError('Full-model budget check requires repair: '+str(proof.get('error')))
  if proof.get('phase')=='complete':break
  progress('waiting_complete_H3_transport_cost_replay',check_phase=proof.get('phase'));time.sleep(10)
 else:raise TimeoutError('Bounded H3 replay wait expired')
 assert proof['logical_parameters']==1098888
 assert len(proof['cases'])==3 and all(r['candidate_bank']['feasible_count']>0 for r in proof['cases'])
 assert read(F/'CONTACT_GATED_COST_CPU_CHECKS.json')['passed'] is True
 pilot='M0-resilient-transport-v147-development-H10'
 tags={v:v+'-resilient-transport-v147-H10' for v in ['M0','A1','A2','A3']}
 protocol=rebind(read(OLD/'PROTOCOL.json'))
 protocol.update(planning_io_contract=base['planning_io_contract'],IO_unit_proof=bind(F/'PLANNING_IO_CPU_CHECKS.json'),technical_errors_not_task_failures=True,orientation_refiner_not_promoted=True,horizon_allocator_contract=base['horizon_allocator_contract'],H3_branch_replay_reused_for_original_physics_only=True,new_contact_gated_cost_validation=bind(F/'CONTACT_GATED_COST_CPU_CHECKS.json'),learned_PPO_allocator_claimed=False,development_job=pilot,formal_job_names=tags,source_package=package,native_budget=base['budget'],
  score_revision='precision-score-v89-plus-contactgated-retention-v142',training_repeated=False,
  development_replay_proof=bind(S/'transport-retention-v139/BUDGET_CHECK.json'),transport_retention_contract=base['transport_retention_contract'],
  original_execution_equations_retained=True,rejected_fusion_and_compaction_not_installed=True,
  old_interrupted87control_trial_preserved=True,old_current_episode_runs_to_completion=False,
  all_task_score_training_sensing_budget_endpoint_values_unchanged=False,
  engineering_repair='Bounded transactional planningIOretry; same v142 learned model,physics,taskcost,budget and success rule',
  QAT_evaluation_scope='Same deployment cost/budget for float/PTQ/QAT; report base training-score and deployed-score ranking separately')
 save(F/'PROTOCOL.json',protocol)
 job=S/'jobs'/pilot;job.mkdir(exist_ok=False);src=S/'jobs/M0-synchronous-H10'
 for name in ['checkpoint.pt','training-receipt.json','export-source.json']:
  if (src/name).exists():shutil.copy2(src/name,job/name)
 plan=rebind(read(S/'jobs/M0-transport-contactgate-v142-development-H10/plan.json'))
 for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol',
             'endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop',
             'static_constraint_integration_proof','budget','user_budget_amendment','transport_retention_contract','horizon_allocator_contract','planning_io_contract']:
  plan[key]=base[key]
 for key,name in [('checkpoint','checkpoint.pt'),('frozen_training_receipt','training-receipt.json'),('diagnostic_execution_receipt','training-receipt.json')]:plan[key]=bind(job/name)
 plan.update(executor_agreement_receipt=str(job/'FIRST_EXECUTOR_AGREEMENT.json'),intermediate_checkpoint=False,
  full_training_curriculum_completed=True,full_training_stage_complete=True,interim_training_progress=False)
 save(job/'plan.json',plan)
 save(job/'DEVELOPMENT_SUPERSEDED.json',dict(reason='Atomic launch preparation'))
 # Finish both original development attempts; never stop a running robot.
 previous_job=S/'jobs/M0-transport-contactgate-v142-development-H10'
 wait_deadline=time.time()+7*3600
 while time.time()<wait_deadline:
  terminal=all((previous_job/('seed'+str(seed))/'PAIRED_ATTEMPT.json').exists() for seed in [2026112101,2026112102])
  technical=(previous_job/'ENGINEERING_REPAIR_REQUIRED.json').exists()
  if terminal or technical:break
  progress('waiting_current_development_to_finish_without_interruption',prepared_package=package)
  time.sleep(15)
 else:raise TimeoutError('Prior bounded development did not finish')
 progress('activating_prepared_native_family',package=package)
 prior=read(OLD/'START.json')
 stop_cpu(prior['native_owner_pid'],'fixed10_native_evaluation_owner_public_stop_v128.py')
 stop_cpu(prior['publisher_pid'],'public_stop_evaluation_publisher_v126.py')
 stop_cpu(prior['quant_followup_pid'],'native_qat_followup_public_stop_v128.py')
 # Preserve any genuine v142 success renderer and delivery.
 stop_cpu(41637,'watch_transport_v142.py')
 for quant in list((S/'jobs').glob('M0-PTQ-*-H10'))+list((S/'jobs').glob('M0-QAT-*-H10')):
  assert not list(quant.glob('ASSIGNED-*.json'))
  doc=read(quant/'plan.json');save(quant/'PLAN_BEFORE_IO_V147.json',doc)
  for key in ['package','development_source','policy','diagnostic_policy','endpoint_evaluator','endpoint_protocol',
              'endpoint_metric_contract','public_completion_contract','fixed10_campaign_contract','early_success_stop',
              'static_constraint_integration_proof','transport_retention_contract','user_budget_amendment','horizon_allocator_contract','planning_io_contract']:doc[key]=base[key]
  doc['budget']['horizon']=5
  doc.update(reset_catalogue=bind(F/'final-reset-catalogue.json'),reset_contract=bind(F/'final-reset-contract.json'))
  save(quant/'plan.json',doc)
 active.update(path=str(F),package=package,development_job=pilot,formal_job_names=tags,
  endpoint_metric_contract=base['endpoint_metric_contract'],public_completion_contract=base['public_completion_contract'],epoch=time.time())
 save(S/'ACTIVE_EVALUATION_FAMILY.json',active)
 save(S/'REQUIRED_PHYSICS_PROFILE.json',dict(package=package,formal_test_requires_repaired_training_provenance=True,
  reason='Full original physics; common H5/H3 development allocation and soft transport cost; same public completion/fixed1s'))
 publisher=launch(F/'public_stop_evaluation_publisher_v126.py',F/'publisher.log')
 follow=launch(S/'native_qat_followup_public_stop_v128.py',F/'quant-followup.log')
 (job/'DEVELOPMENT_SUPERSEDED.json').unlink()
 owner=launch(S/'fixed10_native_evaluation_owner_public_stop_v128.py',F/'native-owner.log')
 video=launch(F/'coordinate_verified_videos_v147.py',F/'video-coordinator.log')
 result=dict(epoch=time.time(),publisher_pid=publisher,native_owner_pid=owner,quant_followup_pid=follow,video_coordinator_pid=video,
  active_family=active,full_model_checkpoint=plan['checkpoint'],development_replay=proof['cases'],
  actual_success_still_pending=True,A100_training_untouched=True,rejected_engines_not_deployed=True)
 save(F/'START.json',result);progress('native_full_model_development_started',**{k:v for k,v in result.items() if k!='epoch'});print(json.dumps(result))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  progress('requires_repair',error=repr(e),traceback=traceback.format_exc());raise
