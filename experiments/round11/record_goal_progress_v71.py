"""Record verified work and the next automatic handoff, without inventing SR."""
from pathlib import Path
import concurrent.futures,hashlib,json,shlex,time
from transfer_public_targets import connection,mkdir
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
NATIVE=r'''
from pathlib import Path
import hashlib,json,time
S=Path('/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/fixed10-matched-evaluation-v3-measurement-tolerance')
read=lambda p:json.loads(Path(p).read_text())
s=read(S/'EVALUATION_STATUS.json');out={'epoch':time.time(),'active':{k:s.get(k) for k in ['pid','phase','job','worker_pid','seed','error']},'controls':s.get('current',{}).get('executed_controls')}
out['required_package']=read(S/'REQUIRED_PHYSICS_PROFILE.json')
out['publisher']=read(S/'static-clearance-v68/PUBLISHER_STATUS.json')
out['precision_followup']=read(S/'QAT_FOLLOWUP_STATUS_V69.json')
out['CPU_integration']=read(S/'static-clearance-v68/FULL_MODEL_CPU_INTEGRATION.json')
out['trained_variants']={}
for v in ['M0','A1','A2','A3']:
 J=S/'jobs'/(v+'-synchronous-H10');p=read(J/'plan.json');r=read(J/'training-receipt.json')
 out['trained_variants'][v]={'checkpoint':p['checkpoint'],'actual_phase_updates':r['actual_phase_updates'],'logical_parameters':r.get('logical_parameters')}
out['process_verification']={}
start=read(S/'static-clearance-v68/START.json')
for label,pid in [('publisher',start['publisher_pid']),('precision_followup',start['precision_followup_pid']),('native_owner',s['pid']),('native_worker',s.get('worker_pid'))]:
 p=Path('/proc')/str(pid)/'cmdline';out['process_verification'][label]={'pid':pid,'cmdline':p.read_bytes().decode(errors='replace').replace('\x00',' ') if p.exists() else None}
out['new_formal_assignments']=[str(p) for p in (S/'jobs').glob('*-release-aligned-v39-H10/ASSIGNED-*.json')]
out['new_development_assignments']=[str(p) for p in (S/'jobs/M0-static-clearance-v68-development-H10').glob('ASSIGNED-*.json')]
print(json.dumps(out))
'''
A100=r'''
from pathlib import Path
import json,time
Q=Path('/opt/qawm-contact/round11/fixed10-grasp-repaired-v2/QAT-fixed10-v44')
v=json.loads((Q/'OWNER_STATUS.json').read_text());a=v.get('actual_status',{});out={'epoch':time.time(),'owner':{k:v.get(k) for k in ['pid','phase','worker_pid','gpu','stage','error']}}
out['actual']={k:a.get(k) for k in ['phase','actual_qat_optimizer_updates','profile_updates','rank_support','complete','attempts','error']}
for label,pid in [('owner',v.get('pid')),('worker',v.get('worker_pid'))]:
 p=Path('/proc')/str(pid)/'cmdline';out[label+'_live_cmdline']=p.read_bytes().decode(errors='replace').replace('\x00',' ') if p.exists() else None
p=Path('/opt/qawm-contact/round11/full-physics-profile-v70/STATUS.json')
if p.exists():out['inference_profile']=json.loads(p.read_text())
print(json.dumps(out))
'''
def query(host,port,code):
 c=connection(host,port)
 try:return json.loads(execute(c,'python3 -c '+shlex.quote(code),timeout=35))
 finally:c.close()

def main():
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  fs={'native':pool.submit(query,'219.223.181.7',25118,NATIVE),'A100':pool.submit(query,'10.103.9.37',50791,A100)}
  current={k:f.result() for k,f in fs.items()}
 record=dict(schema='qawm-three-part-active-goal-progress-v71',epoch=time.time(),goal_status='active',
  completion=False,formal_main_SR=None,formal_ablation_SR=None,formal_QAT_SR=None,
  verified=current,
  completed_work=['M0/A1/A2/A3 all completed matched H1/H5/H10 100/100/100 additional updates',
   'Diagnosed exact declared needle/platform collision preceding the arm jump, rather than changing the servo',
   '10 primitive static-constraint checks and actual full1098888-parameter CPU integration passed',
   'Prospectively staged one shared static-CAD package for all float, ablation, PTQ and QAT deployments',
   'Updated publisher, precision export relay, followup and read-only monitoring; preserved active assigned trial',
   'Cancelled only owned GPU-waiting diagnostics after rejecting a no-benefit numerical executor optimization'],
  controls_preserved=dict(training_episodes=10,architecture='Complete QAWM-Contact; only prespecified named ablations differ',
   search={'H':5,'K':16,'I':1},endpoint='Original full300controls/final10stable endpoint',
   native_physics='600Hz finite-range adhesion, original physics and reference servo',
   final_seeds=list(range(2026112501,2026112533)),SR_target='Strictly above80percent, at least26/32',
   no_test_based_selection=True),
  remaining=['Complete both new-package development episodes; at least1full-horizon success before spending final tests',
   'Complete frozen32 independent episodes for each of M0/A1/A2/A3; preserve every failure',
   'Finish300 real paired optimizer commits for each ordinary/contact QAT recipe, FP16/W8A8',
   'Run matched PTQ and trained QAT closed-loop comparisons plus contact/ranking evaluation',
   'Qualify and report deployment engines and independent latency; W8A8 currently fake-quant emulation',
   'Review evidence and update paper with measured results only'],
  source_provenance_notes=['Warm-start lineage and original formal:false records retained; completed fitting is not independent formal SR',
   'A100 finite-check deferral preserves predictions but has no stable speed gain and is not deployed',
   'Known-static obstacle feasibility uses declared CAD/public robot state/support calibration; no object truth or task script'])
 path=HERE/'GOAL_PROGRESS_V71.json';path.write_text(json.dumps(record,indent=2),encoding='utf8')
 next_actions=dict(goal_active=True,native_family='static-clearance-v68',common_package=current['native']['required_package']['package'],
  monitor='paper_results_goal_monitor_v69.py',relay='relay_qat_deployments_v69.py',
  immediate='Inspect the live old-package episode outcome and verify the automatic next assignment uses the static-clearance package. Preserve all assigned trials. If new development fails, repair from development only; do not consume final seeds to tune.',
  QAT='Keep existing full-model paired fit and exporter running. Both300 targets remain. Do not count FP16/W8A8 branches as separate shared-master commits.',
  profiling='Read full-physics-profile-v70/OPERATOR_PROFILE.json on A100. It is engineering profiling, not SR or publication timing.',
  no_new_collection_or_simplification=True,epoch=time.time())
 (HERE/'CONTINUATION_NEXT_ACTIONS_V71.json').write_text(json.dumps(next_actions,indent=2),encoding='utf8')
 doc=HERE.parents[2]/'work' # Resolve the shared repo explicitly below.
 workspace=Path.cwd();local_doc=workspace/'work/qawm-contact-experiments-20261029/source/Mini/doc'
 local_doc.mkdir(exist_ok=True,parents=True)
 name='round11_goal_progress_20261103_v71.json';(local_doc/name).write_text(json.dumps(record,indent=2),encoding='utf8')
 q=current['A100']['actual'].get('actual_qat_optimizer_updates');n=current['native']
 text=('\n\n### 2026-11-03 Matched float fitting complete; common CAD collision constraint V68/V69\n'
  'All four variants M0/A1/A2/A3 have actual additional H1/H5/H10 updates100/100/100 on the same frozen10 trajectories. '
  'These are completed training runs, not independent success rates. Exact declared CAD/public robot FK shows the old planned command169 sends the needle tip1.0757um into the support; '
  'the previous command is only1.8138um clear. Original IK is accurate. Add an external common known-static feasibility mask with4.5um clearance '
  '(both2um collision offsets plus0.5um tracking guard), swept yaw/prismatic bounds, and no universal command-height floor. '
  'Ten primitive checks and actual complete1098888-parameter CPU integration pass with unchanged weights/rewards/physics. '
  'Native package-static-clearance-v68 SHA0262e45a9c005aa093f340cb7cc2b412a4cb89cc4dd62817714e7f556c79afd2 is queued prospectively. '
  'Preserve the current assigned old-package episode; then run the two fixed development seeds before any final32. '
  'One package is shared across float, ablation, PTQ and QAT; only unassigned PTQ plans were rebound, with their old plans archived. '
  'Publisher/followup/relay/monitor were updated and verified. No simulator object truth, scripted actions, changed success threshold, or new collection. '
  f'Latest actual paired QAT commits: {json.dumps(q)}; both FP16/W8A8 profiles contribute once per recipe commit. '
  'A100 complete-output CPU/GPU equivalence of finite-check deferral passed, but steady inference showed no stable speed gain; reject it and retain the original executor. '
  'A bounded full-physics operator profile runs on the free A100GPU0 while QAT continues on GPU1; shared CPU quota excludes publication timing. '
  'Formal main/ablation/QAT SR remains unavailable. Goal remains active for >80percent M0, matched complete ablations, and measured QAT results.\n')
 with (local_doc/'past_experiment.md').open('a',encoding='utf8') as f:f.write(text)
 c=connection('219.223.181.7',25118);s=c.open_sftp()
 try:
  remote='/opt/data/private/qawm_assembly/Mini/doc';mkdir(s,remote)
  s.put(str(local_doc/name),remote+'/'+name)
  with s.open(remote+'/past_experiment.md','a') as f:f.write(text)
 finally:s.close();c.close()
 print(json.dumps({'QAT_updates':q,'native_job':n['active']['job'],'controls':n['controls'],
  'publisher':n['publisher']['phase'],'formal_SR':None,'profile_phase':current['A100'].get('inference_profile',{}).get('phase'),'record':str(path)},indent=2))

if __name__=='__main__':main()
