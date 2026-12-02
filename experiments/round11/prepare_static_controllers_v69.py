"""Prepare relay and read-only monitoring for the common static-CAD package."""
from pathlib import Path
import ast,json

HERE=Path(__file__).resolve().parent

def prepare():
 source=(HERE/'relay_qat_deployments_v51.py').read_text()
 source=source.replace('QAT_DEPLOYMENT_RELAY_V51','QAT_DEPLOYMENT_RELAY_V69')
 source=source.replace("F=S/'release-pruning-v42'","F=S/'static-clearance-v68'")
 source=source.replace('NATIVE_QAT_PACKAGE_V48.json','UNIFIED_NATIVE_PACKAGE_V68.json')
 anchor="if plan is not None:\n     assert plan['checkpoint']['sha256']==export['checkpoint']['sha256'];published.append(tag);continue"
 assert source.count(anchor)==1
 source=source.replace(anchor,"if plan is not None:\n     assert plan['checkpoint']['sha256']==export['checkpoint']['sha256']\n     unified=read(sn,S+'/UNIFIED_NATIVE_PACKAGE_V68.json')\n     assert plan['package']==unified['package'],'Unassigned plan needs explicit static-package migration'\n     assert plan['declared_tool_static_constraint']==unified['static_constraint']\n     published.append(tag);continue")
 ast.parse(source);(HERE/'relay_qat_deployments_v69.py').write_text(source,encoding='utf8')
 source=(HERE/'paper_results_goal_monitor_v45.py').read_text()
 source=source.replace('release-pruning-v42/PUBLISHER_STATUS.json','static-clearance-v68/PUBLISHER_STATUS.json')
 source=source.replace('MONITOR_V45','MONITOR_V69').replace('EVENTS_V45','EVENTS_V69').replace('ERROR_V45','ERROR_V69')
 source=source.replace('qawm-active-three-part-goal-monitor-v45','qawm-active-three-part-goal-monitor-v69')
 anchor="if p.exists():out['release_pipeline']=json.loads(p.read_text())"
 assert source.count(anchor)==1
 source=source.replace(anchor,anchor+"\n"+r'''
out['static_constraint_development']={}
J=S/'jobs/M0-static-clearance-v68-development-H10'
for p in J.glob('seed*/PAIRED_ATTEMPT.json'):
 a=json.loads(p.read_text());out['static_constraint_development'][p.parent.name]={k:a.get(k) for k in ['success','executed_controls','outcome','worker_exit_code']}
p=S/'QAT_FOLLOWUP_STATUS_V69.json'
if p.exists():out['precision_followup']=json.loads(p.read_text())
''')
 ast.parse(source);(HERE/'paper_results_goal_monitor_v69.py').write_text(source,encoding='utf8')
 print(json.dumps({'prepared':['relay_qat_deployments_v69.py','paper_results_goal_monitor_v69.py']}))

if __name__=='__main__':prepare()
