from pathlib import Path
import ast,json
HERE=Path(__file__).resolve().parent
source=(HERE/'relay_repaired_training_v24.py').read_text()
a=source.index('def status(**v):');b=source.index('\ndef relay_once():',a)
source=source[:a]+'''def status(**v):
 from controller_status_io_v72 import atomic_json
 atomic_json(H/'REPAIRED_TRAINING_RELAY_V72.json',dict(v,pid=os.getpid(),epoch=time.time()))
'''+source[b:]
source=source.replace("[(1,True),(5,True),(10,True),(1,False),(5,False),(10,False)]","[(10,False)]")
ast.parse(source);(HERE/'relay_repaired_training_v72.py').write_text(source,encoding='utf8')
source=(HERE/'relay_qat_deployments_v69.py').read_text()
a=source.index('def save(**v):');b=source.index('\ndef put_json(',a)
source=source[:a]+'''def save(**v):
 from controller_status_io_v72 import atomic_json
 atomic_json(HERE/'QAT_DEPLOYMENT_RELAY_V72.json',dict(v,pid=os.getpid(),epoch=time.time()))
'''+source[b:]
ast.parse(source);(HERE/'relay_qat_deployments_v72.py').write_text(source,encoding='utf8')
source=(HERE/'paper_results_goal_monitor_v69.py').read_text()
source=source.replace('import paper_results_goal_monitor_v39 as base','import paper_results_goal_monitor_v39 as base\nfrom controller_status_io_v72 import atomic_json\nbase.atomic=atomic_json')
source=source.replace('MONITOR_V69','MONITOR_V72').replace('EVENTS_V69','EVENTS_V72').replace('ERROR_V69','ERROR_V72')
ast.parse(source);(HERE/'paper_results_goal_monitor_v72.py').write_text(source,encoding='utf8')
print(json.dumps({'prepared':['relay_repaired_training_v72.py','relay_qat_deployments_v72.py','paper_results_goal_monitor_v72.py'],'status_write_retry':True,'only_unassigned_export_plan_publication':True}))
