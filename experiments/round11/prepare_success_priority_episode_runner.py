"""Keep native QA as recorded diagnostics while evaluating complete tasks."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
text=(HERE/'actual-episode_runner.py').read_text(encoding='utf-8')
anchor="                endpoint=None,actions=[],call_records=[],private_diagnostic_to_policy=False)"
assert text.count(anchor)==1
text=text.replace(anchor,"                endpoint=None,actions=[],call_records=[],private_diagnostic_to_policy=False,\n                native_QA_mode='diagnostic_only',native_QA_advisories=[])",1)
old="""            if not isinstance(qa,dict) or qa.get('passed') is not True:
                record.update(outcome='native_QA_failure',failure_step=index,QA=qa)
                break
"""
assert text.count(old)==1
new="""            if not isinstance(qa,dict) or qa.get('passed') is not True:
                # User-authorized endpoint-focused protocol amendment.
                # Preserve the actual failed QA fields; do not set them true.
                record['native_QA_advisories'].append(dict(control=index+1,QA=qa))
"""
text=text.replace(old,new,1)
compile(text,'success_priority_episode_runner.py','exec')
(HERE/'success_priority_episode_runner.py').write_text(text,encoding='utf-8')
print('Prepared diagnostic-only native QA; model, physics, endpoint and failure denominator unchanged.')
