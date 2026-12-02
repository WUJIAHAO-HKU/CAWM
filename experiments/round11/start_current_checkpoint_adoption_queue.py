"""Bind the automatic handoff to the repaired current-checkpoint QA folder."""
from pathlib import Path
import os,subprocess,sys,time,json,shutil
HERE=Path(__file__).resolve().parent
old=HERE/'SELECTED_ADJOINT_ADOPTION_QUEUE.json'
if old.exists():
    value=json.loads(old.read_text(encoding='utf-8'))
    assert value['phase'] in ['not_adopted_qualification_failed','adoption_attention_required']
    backup=HERE/'SELECTED_ADJOINT_ADOPTION_QUEUE_V1_TERMINAL.json'
    if not backup.exists():shutil.copy2(old,backup)
for source,target in [('activate_selected_adjoint_v19.py','activate_selected_adjoint_v19_v2.py'),
 ('queue_selected_adjoint_adoption.py','queue_selected_adjoint_adoption_v2.py')]:
    text=(HERE/source).read_text(encoding='utf-8')
    text=text.replace('selected-normal-adjoint-full-B4-v1','selected-normal-adjoint-full-B4-v2')
    text=text.replace('selected-adjoint-adoption-v19','selected-adjoint-adoption-v19-r2')
    if source.startswith('queue_'):text=text.replace('activate_selected_adjoint_v19.py','activate_selected_adjoint_v19_v2.py')
    compile(text,target,'exec');(HERE/target).write_text(text,encoding='utf-8')
child=subprocess.Popen([sys.executable,'-u',str(HERE/'queue_selected_adjoint_adoption_v2.py')],cwd=str(HERE),
    stdout=(HERE/'selected-adjoint-adoption-v2.stdout.log').open('ab'),stderr=(HERE/'selected-adjoint-adoption-v2.stderr.log').open('ab'),
    creationflags=subprocess.CREATE_NO_WINDOW)
time.sleep(1);assert child.poll() is None
receipt=dict(pid=child.pid,scope='Conditional adoption from actual current-model B4/H10 QA; old failed fixture retained')
(HERE/'SELECTED_ADJOINT_ADOPTION_V2_DEPLOY.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt))
