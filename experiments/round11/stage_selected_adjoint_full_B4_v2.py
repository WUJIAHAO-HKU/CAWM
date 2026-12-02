"""Use current committed training fixtures after a preserved baseline failure."""
from pathlib import Path
import hashlib,json,shlex
from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute
HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact';T=B+'/round11/matched-contact-campaign-v5-visual-reference'
OLD=B+'/round11/selected-normal-adjoint-full-B4-v1';D=B+'/round11/selected-normal-adjoint-full-B4-v2'
c=connection('10.103.9.37',50791);s=c.open_sftp()
try:
    previous=read(s,OLD+'/OWNER.json')
    assert previous['phase']=='qualification_stopped' and previous.get('scheduler_resumed')
    try:s.stat(D)
    except IOError:mkdir(s,D)
    else:raise RuntimeError('Preserve existing current-model QA')
    scripts={name:s.open(OLD+'/'+name,'rb').read() for name in ['selected_normal_adjoint_candidate.py','CPU_AD_PROOF.json','BINDINGS.json']}
    source=(HERE/'full_B4_selected_adjoint_validation.py').read_text(encoding='utf-8')
    old="        keys = [('2026111401', 1), ('2026111402', 1), ('2026111402', 2), ('2026111404', 0)]"
    assert source.count(old)==1
    source=source.replace(old,"        keys = [(str(e),int(start)) for e,start in bindings['fixture_keys']]",1)
    scripts.update({'full_B4_validation.py':source.encode(),
        'compare_selected_adjoint_full_B4.py':(HERE/'compare_selected_adjoint_full_B4.py').read_bytes(),
        'selected_adjoint_B4_validation_owner_v2.py':(HERE/'selected_adjoint_B4_validation_owner_v2.py').read_bytes(),
        'adoption_gate_watchdog.py':(HERE/'adoption_gate_watchdog.py').read_bytes()})
    files={}
    for name,raw in scripts.items():
        if name.endswith('.py'):compile(raw,name,'exec')
        with s.open(D+'/'+name,'wb') as f:f.write(raw)
        files[name]=hashlib.sha256(raw).hexdigest()
    with s.open(D+'/SOURCE_MANIFEST.json','w') as f:f.write(json.dumps(dict(files=files,
        scope='Full B4/H10 current-model exact-adjoint check; fixtures selected from actually committed TRAIN batches, by baseline validity only'),indent=2))
    cmd=[B+'/envs/train/bin/python',B+'/round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py',
        D+'/full_B4_validation.py','--model-source',T+'/source','--runtime',B+'/round11/integrated-release-v7-margin2',
        '--output',D+'/launcher-only','--projection-variant','candidate','--check-entry']
    execute(c,"env CUDA_VISIBLE_DEVICES='' "+' '.join(shlex.quote(v) for v in cmd),timeout=60)
    code="from pathlib import Path;import subprocess,json;D=Path(%r);p=subprocess.Popen([%r,'-u',str(D/'selected_adjoint_B4_validation_owner_v2.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D),previous_failed_reference_fixture_preserved=True);(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,B+'/envs/train/bin/python')
    out=json.loads(execute(c,'python3 -c '+shlex.quote(code)))
    (HERE/'SELECTED_ADJOINT_FULL_B4_V2_DEPLOY.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps(out))
finally:s.close();c.close()
