"""Prepare full B4/H10 equivalence work before reserving an owned GPU slot."""
import hashlib
import json
from pathlib import Path
import shlex
import sys

from transfer_public_targets import connection,mkdir,read
from transfer_completed_native import execute

HERE=Path(__file__).resolve().parent
B='/opt/qawm-contact'
T=B+'/round11/matched-contact-campaign-v5-visual-reference'
PRIMITIVE=B+'/round11/selected-normal-adjoint-v2-router'
D=B+'/round11/selected-normal-adjoint-full-B4-v1'


def main():
    c=connection('10.103.9.37',50791);s=c.open_sftp()
    try:
        proof=read(s,PRIMITIVE+'/CPU_AD_PROOF.json')
        if proof['phase']!='passed_complete_forward_and_selected_branch_VJP_checks' or len(proof['rows'])!=30:
            raise RuntimeError('Complete actual primitive AD checks required')
        raw=s.open(PRIMITIVE+'/selected_normal_adjoint_candidate.py','rb').read()
        if hashlib.sha256(raw).hexdigest()!=proof['source_sha256']:raise RuntimeError('Proved adjoint source changed')
        try:s.stat(D)
        except IOError:mkdir(s,D)
        else:raise RuntimeError('Preserve previous B4 execution qualification')
        files={}
        for name,value in [('selected_normal_adjoint_candidate.py',raw),
            ('CPU_AD_PROOF.json',s.open(PRIMITIVE+'/CPU_AD_PROOF.json','rb').read())]:
            with s.open(D+'/'+name,'wb') as out:out.write(value)
            files[name]=hashlib.sha256(value).hexdigest()
        text=(HERE/'full_projection_joint_preflight_inspect.py').read_text(encoding='utf-8')
        text=text.replace('under the admitted v16','under the admitted v18')
        text=text.replace('from training_recipe import phase_hyperparameters',
            'from training_recipe import phase_hyperparameters,geometry_weight',1)
        old="""        graph = None
        if a.projection_variant == 'candidate':
            from normal_projection_graph_candidate import install
            graph = install(model)"""
        new="""        import load_aware_step
        graph=load_aware_step._normal_projection_graph_handle
        adjoint=None
        if a.projection_variant == 'candidate':
            from selected_normal_adjoint_candidate import install as install_selected_adjoint
            adjoint=install_selected_adjoint(model)"""
        assert text.count(old)==1;text=text.replace(old,new,1)
        text=text.replace("weights['raw_neural_CAD_nonpenetration'] = 1.",
            "weights['raw_neural_CAD_nonpenetration'] = geometry_weight(payload['training_protocol']['training_recipe'],'H10',payload['resume']['phase_updates']['H10'])",1)
        token="        loss, motion_support, stats = full_joint_objective(model, window, 0, 3, 10, 'cuda:0', weights)"
        assert text.count(token)==1
        text=text.replace(token,"        torch.cuda.synchronize();forward_started=time.perf_counter()\n"+token+
            "\n        torch.cuda.synchronize();forward_seconds=time.perf_counter()-forward_started",1)
        token="        loss.backward()\n        torch.cuda.synchronize()"
        assert text.count(token)==1
        text=text.replace(token,"        torch.cuda.synchronize();backward_started=time.perf_counter()\n"+token+
            "\n        backward_seconds=time.perf_counter()-backward_started\n        if adjoint is not None and adjoint.backward_calls<=0:raise RuntimeError('Selected adjoint was not exercised')",1)
        token="             peak_allocated_GPU_bytes=torch.cuda.max_memory_allocated(), **counts)"
        assert text.count(token)==1
        text=text.replace(token,"             selected_normal_adjoint=None if adjoint is None else adjoint.snapshot(),\n             training_call_timing=dict(forward_s=forward_seconds,backward_s=backward_seconds,scope='Full B4/H10 QA; includes first signature checks'),\n"+token,1)
        compile(text,'full_B4_validation.py','exec')
        (HERE/'full_B4_selected_adjoint_validation.py').write_text(text,encoding='utf-8')
        scripts={'full_B4_validation.py':text.encode(),
            'compare_selected_adjoint_full_B4.py':(HERE/'compare_selected_adjoint_full_B4.py').read_bytes(),
            'selected_adjoint_B4_validation_owner.py':(HERE/'selected_adjoint_B4_validation_owner.py').read_bytes()}
        for name,raw_source in scripts.items():
            compile(raw_source,name,'exec')
            with s.open(D+'/'+name,'wb') as out:out.write(raw_source)
            files[name]=hashlib.sha256(raw_source).hexdigest()
        phase=read(s,T+'/phase-H10/READY.json')
        checkpoint=T+'/exports/M0-H5-complete-development-v1/checkpoint.pt'
        export=read(s,T+'/exports/M0-H5-complete-development-v1/EXPORT.json')
        binding=dict(checkpoint=dict(path=checkpoint,sha256=export['sha256']),data=phase['bindings'],
            runtime_manifest_sha256='794f46c9485326fcd61e96a3075dbafc6ddafd028435dbef9316431001393624',
            actual_parent_phase_updates=dict(grounding=5000,H1=100,H5=100,H10=0),
            comparison_uses_same_full_B4_H10_recipe=True,formal_training_results=False)
        raw_binding=json.dumps(binding,indent=2).encode()
        with s.open(D+'/BINDINGS.json','wb') as out:out.write(raw_binding)
        files['BINDINGS.json']=hashlib.sha256(raw_binding).hexdigest()
        manifest=json.dumps(dict(files=files,scope='Full B4/H10 numerical equivalence QA; live model code and data immutable'),indent=2).encode()
        with s.open(D+'/SOURCE_MANIFEST.json','wb') as out:out.write(manifest)
        command=['env','CUDA_VISIBLE_DEVICES=',B+'/envs/train/bin/python',
            B+'/round11/canonical-runtime-v18-stable-RGB-contact-likelihood/run_canonical_backend.py',
            D+'/full_B4_validation.py','--model-source',T+'/source','--runtime',B+'/round11/integrated-release-v7-margin2',
            '--output',D+'/launcher-only','--projection-variant','candidate','--check-entry']
        execute(c,' '.join(shlex.quote(arg) for arg in command),timeout=45)
        smoke=read(s,D+'/launcher-only/status.json')
        if smoke['phase']!='launcher_entry_verified' or smoke['GPU_jobs_started']!=0:
            raise RuntimeError('Prepare and validate the actual entry before reserving a GPU slot')
        launch="import pathlib,subprocess,json;D=pathlib.Path(%r);p=subprocess.Popen([%r,'-u',str(D/'selected_adjoint_B4_validation_owner.py')],stdout=(D/'owner.log').open('ab'),stderr=subprocess.STDOUT,start_new_session=True);v=dict(pid=p.pid,root=str(D),scope='Scheduler-only pause; running full M0 worker finishes its existing block');(D/'DEPLOY_RECEIPT.json').write_text(json.dumps(v,indent=2));print(json.dumps(v))"%(D,B+'/envs/train/bin/python')
        deployed=json.loads(execute(c,'python3 -c '+shlex.quote(launch)))
        (HERE/'SELECTED_ADJOINT_FULL_B4_DEPLOY.json').write_text(json.dumps(deployed,indent=2),encoding='utf-8')
        print(json.dumps(deployed))
    finally:s.close();c.close()


if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
