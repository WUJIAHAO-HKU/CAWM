from transfer_public_targets import connection
from transfer_completed_native import execute
import shlex
G='/opt/data/private/qawm_assembly/Mini/new_data/contact_physics_v1/campaign-20261029-v2/round11/grasp-root-cause-v1'
c=connection('219.223.181.7',25118)
try:
 code=r'''from pathlib import Path
import os,subprocess,json
G=Path(__G__);P=Path('/opt/data/private/qawm_assembly');source=G/'source-v19-matched-skin'
text=(G/'validate_aux_grasp_repair_v19.py').read_text().replace('AUX_GRASP_V19','RESIDUAL_TRANSFER_V20')
start=text.index('    for label,state,actions in [')
text=text[:start]+"""    torch.save(dict(belief={f.name:getattr(beliefs[18],f.name) for f in fields(beliefs[18]) if f.name!='physical'},
        physical={f.name:getattr(beliefs[18].physical,f.name) for f in fields(beliefs[18].physical)},
        raw_observation={k:v[18:19] for k,v in raw['observations'].items()},action=raw['actions'][18:19]),G/'AUX_RGB_GRASP18_BELIEF.pt')
    b=beliefs[18]
    for label,mode in [('inherited_hybrid','hybrid'),('residual_off_diagnostic','residual_off'),('zero_initialized_full_hybrid','hybrid')]:
        if label=='zero_initialized_full_hybrid':
            with torch.no_grad():
                for module in [model.residual_head,model.residual_load_adapter]:
                    last=[p for p in module.modules() if isinstance(p,torch.nn.Linear)][-1]
                    last.weight.zero_()
                    if last.bias is not None:last.bias.zero_()
        save('test_residual_transfer_on_same_grasp',case=label)
        with torch.no_grad():pred=model.imagine(b,raw['actions'][18:19][None],mode=mode)
        report['tests'].append(dict(label=label,validity=val(pred.step_validity),
            displacement_um=val((pred.object_position_m[:,0]-b.physical.object_position_m)*1e6),
            residual_impulse_Ns=val(pred.residual_impulse),callback_count=physics._load_aware_callback_calls,
            audits=val(physics.last_integrated_physics_audit)))
        save('case_recorded')
    warm['state_dict']={k:v.detach().cpu() for k,v in model.state_dict().items()}
    warm['residual_reinitialization']=dict(reason='Previous residual was trained with the defective physics backend',
        complete_residual_network_retained=True,output_layers_zero_initialized_not_frozen=True,
        actual_joint_optimizer_updates_after_reset=0,formal_result=False)
    cp=G/'visual-pose-repair-v1/zero-residual-initialization.pt';torch.save(warm,cp)
    report['zero_initialized_checkpoint']=dict(path=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest())
    save('complete')
except BaseException as error:save('failed',error=repr(error),traceback=traceback.format_exc());raise
"""
p=G/'residual_transfer_check_v20.py';p.write_text(text)
bootstrap='import sys,runpy;sys.path.insert(0,'+repr(str(source))+');runpy.run_path('+repr(str(p))+',run_name="__main__")'
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONPATH=str(P)+':'+str(P/'Mini')+':'+str(P/'src'))
proc=subprocess.Popen(['timeout','--signal=TERM','600',str(P/'envs/isaac-glibc235/bin/python'),'-u','-c',bootstrap],env=env,cwd=str(P),
 stdout=(G/'residual-transfer-v20.log').open('wb'),stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=proc.pid,scope='Full hybrid versus residual-off diagnostic versus full zero-initialized residual; same public grasp')))
'''.replace('__G__',repr(G))
 print(execute(c,'python3 -c '+shlex.quote(code),timeout=15))
finally:c.close()
