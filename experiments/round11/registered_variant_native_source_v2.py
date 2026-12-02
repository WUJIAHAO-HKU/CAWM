"""Construct the same native pipeline for actual separately trained variants."""

RECEIPT='''def diagnostic_execution_receipt(plan):
    if plan.get('split')!='development' or plan.get('episode_seeds')!=DEVELOPMENT_SEEDS:
        raise RuntimeError('Only the registered development resets are allowed')
    if plan.get('budget')!=FIXED_BUDGET:raise RuntimeError('Budget binding differs')
    r=json.loads(verify_file(plan['frozen_training_receipt']).read_text())
    variant=plan.get('variant')
    if variant not in ('M0','A1','A2','A3') or r.get('variant_id')!=variant:
        raise RuntimeError('A real named trained variant is required')
    full=dict(grounding=5000,H1=100,H5=100,H10=100)
    partial=dict(grounding=5000,H1=100,H5=100,H10=0)
    if r.get('training_complete') is True:
        if r['actual_phase_updates']!=full:raise RuntimeError('Incomplete actual variant training')
    else:
        if plan.get('allow_registered_H5_development') is not True or r['actual_phase_updates']!=partial:
            raise RuntimeError('Partial weights require an explicit registered development condition')
    if r['checkpoint_sha256']!=plan['checkpoint']['sha256']:raise RuntimeError('Receipt/checkpoint mismatch')
    expected_world=sum(r['actual_phase_updates'][x] for x in ['H1','H5','H10'])
    if r['world_optimizer_steps']!=expected_world:raise RuntimeError('Actual motion counter differs')
    mode=plan.get('prediction_mode','hybrid')
    if mode not in ('hybrid','residual_off','physics_only') or (mode=='physics_only' and variant!='M0'):
        raise RuntimeError('Invalid named predictor condition')
    return dict(scope='development_diagnostic_execution',decision='allow_attempt',
        logical_parameters=r['logical_parameters'],actual_phase_updates=r['actual_phase_updates'],
        actual_model_counters={'world_optimizer_steps':expected_world},
        global_qualification_flags=r['global_qualification_flags'],known_development_accuracy=None,
        completed_training_budget=r['training_complete'],formal_qualification=False,formal_SR=None,
        variant_id=variant,prediction_mode=mode)

'''


def policy_source(text):
    start=text.index('def diagnostic_execution_receipt(plan):')
    end=text.index('class DiagnosticPolicy:',start)
    text=text[:start]+RECEIPT+text[end:]
    anchor="        if payload.get('training_protocol',{}).get('variant_id','M0')!='M0':\n            raise RuntimeError('This development package is the full M0, not an implicit ablation')"
    assert text.count(anchor)==1
    text=text.replace(anchor,"        if payload.get('training_protocol',{}).get('variant_id','M0')!=plan['variant']:\n            raise RuntimeError('The loaded checkpoint is not the declared trained variant')\n        if payload['resume']['phase_updates']!=report['actual_phase_updates']:\n            raise RuntimeError('Actual trained phase counters differ from the receipt')",1)
    anchor="""        self.model=restore_full_model(payload,runtime_path=str(runtime),runtime_sha256=plan['runtime']['sha256'],
            device=device,backend=plan.get('inference_backend','cudagraph'),
            allow_observer_migration=plan.get('allow_observer_migration') is True).eval()"""
    assert text.count(anchor)==1
    replacement="""        from variant_inference_factory_v2 import restore as restore_registered_variant
        self.model,self._registered_variant_inventory=restore_registered_variant(payload,
            runtime_path=str(runtime),runtime_sha256=plan['runtime']['sha256'],
            variant_helper_path=str(verify_file(plan['ablation_helper'])),variant_helper_sha256=plan['ablation_helper']['sha256'],
            expected_variant=plan['variant'],device=device,backend=plan.get('inference_backend','cudagraph'),
            allow_observer_migration=plan.get('allow_observer_migration') is True)"""
    text=text.replace(anchor,replacement,1)
    anchor='self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**FIXED_BUDGET),qualification=report)'
    assert text.count(anchor)==1
    text=text.replace(anchor,"self.planner=MeasuredDevelopmentMPPI(self.model,budget=mppi.MPPIBudget(**FIXED_BUDGET),mode=plan.get('prediction_mode','hybrid'),qualification=report)",1)
    anchor='completed_training_budget=False,formal_complete_claimed=False,diagnostic_execution_receipt_sha256='
    assert text.count(anchor)==1
    text=text.replace(anchor,"completed_training_budget=report['completed_training_budget'],formal_complete_claimed=False,diagnostic_execution_receipt_sha256=",1)
    anchor="        self.checkpoint_lineage=dict(architecture_in_checkpoint=payload.get('architecture'),loaded_architecture=ARCHITECTURE,"
    assert text.count(anchor)==1
    text=text.replace(anchor,anchor+"\n            actual_registered_variant=self._registered_variant_inventory,",1)
    compile(text,'<actual-registered-variant-native-policy>','exec')
    return text
