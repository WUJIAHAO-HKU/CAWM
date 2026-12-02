"""Freeze explicit prepared plans; missing trained-package bindings stay null."""
import hashlib,json
from pathlib import Path


def build(local_root,output,remote_root='/opt/qawm-contact'):
    local_root=Path(local_root);output=Path(output)
    def binding(local,remote):
        return dict(path=remote,sha256=hashlib.sha256(Path(local).read_bytes()).hexdigest())
    def project_binding(relative):return binding(local_root/relative,remote_root+'/'+relative)
    null=dict(path=None,sha256=None)
    protocol=json.loads((local_root/'formal-main-campaign-v6/training_protocol.json').read_text())
    root='round7/independent-evaluation-v2-context'
    plan=dict(schema='qawm-independent-evaluation-plan-v2-context',variant='M0',fitting_seed=0,expected_architecture='qawm-contact-full-neural-visual-graph-context-v3',
        budget=dict(horizon=10,candidates=128,iterations=2,noise_std=.35,temperature=1.,discount=.99,profile='FP32'),
        decisions=300,stable_tail_controls=10,early_success_stop=False,scripted_action_fallback=False,
        declared_stationary_reset_prior=True,
        inference_backend='cudagraph',compile_geometry=False,
        training_protocol=project_binding('formal-main-campaign-v6/training_protocol.json'),
        campaign_manifest=project_binding('formal-main-campaign-v6/contract-manifest.json'),
        model_source=dict(path=remote_root+'/round7/full-joint-neural-release-v4',sha256='3b597598c68e46ce8593b2be2cf6e3e17fb883ccd1f4a85e0c405eedb05d7f5b'),
        runtime=dict(path=remote_root+'/round5/integrated-release-v6',sha256='71e25cbb823d8b196dde180a526fb6015bc2881209ab0873716eaee79594fb38'),
        framework_source=remote_root+'/source-v4-kernel5',
        framework_manifest_sha256='04d27c930862ed2ba3d47913a73226f874794951131502cc0868b658c087bb78',
        sensor_contract=project_binding('round7/b2-camera-data-v1/sensor-contract.json'),
        planner=project_binding('formal-main-campaign-v1/formal_mppi.py'),
        ablation_helper=project_binding('formal-main-campaign-v1/ablation_variants.py'),
        endpoint_evaluator=binding(local_root/'source/Mini/contact_physics_v1/native_model/evaluation.py',remote_root+'/'+root+'/isolated_endpoint_v2.py'),
        native_bridge=project_binding(root+'/native_bridge.py'),
        phase_geometry_reference=project_binding(root+'/phase_geometry_qa_reference.py'),
        native_scene=dict(path=remote_root+'/round7/b2-camera-data-v1',sha256='67490eb4bfc3f1f7d7cdc662d355640ffc44b2a4bbc131734f03a78ce40253cc'),
        native_queue_lock='/tmp/qawm-mini-modal-runtime/539f42af369636d0/queue.lock',
        native_project_root='/opt/data/private/qawm_assembly',
        native_physics_reference=project_binding('round5/integrated-release-v6/full-condition.json'),
        declared_robot_CAD=project_binding('round5/integrated-release-v6/declared-robot-colliders.json'),
        full_native_condition_sha256='a029561d56524fa8c1d85ba27eda13ffeec05dc4b650356f64674167d7148da8',
        reset_catalogue=project_binding('formal-evaluation-reset-v2/reset-catalogue.json'),
        reset_contract=project_binding('formal-evaluation-reset-v2/reset-contract.json'),
        qualification_rules=project_binding('formal-evaluation-qualification-v2/qualification-rules.json'),
        validation_ready=null,prediction_ready=null,validation_condition_receipt=null,training_evidence_logs=[],
        checkpoint=null,qualification=null,train_dataset=null,selection_receipt=null,latency_replay=null,
        replay_protocol=dict(warmup_calls=10,repetitions=3,resource_sample_interval_s=.1),
        endpoint_protocol=dict(control_hz=10,decisions=300,stable_steps=10,xy_tolerance_m=5e-6,max_window_drift_m=2e-6,
          support_gap_tolerance_m=.5e-6,penetration_tolerance_m=.1e-6,speed_tolerance_m_s=2e-6,
          angular_speed_tolerance_rad_s=.05,tool_clearance_m=20e-6,lift_threshold_m=20e-6,require_lift=True,metric_version='cube-lift-place-v2'))
    for split,seeds in [('validation',list(map(int,protocol['data']['validation_reserved']))),('final_test',protocol['data']['final_closed_loop_seeds'])]:
        document=dict(plan,split=split,episode_seeds=seeds)
        (output/(split+'-plan.template.json')).write_text(json.dumps(document,indent=2))


if __name__=='__main__':
    build(Path(__file__).resolve().parents[2],Path(__file__).resolve().parent)
