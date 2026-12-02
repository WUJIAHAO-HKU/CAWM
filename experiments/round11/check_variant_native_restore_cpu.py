"""Exercise the actual separately trained A2 on permitted development RGB."""
from pathlib import Path
import hashlib,json,sys,time,traceback
ROOT=Path(__file__).resolve().parent
binding=json.loads((ROOT/'BINDINGS.json').read_text())
plan=json.loads(Path(binding['native_plan']).read_text())
sys.path[:0]=[str(ROOT),plan['package']['path'],plan['model_source']['path'],plan['runtime']['path'],plan['framework']['path']]
import torch
torch.set_num_threads(2)
from variant_inference_factory import restore
from Mini.contact_physics_v1.native_model.contracts import PublicObservation
from pixel_likelihood_goal_plane_candidate import install as pixel_goal
from temporal_rgb_keypoint_candidate import install as RGB_tracking
state=dict(phase='restoring_actual_variant',formal=False,optimizer_updates=0,executed_actions=0)
def save(**v):
    state.update(v);(ROOT/'A2_RESTORE_QA.json').write_text(json.dumps(state,indent=2))
save()
try:
    payload=torch.load(ROOT/'A2-H5/checkpoint.pt',map_location='cpu',weights_only=True)
    assert payload['resume']['phase_updates']==dict(grounding=5000,H1=100,H5=100,H10=0)
    model,inventory=restore(payload,runtime_path=plan['runtime']['path'],runtime_sha256=plan['runtime']['sha256'],
        variant_helper_path=binding['variant_helper']['path'],variant_helper_sha256=binding['variant_helper']['sha256'],expected_variant='A2')
    assert inventory['graph_class']=='PooledRelationMLP'
    pixel_goal(model);tracking=RGB_tracking(model)
    obs=PublicObservation.from_dict(torch.load(binding['public_observation'],map_location='cpu',weights_only=True),512)
    with torch.no_grad():belief=model.observe(obs,initial_velocity_is_known_zero=True)
    save(phase='actual_A2_observation_complete',inventory=inventory,geometry_valid=belief.geometry_valid.tolist(),
        velocity_valid=belief.velocity_valid.tolist(),checkpoint_sha256=hashlib.sha256((ROOT/'A2-H5/checkpoint.pt').read_bytes()).hexdigest(),
        development_RGB_never_training_authorized=True,prediction_holdout_accuracy_or_SR_claimed=False)
except BaseException as error:
    save(phase='failed',error=repr(error),traceback=traceback.format_exc());raise
