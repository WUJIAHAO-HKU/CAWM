"""Use one causal RGB/CAD observation operator for float and QAT models."""
from batched_temporal_rgb_keypoint_candidate import install as tracking
from pixel_likelihood_goal_plane_candidate import install as pixel_goal
from support_consistent_rgb_geometry_v1 import install as support_RGB
from contact_consistent_rgb_observer_v5 import install as contact_RGB
from visual_task_potential_v1 import install as task_potential

def install(model):
    tracker=tracking(model)
    result=dict(tracker=tracker,pixel_goal=pixel_goal(model),support=support_RGB(model))
    result['contact']=contact_RGB(model,tracker=tracker)
    result['task_score']=task_potential(model)
    model._matched_contact_observer=result
    return result
