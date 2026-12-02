"""Weak newly visible gap evidence from at most three causal control intervals.

This labels when a separation becomes visually resolved, not the hidden physical
instant of detachment. Contact/slip labels and existing known labels are untouched.
"""
import math

import numpy as np


def propose(estimates, allowed, transition, edge, *, maximum_intervals=3):
    frame=transition+1
    current=estimates[frame]
    if current is None or not current['valid'][edge] or current['gap'][edge]<=current['margin']:
        return None
    for previous_frame in range(frame-1,max(-1,frame-maximum_intervals-1),-1):
        if not all(allowed[previous_frame:frame]):
            return None
        previous=estimates[previous_frame]
        if previous is None or not previous['valid'][edge]:
            continue
        if previous['gap'][edge]>previous['margin']:
            # A prior resolved gap means this is not its first visual emergence.
            return None
        cosine=float(np.dot(current['normal'][edge],previous['normal'][edge]))
        if cosine<math.cos(math.radians(15)):
            return None
        delta=current['relative_center'][edge]-previous['relative_center'][edge]
        outward=float(np.dot(delta,current['normal'][edge]))
        noise=3*(current['sigma']+previous['sigma'])
        if outward>noise:
            intervals=frame-previous_frame
            confidence=float(np.clip((outward-noise)/(outward+noise),.05,1.))*.5/intervals
            return dict(frame=frame,transition=transition,edge=edge,previous_visible_frame=previous_frame,
                elapsed_control_intervals=intervals,current_gap_m=float(current['gap'][edge]),
                current_margin_m=float(current['margin']),previous_gap_m=float(previous['gap'][edge]),
                previous_margin_m=float(previous['margin']),outward_m=outward,noise_margin_m=noise,
                normal_cosine=cosine,confidence=confidence,
                semantics='First resolved outward gap over causal RGB history; physical detachment time unknown')
    return None


def check_contract():
    def estimate(gap,position):
        return dict(valid=[True]*3,gap=np.array([gap]*3),margin=2e-6,
            sigma=.1e-6,normal=np.array([[1.,0.,0.]]*3),
            relative_center=np.array([[position,0.,0.]]*3))
    near=estimate(0,0);far=estimate(8e-6,8e-6)
    assert propose([near,None,far],[True,True],1,0)['previous_visible_frame']==0
    assert propose([near,None,far],[False,True],1,0) is None
    assert propose([near,far,far],[True,True],1,0) is None
    assert propose([None,None,far],[True,True],1,0) is None
    still=estimate(8e-6,0)
    assert propose([near,None,still],[True,True],1,0) is None
    original=propose([near,None,far],[True,True],1,0)
    assert propose([near,None,far,estimate(-1,-100)],[True,True,False],1,0)==original
    return dict(occlusion_gap_supported=True,unsafe_interval_rejected=True,
                prior_resolved_gap_rejected=True,no_outward_evidence_rejected=True,
                future_frames_do_not_change_past_proposal=True)
